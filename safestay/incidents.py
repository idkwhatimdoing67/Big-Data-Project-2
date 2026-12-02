"""Task 1 ingestion and Spark processing, and Tasks 2 and 6 analytics."""

import argparse
import csv
import json
import os
import sys
from calendar import month_name
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq

from safestay.geo import CITY_URL, coordinates, find_polygon, get_boundaries
from safestay.http import HttpCache, ROOT, ServiceError
from safestay.outputs import write_rows
from safestay.tasks import Results, Section, Source

SPD_URL = "https://data.seattle.gov/resource/tazs-3rd5.json"
SPD_SOURCE = "https://data.seattle.gov/Public-Safety/SPD-Crime-Data-2008-Present/tazs-3rd5/data_preview"
FIELDS = ("report_number", "offense_id", "offense_date", "neighborhood", "latitude",
          "longitude", "nibrs_crime_against_category", "nibrs_offense_code_description")
FILTER = "offense_date >= '2022-01-01T00:00:00' AND offense_date < '2025-01-01T00:00:00'"
ROLLUP = "neighbourhood_month.parquet"
MAPPING = "PERSON or PERSONS → persons. PROPERTY → property. All other or missing categories → other."


def ingest(http):
    raw_http = HttpCache(http.directory / "raw_incident_api", offline=http.offline)
    token = os.getenv("SOCRATA_APP_TOKEN")
    headers = {"X-App-Token": token} if token else {}
    offset = 0
    records = []
    received = []
    page_size = 50_000
    while True:
        try:
            response = raw_http.request(
                "socrata", SPD_URL, headers=headers,
                params={"$select": ",".join(FIELDS), "$where": FILTER, "$order": ":id",
                        "$limit": page_size, "$offset": offset},
                timeout=(8, 30), validate=lambda value: isinstance(value, list),
            )
        except ServiceError:
            if page_size == 10_000:
                raise
            page_size = 10_000
            continue
        received.append(response.retrieved_at)
        if not response.data:
            break
        records.extend(tuple(row.get(key) for key in FIELDS) for row in response.data)
        offset += len(response.data)
        print(f"Retrieved {offset:,} incident source rows", flush=True)
    if not records:
        raise ServiceError("Seattle's incident API returned no rows for 2022–2024.")
    return records, received


def run_pipeline(http, *, raw_path, output_dir):
    from pyspark.sql import SparkSession, Window, functions as F, types as T

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    records, retrieved = ingest(http)
    city, boundary = get_boundaries(http, city=True)
    spark = (SparkSession.builder.master(os.getenv("SPARK_MASTER", "local[2]"))
             .appName("SafeStay Seattle incidents").config("spark.sql.session.timeZone", "America/Los_Angeles")
             .config("spark.sql.shuffle.partitions", "8").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        schema = T.StructType([T.StructField(name, T.StringType()) for name in FIELDS])
        spark.createDataFrame(records, schema).write.mode("overwrite").parquet(str(raw_path))
        del records
        rows = spark.read.parquet(str(raw_path))
        steps = [("Raw source rows", rows.count())]

        def track(label, frame):
            steps.append((label, frame.count()))
            return frame

        rows = track("Exact duplicate source rows removed", rows.dropDuplicates())
        rows = rows.withColumn("occurred", F.to_timestamp("offense_date"))
        rows = track("Rows without a valid date removed", rows.filter(F.col("occurred").isNotNull()))
        rows = rows.withColumn("neighbourhood", F.upper(F.trim("neighborhood")))
        rows = track("Rows without a neighbourhood removed",
                     rows.filter(F.col("neighbourhood").isNotNull() & ~F.col("neighbourhood").isin("", "-", "UNKNOWN", "NULL", "OUT OF CITY")))
        rows = rows.withColumn("lat", F.col("latitude").cast("double")).withColumn("lon", F.col("longitude").cast("double"))
        rows = track("Rows without valid coordinates removed",
                     rows.filter(F.col("lat").between(-90, 90) & F.col("lon").between(-180, 180)))
        city_broadcast = spark.sparkContext.broadcast(city)

        @F.udf(T.BooleanType())
        def in_seattle(lat, lon):
            return coordinates(lat, lon) is not None and find_polygon(lat, lon, city_broadcast.value) is not None

        spatial = rows.filter(in_seattle("lat", "lon")).persist()
        rows = track("Rows outside the Seattle city polygon removed", spatial)
        raw_category = F.upper(F.trim("nibrs_crime_against_category"))
        rows = rows.withColumn("category", F.when(raw_category.isin("PERSON", "PERSONS"), "persons")
                               .when(raw_category == "PROPERTY", "property").otherwise("other"))
        rows = rows.withColumn("offence_type", F.coalesce(
            F.when(F.length(F.trim("nibrs_offense_code_description")) > 0,
                   F.trim("nibrs_offense_code_description")), F.lit("Unknown offence")))
        report_id = F.when(F.length(F.trim("report_number")) > 0,
                           F.concat(F.lit("report:"), F.trim("report_number")))
        offense_id = F.when(F.length(F.trim("offense_id")) > 0,
                            F.concat(F.lit("offense:"), F.trim("offense_id")))
        fields_hash = F.sha2(F.to_json(F.struct(*FIELDS)), 256)
        rows = rows.withColumn("report_id", F.coalesce(report_id, offense_id, fields_hash))
        priority = F.when(F.col("category") == "persons", 0).when(F.col("category") == "property", 1).otherwise(2)
        pick = Window.partitionBy("report_id").orderBy(priority, F.col("occurred"), fields_hash)
        reports = rows.withColumn("pick", F.row_number().over(pick)).filter("pick = 1").persist()
        reports = track("Additional offences or duplicate entries under one report removed", reports)
        reports = reports.withColumn("year", F.year("occurred")).withColumn("month", F.month("occurred"))
        keys = ["neighbourhood", "year", "month"]
        counts = reports.groupBy(*keys).agg(
            F.count("*").alias("total_incidents"),
            *(F.sum(F.when(F.col("category") == name, 1).otherwise(0)).alias(f"{name}_incidents")
              for name in ("persons", "property", "other")),
        )
        top_window = Window.partitionBy(*keys).orderBy(F.desc("count"), F.asc("offence_type"))
        top = (reports.groupBy(*keys, "offence_type").count()
               .withColumn("rank", F.row_number().over(top_window)).filter("rank <= 3")
               .groupBy(*keys).agg(F.sort_array(F.collect_list(F.struct("rank", "offence_type", "count")))
                                  .alias("top_offence_types")))
        rollup = counts.join(top, keys).orderBy(*keys)
        rollup.coalesce(1).write.mode("overwrite").parquet(str(output_dir / ROLLUP))
        dates = reports.agg(F.date_format(F.min("occurred"), "yyyy-MM-dd HH:mm:ss"),
                            F.date_format(F.max("occurred"), "yyyy-MM-dd HH:mm:ss"),
                            F.countDistinct("neighbourhood")).first()
        text = [f"{steps[0][0]}: {steps[0][1]:,}"]
        for (_, before), (label, after) in zip(steps, steps[1:]):
            text.append(f"{label}: before={before:,}, after={after:,}, removed={before - after:,}")
        text += [f"Neighbourhoods: {dates[2]}", f"Date range in Seattle local time: {dates[0]} through {dates[1]}",
                 f"Socrata pages retrieved: {min(retrieved)} through {max(retrieved)}",
                 f"City polygon retrieved: {boundary.retrieved_at}", f"SPD source: {SPD_SOURCE}",
                 f"Boundary source: {CITY_URL}", f"Category mapping: {MAPPING}",
                 "Unit: one usable report_number. Missing report IDs fall back to offence ID, then a field hash.",
                 "For multi-offence reports choose persons before property before other, then earliest date and stable row hash.",
                 "Rows without a source offence date cannot meet the API date filter."]
        (output_dir / "t1_summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
        (output_dir / "t1_sources.json").write_text(json.dumps({
            "incident_retrieved_at": max(retrieved), "boundary_retrieved_at": boundary.retrieved_at,
        }, indent=2), encoding="utf-8")
    finally:
        spark.stop()


@lru_cache(maxsize=8)
def _load_rollups(path, revision):
    return pq.read_table(path, columns=["neighbourhood", "year", "month", "total_incidents",
                                       "persons_incidents", "property_incidents", "other_incidents"]).to_pylist()


def rollups(directory=ROOT / "outputs"):
    path = Path(directory) / ROLLUP
    if not path.exists():
        raise ServiceError("The Seattle incident rollup is unavailable. Run Task 1 first.")
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    revision = tuple((file.name, file.stat().st_mtime_ns) for file in files)
    return _load_rollups(path, revision)


def incident_source(directory=ROOT / "outputs"):
    path = Path(directory) / "t1_sources.json"
    metadata = json.loads(path.read_text()) if path.exists() else {}
    return Source("Seattle SPD reported incidents, 2022–2024", SPD_SOURCE,
                  metadata.get("incident_retrieved_at"))


def outlook_rows(month, records):
    all_counts = defaultdict(int)
    selected = defaultdict(lambda: [0, 0, 0, 0])
    for row in records:
        name = row["neighbourhood"]
        all_counts[name] += row["total_incidents"]
        if row["month"] == month:
            for position, column in enumerate(("total", "persons", "property", "other")):
                selected[name][position] += row[f"{column}_incidents"]
    city_total = sum(row[0] for row in selected.values())
    return [
        {"neighbourhood": name, "month": month, "average_reported_incidents": round(selected[name][0] / 3, 2),
         "city_share_percent": round(100 * selected[name][0] / city_total, 4) if city_total else None,
         "seasonal_ratio": round(12 * selected[name][0] / count, 4) if count else None,
         "average_persons": round(selected[name][1] / 3, 2),
         "average_property": round(selected[name][2] / 3, 2), "average_other": round(selected[name][3] / 3, 2)}
        for name, count in sorted(all_counts.items())
    ]


def outlook_lists(rows):
    count = "average_reported_incidents"
    name = "neighbourhood"
    season = "seasonal_ratio"
    return [
        ("Most reported incidents", sorted(rows, key=lambda row: (-row[count], row[name]))[:5]),
        ("Largest seasonal increases", sorted((row for row in rows if row[season] is not None),
                                              key=lambda row: (-row[season], row[name]))[:5]),
        ("Fewest reported incidents", sorted(rows, key=lambda row: (row[count], row[name]))[:5]),
    ]


def outlook(month, directory=ROOT / "outputs"):
    source = incident_source(directory)
    return Results([Section(title, rows, [source]) for title, rows in
                    outlook_lists(outlook_rows(month, rollups(directory)))])


def scale(values):
    low, high = min(values), max(values)
    return [(value - low) / (high - low) if high != low else 0.0 for value in values]


def best_month_rows(records, temperature_path=ROOT / "data/input/city_temperature.csv"):
    temp = defaultdict(dict)
    counts = defaultdict(int)
    with Path(temperature_path).open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if (row["Country"], row["State"], row["City"]) != ("US", "Washington", "Seattle"):
                continue
            year, month, day = (int(row[key]) for key in ("Year", "Month", "Day"))
            degrees = float(row["AvgTemperature"])
            if 2020 <= year <= 2024 and -90 < degrees < 150:
                temp[month][(year, day)] = degrees
    for row in records:
        counts[row["month"]] += row["total_incidents"]
    if set(temp) != set(range(1, 13)):
        raise ServiceError("The Seattle temperature input has incomplete monthly coverage.")
    averages = [sum(temp[m].values()) / len(temp[m]) for m in range(1, 13)]
    offsets = [abs(value - 70) for value in averages]
    incidents = [counts[m] / 3 for m in range(1, 13)]
    comfort = scale(offsets)
    incident_scale = scale(incidents)
    rows = [{"month": i + 1, "average_temperature_f": round(averages[i], 2),
             "distance_from_70_f": round(offsets[i], 2), "average_reported_incidents": round(incidents[i], 2),
             "score": round(1 - (0.7 * comfort[i] + 0.3 * incident_scale[i]), 6)} for i in range(12)]
    return [{"rank": rank, **row} for rank, row in enumerate(
        sorted(rows, key=lambda row: (-row["score"], row["month"])), 1)]


def best_months(directory=ROOT / "outputs", *, month=None):
    rows = best_month_rows(rollups(directory))
    title = f"Visiting Seattle in {month_name[month]}" if month else "Best months to visit"
    selected = [row for row in rows if row["month"] == month] if month else rows[:3]
    return Results([Section(title, selected,
                            [incident_source(directory), Source("Homework 2/4 Seattle temperature CSV (2020–2024)")])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--raw-path", type=Path, default=ROOT / "data/raw/incidents.parquet")
    args = parser.parse_args()
    try:
        run_pipeline(HttpCache(offline=args.offline), raw_path=args.raw_path, output_dir=args.output_dir)
    except ServiceError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
