"""Produce the rubric deliverables for Tasks 2, 4, 6 and 8."""

import argparse
import json
import os
from dataclasses import asdict
from calendar import month_name
from pathlib import Path

from safestay import incidents, travel
from safestay.http import HttpCache, ROOT, ServiceError
from safestay.llm import LanguageModel
from safestay.outputs import write_rows, write_summary


def generate_incidents(months, output, model):
    records = incidents.rollups(output)
    for month in months:
        label = month_name[month].lower()
        rows = incidents.outlook_rows(month, records)
        lists = incidents.outlook_lists(rows)
        rankings = {(title, row["neighbourhood"]): rank for title, ranked in lists
                    for rank, row in enumerate(ranked, 1)}
        annotated = [{**row, **{f"rank_{key}": rankings.get((title, row["neighbourhood"]))
                                 for key, (title, _) in zip(("highest", "seasonal", "lowest"), lists)}}
                     for row in rows]
        write_rows(output / f"t2_outlook_{label}.csv", annotated)
        facts = [{"list": title, "rows": ranked} for title, ranked in lists]
        write_summary(output / f"t2_summary_{label}.md", f"Seattle neighbourhood outlook in {label.title()}",
                      model, facts)
    write_rows(output / "t6_best_months.csv", incidents.best_month_rows(records))


def generate_hotels(trip, http, output):
    rows = travel.quotes(trip, http)
    if len(rows) < 50:
        raise ServiceError(f"Only {len(rows)} Seattle hotel entries met the catalogue requirements.")
    write_rows(output / "t4_hotels.csv", rows)
    selections = sorted(rows, key=lambda row: (row["nightly_usd"] is None, row["nightly_usd"] or 0, row["hotel"]))
    distinct = []
    for selected in selections:
        alternatives = travel.nearby_options(rows, selected)
        if alternatives:
            distinct.append(alternatives)
        if len(distinct) == 2:
            break
    write_rows(output / "t4_nearby.csv", [row for section in distinct for row in section])
    if len(distinct) < 2:
        raise ServiceError("Could not find two Seattle hotels with nearby alternatives.")
    return rows


def generate_places(months, http, output, model, hotel_rows=None):
    for index, month in enumerate(months):
        label = month_name[month].lower()
        trip = travel.with_stay({"city": "Seattle", "month": month})
        result, places, areas = travel.place_results(trip, http,
                                                    hotel_rows=hotel_rows if index == 0 else None)
        write_rows(output / f"t8_attractions_{label}.csv", places)
        write_rows(output / f"t8_neighbourhoods_{label}.csv", areas)
        (output / f"t8_sources_{label}.json").write_text(
            json.dumps([asdict(source) for source in result.sections[0].sources], indent=2),
            encoding="utf-8",
        )
        write_summary(output / f"t8_summary_{label}.md", f"Places to visit in Seattle in {label.title()}",
                      model, result.facts())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=("incident", "hotel", "places"),
                        default=["incident", "hotel", "places"])
    parser.add_argument("--months", type=int, nargs=2, default=[7, 10], metavar=("FIRST", "SECOND"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--no-llm", action="store_true", help="Write clearly labelled table-only summaries.")
    args = parser.parse_args()
    if len(set(args.months)) != 2 or any(month not in range(1, 13) for month in args.months):
        parser.error("Select two different calendar months, 1–12.")
    http = HttpCache(offline=args.offline)
    provider = os.getenv("SAFESTAY_MAIN_PROVIDER") or "groq"
    model = None if args.no_llm else LanguageModel(http, provider)
    try:
        if "incident" in args.tasks:
            generate_incidents(args.months, args.output_dir, model)
            print("Tasks 2 and 6 written", flush=True)
        rows = None
        if "hotel" in args.tasks:
            rows = generate_hotels(travel.with_stay({"city": "Seattle", "month": args.months[0]}),
                                   http, args.output_dir)
            print(f"Task 4 written. {sum(row['nightly_usd'] is not None for row in rows)}/{len(rows)} hotels had rates.",
                  flush=True)
        if "places" in args.tasks:
            generate_places(args.months, http, args.output_dir, model, rows)
            print("Task 8 written", flush=True)
    except (ServiceError, OSError, ValueError) as error:
        parser.exit(1, f"Build: {error}\n")


if __name__ == "__main__":
    main()
