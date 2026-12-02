"""Compare two providers with and without the actual Task 1 incident averages."""

import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq

from safestay.http import HttpCache, ROOT, ServiceError
from safestay.llm import LanguageModel

PROMPT = """Return JSON with exactly one top-level key "neighbourhoods".
Its value is a list of objects with "name", integer "rating", and nonnegative numeric
"estimated_incidents_per_month". List each supplied Seattle neighbourhood exactly once.
Use the exact names. Rate reported incident counts on a 1 (fewest) to 5 (most) scale.
If measured monthly averages are included, use them. Otherwise estimate from your knowledge.
Return JSON only."""


def load_actual(path):
    """Support a Spark Parquet directory or a single Parquet file."""
    rows = pq.read_table(path, columns=["neighbourhood", "year", "month", "total_incidents"]).to_pylist()
    counts = defaultdict(int)
    seen = set()
    for row in rows:
        name, year, month, count = (row[k] for k in ("neighbourhood", "year", "month", "total_incidents"))
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Task 1 contains a blank neighbourhood.")
        if year not in range(2022, 2025) or month not in range(1, 13):
            raise ValueError("Task 1 must contain 2022–2024 monthly results.")
        if type(count) is not int or count < 0:
            raise ValueError("Task 1 totals must be nonnegative integers.")
        key = (name, year, month)
        if key in seen:
            raise ValueError(f"Duplicate Task 1 neighbourhood-month: {key}")
        seen.add(key)
        counts[name] += count
    if not counts:
        raise ValueError("Task 1 contains no neighbourhoods.")
    return {name: count / 36 for name, count in sorted(counts.items())}


def validate(raw, expected):
    estimates = {}
    extras, duplicates, problems = set(), set(), []
    try:
        payload = json.loads(raw)
        records = payload["neighbourhoods"]
        if not isinstance(records, list):
            raise TypeError
    except (ValueError, TypeError, KeyError):
        return {}, {"missing": sorted(expected), "invented": [], "duplicates": [],
                    "validation_errors": ["Invalid JSON or missing neighbourhood list."]}
    seen = set()
    for row in records:
        name = row.get("name") if isinstance(row, dict) else None
        if not isinstance(name, str) or not name:
            problems.append("Entry with missing or invalid name")
            continue
        if name in seen:
            duplicates.add(name)
        seen.add(name)
        if name not in expected:
            extras.add(name)
            continue
        rating = row.get("rating")
        estimate = row.get("estimated_incidents_per_month")
        if type(rating) is not int or not 1 <= rating <= 5:
            problems.append(f"{name}: invalid rating")
            continue
        if type(estimate) not in (int, float) or not 0 <= estimate < math.inf:
            problems.append(f"{name}: invalid incident estimate")
            continue
        estimates[name] = (rating, estimate)
    for name in duplicates:
        estimates.pop(name, None)
    return estimates, {"missing": sorted(set(expected) - seen), "invented": sorted(extras),
                       "duplicates": sorted(duplicates), "validation_errors": problems}


def rank(values):
    """Average tied rank, retaining input order."""
    ordered = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and values[ordered[stop]] == values[ordered[start]]:
            stop += 1
        average = (start + 1 + stop) / 2
        for index in ordered[start:stop]:
            result[index] = average
        start = stop
    return result


def spearman(a, b):
    if len(a) < 2:
        return None
    x, y = rank(a), rank(b)
    middle = (len(x) + 1) / 2
    dx = [v - middle for v in x]
    dy = [v - middle for v in y]
    denom = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    return sum(i * j for i, j in zip(dx, dy)) / denom if denom else None


def compare(actual, estimates):
    names = [name for name in actual if name in estimates]
    real_top = sorted(actual, key=lambda name: (-actual[name], name))[:5]
    model_top = sorted(names, key=lambda name: (-estimates[name][0], -estimates[name][1], name))[:5]
    errors = [abs(estimates[name][1] - actual[name]) / actual[name] * 100
              for name in names if actual[name] > 0]
    return {
        "matched_neighbourhoods": len(names),
        "spearman": spearman([estimates[name][0] for name in names],
                             [actual[name] for name in names]),
        "top_5_overlap": len(set(real_top) & set(model_top)),
        "median_percentage_error": median(errors) if errors else None,
        "percentage_error_sample_size": len(errors),
        "real_top_5": real_top,
        "model_top_5": model_top,
    }


def run(actual, models, output_dir):
    csv_data = io.StringIO(newline="")
    writer = csv.writer(csv_data)
    writer.writerow(["neighbourhood", "actual_monthly_average"])
    writer.writerows(actual.items())
    names = json.dumps(list(actual), ensure_ascii=False)
    runs = []
    rows = []
    for model in models:
        for condition in ("without_data", "with_data"):
            user = "Seattle neighbourhoods: " + names
            if condition == "with_data":
                user += "\nMeasured Task 1 monthly averages (CSV):\n" + csv_data.getvalue()
            error = None
            system = PROMPT
            try:
                try:
                    raw = model.complete(system, user, json_mode=True)
                except ServiceError:
                    if model.provider != "groq":
                        raise
                    system += (" Use compact JSON without Markdown or indentation. "
                               "Copy supplied monthly averages as estimates and list all names once.")
                    raw = model.complete(system, user, json_mode=True, groq_budget=5000)
            except ServiceError as failure:
                raw, error = None, str(failure)
            estimates, validation = validate(raw, actual)
            metrics = compare(actual, estimates) if estimates else {}
            runs.append({"provider": model.provider, "model": model.model, "condition": condition,
                         "system_prompt": system, "request": user, "raw_answer": raw, "service_error": error,
                         "validation": validation, "metrics": metrics})
            for name, observed in actual.items():
                rating, estimate = estimates.get(name, (None, None))
                percentage = abs(estimate - observed) / observed * 100 if estimate is not None and observed else None
                rows.append([model.provider, model.model, condition, name, observed, rating, estimate, percentage])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "t3_llm_answers.json").write_text(
        json.dumps({"system_prompt": PROMPT, "runs": runs}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (output_dir / "t3_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["provider", "model", "condition", "neighbourhood", "actual_monthly_average",
                         "llm_rating", "llm_estimated_monthly_incidents", "absolute_percentage_error"])
        writer.writerows(rows)
    text = ["Actual averages cover all 36 calendar months. Absent neighbourhood-months count as zero.",
            "Spearman uses mean ranks for ties. Model top five breaks rating ties by estimate, then name.",
            "Median absolute percentage error excludes actual counts of zero.",
            "Values from models are LLM estimates. Invalid rows are excluded from the scores."]
    for result in runs:
        text.append(f"\n{result['provider']} / {result['model']} / {result['condition']}")
        for key, value in (result["metrics"] | result["validation"]).items():
            text.append(f"  {key}: {value}")
        if result["service_error"]:
            text.append(f"  service_error: {result['service_error']}")
    (output_dir / "t3_metrics.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    return all(item["metrics"] and not item["service_error"] for item in runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/neighbourhood_month.parquet")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--second", choices=("gemini", "ollama"), required=True)
    parser.add_argument("--main-provider", choices=("groq", "openrouter"), default="groq")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        actual = load_actual(args.input)
        http = HttpCache(offline=args.offline)
        models = [LanguageModel(http, args.main_provider), LanguageModel(http, args.second)]
        complete = run(actual, models, args.output_dir)
    except (OSError, ValueError, ServiceError) as error:
        parser.exit(1, f"Task 3: {error}\n")
    if not complete:
        parser.exit(1, "Task 3 wrote a partial run. See t3_metrics.txt for the errors.\n")
    print(f"Task 3 results written to {args.output_dir}")


if __name__ == "__main__":
    main()
