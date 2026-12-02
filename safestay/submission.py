"""Validate and package the SafeStay submission, or build an explicitly named draft."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from safestay.http import ROOT
from safestay.report import build

OUT = ROOT / "outputs"
SUBMISSION = ROOT / "submission"
FIXED = ("neighbourhood_month.parquet", "t1_summary.txt", "t3_llm_answers.json",
         "t3_comparison.csv", "t3_metrics.txt", "t4_hotels.csv", "t4_nearby.csv",
         "t5_transcripts.md", "t6_best_months.csv", "t7_evaluation.csv")
MONTHLY = ("t2_outlook_{}.csv", "t2_summary_{}.md", "t8_attractions_{}.csv",
           "t8_neighbourhoods_{}.csv", "t8_summary_{}.md")


def rows(name):
    file = OUT / name
    if not file.exists():
        return []
    with file.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def missing(args, transcript_files):
    required = [name for name in FIXED if not (OUT / name).exists()]
    for pattern in MONTHLY:
        for month in ("july", "october"):
            name = pattern.format(month)
            path = OUT / name
            if not path.is_file():
                required.append(name)
                continue
            if "summary" in name and any(message in path.read_text(encoding="utf-8")
                                          for message in ("No language-model run", "Summary unavailable.")):
                required.append(f"{name} needs a completed model run")
    if len(rows("t4_hotels.csv")) < 50:
        required.append("Task 4 must include at least 50 hotel entries")
    if rows("t4_hotels.csv") and not any(row.get("nightly_usd") for row in rows("t4_hotels.csv")):
        required.append("Task 4 needs actual provider quotes")
    if len({row["selected_hotel"] for row in rows("t4_nearby.csv")}) < 2:
        required.append("Task 4 needs nearby alternatives for two selected hotels")
    comparisons = OUT / "t3_llm_answers.json"
    if comparisons.exists():
        runs = json.loads(comparisons.read_text(encoding="utf-8")).get("runs", [])
        if len(runs) != 4 or any(not run["metrics"] or run.get("service_error") for run in runs):
            required.append("Task 3 needs four measured model runs")
    evaluations = rows("t7_evaluation.csv")
    if len(evaluations) < 20 or not any(row.get("actual_action") == "answer" for row in evaluations):
        required.append("Task 7 needs the completed integrated evaluation")
    appendix = {case["id"] for case in json.loads(
        (ROOT / "evaluation/requests.json").read_text(encoding="utf-8")
    ) if case.get("source") == "Appendix B"}
    if len(appendix) != 10 or not appendix <= {row["case"] for row in evaluations}:
        required.append("Add and evaluate all ten official Appendix B cases")
    for month in ("july", "october"):
        if len(rows(f"t8_attractions_{month}.csv")) < 30:
            required.append(f"Task 8 needs 30 named attractions for {month}")
    if not args.disclosure or not args.disclosure.is_file():
        required.append("Verified AI-use disclosure text")
    if not args.contributions or not args.contributions.is_file():
        required.append("Verified contribution text with actual member names")
    if not transcript_files:
        required.append("Full AI development transcript PDFs in ai_transcripts/")
    return required


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--reuse-report", type=Path, help="Use an existing report PDF without rebuilding it.")
    parser.add_argument("--contributions", type=Path)
    parser.add_argument("--disclosure", type=Path)
    args = parser.parse_args()
    transcript_files = sorted((ROOT / "ai_transcripts").glob("*.pdf"))
    required = missing(args, transcript_files)
    cached = [path for path in (ROOT / "cache").rglob("*.json")
              if "raw_incident_api" not in path.parts and ".error-" not in path.name]
    cache_link = SUBMISSION / "cache-link.txt"
    if sum(path.stat().st_size for path in cached) >= 200_000_000 and not cache_link.is_file():
        required.append("Provide submission/cache-link.txt for the shareable API cache")
    if required and not args.draft:
        parser.exit(1, "Final ZIP is pending:\n- " + "\n- ".join(required) + "\n")
    suffix = "-DRAFT" if args.draft else ""
    report = args.reuse_report or SUBMISSION / f"SafeStay-Report{suffix}.pdf"
    if args.reuse_report:
        if not report.is_file():
            parser.error("The report to reuse does not exist.")
    else:
        build(report, args.disclosure, args.contributions)
    paths = [ROOT / name for name in (".env.example", ".gitignore", "README.md", "app.py",
                                      "requirements.txt", "team_tasks.py")]
    for directory in (".streamlit", "safestay", "evaluation", "data/input", "outputs"):
        paths.extend(path for path in (ROOT / directory).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith(".")
                     and path.name != "_SUCCESS")
    paths.extend(transcript_files)
    paths.extend([cache_link] if cache_link.is_file() else cached if sum(
        path.stat().st_size for path in cached) < 200_000_000 else [])
    destination = SUBMISSION / f"Group05-Seattle-GP2{suffix}.zip"
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT))
        archive.write(report, report.name)
        if args.draft:
            archive.writestr("DRAFT-missing-items.txt", "\n".join(required) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
