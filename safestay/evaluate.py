"""Run manually labelled requests through the same assistant used in Streamlit."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from safestay.assistant import Assistant, Conversation, FIELDS
from safestay.http import HttpCache, ROOT, ServiceError
from safestay.llm import LanguageModel
from safestay.tasks import TeamTasks


def load_cases(path):
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise ValueError("Expected a JSON list of test cases.")
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation case IDs must be unique.")
    if sum(len(case["turns"]) for case in cases) < 20:
        raise ValueError("Evaluation requires at least 20 hand-labelled requests.")
    for case in cases:
        if not case["turns"]:
            raise ValueError(f"{case['id']} has no requests.")
        for turn in case["turns"]:
            if set(turn["expected_fields"]) - set(FIELDS):
                raise ValueError(f"{case['id']} has unsupported expected fields.")
            if turn["expected_action"] not in ("answer", "ask", "decline"):
                raise ValueError(f"{case['id']} has an invalid expected action.")
            if not isinstance(turn["request"], str) or not turn["request"].strip():
                raise ValueError(f"{case['id']} has an empty request.")
    return cases


def transcript(response):
    parts = [response.text]
    for section in response.results.sections:
        parts.append("#### " + section.title)
        if section.message:
            parts.append(section.message)
        for row in section.rows:
            parts.append("- " + json.dumps(row, ensure_ascii=False))
        for source in section.sources:
            provenance = [value for value in (source.name, source.url, source.detail, source.retrieved_at)
                          if value]
            if source.cached is not None:
                provenance.append("cached" if source.cached else "live")
            parts.append("Source · " + " · ".join(provenance))
    return "\n\n".join(parts)


def run(cases, assistant, http, output_dir, *, transcripts=False, data_http=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    examples = ["# Task 5 · SafeStay conversations"]
    clients = (http,) if data_http is None else (http, data_http)
    for case in cases:
        state = Conversation()
        if case.get("transcript"):
            examples.append(f"## {case['id']}")
        for index, turn in enumerate(case["turns"], start=1):
            calls_before = sum(client.live_calls for client in clients)
            hits_before = sum(client.cache_hits for client in clients)
            start = perf_counter()
            response = assistant.reply(turn["request"], state)
            duration = perf_counter() - start
            expected = {name: turn["expected_fields"].get(name) for name in FIELDS}
            matches = {name: response.fields.get(name) == value for name, value in expected.items()}
            active_fields = [name for name in FIELDS
                             if expected[name] is not None or response.fields.get(name) is not None]
            missing_match = (None if "expected_missing" not in turn else
                             set(response.missing) == set(turn["expected_missing"]))
            rows.append({
                "case": case["id"], "source": case.get("source", "Team"), "turn": index, "request": turn["request"],
                "expected_action": turn["expected_action"], "actual_action": response.action,
                "action_matches": turn["expected_action"] == response.action,
                "expected_fields": json.dumps(expected, ensure_ascii=False),
                "actual_fields": json.dumps(response.fields, ensure_ascii=False),
                "fields_matched": sum(matches[name] for name in active_fields),
                "fields_checked": len(active_fields),
                "all_fields_match": all(matches.values()),
                "expected_missing": json.dumps(turn.get("expected_missing")),
                "actual_missing": json.dumps(response.missing),
                "follow_up_fields_match": missing_match,
                "number_check_passed": response.number_check,
                "seconds": round(duration, 4),
                "live_api_calls": sum(client.live_calls for client in clients) - calls_before,
                "cache_hits": sum(client.cache_hits for client in clients) - hits_before,
                "data_mode": "saved responses only" if data_http is not None or http.offline else "live with cache",
                "response": response.text,
            })
            if case.get("transcript"):
                examples.extend(["**Traveller**\n\n" + turn["request"],
                                 "**SafeStay**\n\n" + transcript(response)])
    with (output_dir / "t7_evaluation.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if transcripts:
        (output_dir / "t5_transcripts.md").write_text("\n\n".join(examples) + "\n", encoding="utf-8")
    return rows


def print_summary(rows):
    field_total = sum(row["fields_checked"] for row in rows)
    field_matches = sum(row["fields_matched"] for row in rows)
    print(f"Labelled non-null fields: {field_matches}/{field_total} match.")
    for action in ("answer", "ask", "decline"):
        expected = [row for row in rows if row["expected_action"] == action]
        correct = sum(row["action_matches"] and row["follow_up_fields_match"] is not False
                      for row in expected)
        print(f"{action}: {correct}/{len(expected)} correct.")
    answered = [row for row in rows if row["actual_action"] == "answer"]
    checked = [row for row in answered if row["number_check_passed"] is not None]
    print(f"Number check: {sum(row['number_check_passed'] is True for row in checked)}/{len(checked)} "
          f"passed, {len(answered) - len(checked)} answers without a generated summary.")
    print(f"Median latency: {median(row['seconds'] for row in rows):.2f}s. "
          f"Live API calls: {sum(row['live_api_calls'] for row in rows)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=ROOT / "evaluation/requests.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--main-provider", choices=("groq", "openrouter"), default="groq")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cached-data", action="store_true",
                        help="Use saved travel data while allowing fresh model calls.")
    parser.add_argument("--transcripts", action="store_true")
    args = parser.parse_args()
    try:
        cases = load_cases(args.cases)
        if args.transcripts and sum(bool(case.get("transcript")) for case in cases) < 5:
            raise ValueError("Mark at least five conversations for transcript export.")
        http = HttpCache(offline=args.offline)
        data_http = HttpCache(offline=True) if args.cached_data else None
        rows = run(cases, Assistant(LanguageModel(http, args.main_provider), TeamTasks(data_http or http)),
                   http, args.output_dir, transcripts=args.transcripts, data_http=data_http)
    except (OSError, ValueError, KeyError, ServiceError) as error:
        parser.exit(1, f"Task 7: {error}\n")
    print_summary(rows)


if __name__ == "__main__":
    main()
