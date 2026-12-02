"""Shared artifact writers for the graded task outputs."""

import csv
import json
from pathlib import Path


def write_rows(path, rows, *, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = columns or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict))
                             else value for key, value in row.items()})


def write_summary(path, title, model, facts):
    from safestay.http import ServiceError
    from safestay.llm import grounded_summary

    answer = None
    if model:
        try:
            text, extra = grounded_summary(model, facts)
            if not extra:
                answer = text.strip()
            else:
                reason = "The generated summary contained unsupported numbers. See the accompanying tables."
        except (ServiceError, ValueError) as exc:
            reason = f"Summary unavailable. {exc} See the accompanying tables."
    else:
        reason = "No language-model run was requested. See the accompanying tables."
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {title}\n\n{answer or reason}\n", encoding="utf-8")
    return answer is not None
