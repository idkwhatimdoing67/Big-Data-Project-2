"""Integration boundary for the incident and travel task owners."""

import csv
import importlib
import os
from calendar import month_name
from dataclasses import dataclass, field
from pathlib import Path

from safestay.http import ROOT, ServiceError


@dataclass(frozen=True)
class Source:
    name: str
    url: str | None = None
    retrieved_at: str | None = None
    cached: bool | None = None
    detail: str | None = None


@dataclass(frozen=True)
class Section:
    title: str
    rows: list[dict]
    sources: list[Source]
    message: str | None = None


@dataclass
class Results:
    sections: list[Section] = field(default_factory=list)
    hotel_points: list[dict] = field(default_factory=list)
    attraction_points: list[dict] = field(default_factory=list)

    def facts(self):
        facts = []
        for section in self.sections:
            if section.title in {"Hotel rates by booking site", "Hotels near recommended places"}:
                continue
            rows = section.rows
            if rows and "distance_from_70_f" in rows[0]:
                rows = [{"month": month_name[int(row["month"])], "rank": row["rank"]} for row in rows]
                if len(rows) == 1:
                    rows[0]["average_temperature_f"] = section.rows[0]["average_temperature_f"]
            facts.append({"section": section.title, "rows": rows})
        return facts


class TeamTasks:
    def __init__(self, http, *, output_dir=ROOT / "outputs"):
        self.http = http
        self.output_dir = Path(output_dir)
        module = os.getenv("SAFESTAY_TASK_MODULE") or "team_tasks"
        try:
            self.adapter = importlib.import_module(module)
        except ModuleNotFoundError as error:
            if error.name != module:
                raise
            self.adapter = None

    def run(self, task, trip):
        name = {
            "outlook": "outlook", "hotels": "hotels", "nearby": "nearby",
            "best_months": "best_months", "places": "places",
        }[task]
        function = getattr(self.adapter, name, None)
        if function is not None:
            result = function(trip, self.http)
            if not isinstance(result, Results):
                raise ServiceError(f"The {name} task returned an invalid result.")
            return result

        if name == "best_months":
            path = self.output_dir / "t6_best_months.csv"
            if path.is_file():
                with path.open(encoding="utf-8-sig", newline="") as file:
                    rows = list(csv.DictReader(file))
                if rows:
                    month = trip.get("month")
                    title = f"Visiting Seattle in {month_name[month]}" if month else "Best months to visit"
                    selected = [row for row in rows if row["month"] == str(month)] if month else rows[:3]
                    return Results([Section(
                        title, selected,
                        [Source("Task 6 ranked results", detail="Homework 2/4 temperature CSV and Task 1 incident rollups")],
                    )])
        raise ServiceError(f"The {name.replace('_', ' ')} task data is unavailable.")

    def map(self, trip):
        function = getattr(self.adapter, "map_results", None)
        if function is not None:
            result = function(trip, self.http)
            if not isinstance(result, Results):
                raise ServiceError("The map task returned an invalid result.")
            return result
        # Hotel and place functions receive the same dated scenario used in chat.
        combined = Results()
        for task in ("hotels", "places"):
            result = self.run(task, trip)
            combined.sections.extend(result.sections)
            combined.hotel_points.extend(result.hotel_points)
            combined.attraction_points.extend(result.attraction_points)
        return combined
