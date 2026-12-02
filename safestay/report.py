"""Build the Group 5 report from recorded artifacts, with explicit missing evidence."""

import argparse
import csv
import json
from calendar import month_name
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from safestay.assistant import EXTRACT_PROMPT
from safestay.http import ROOT
from safestay.llm import SUMMARY_PROMPT
from safestay.task3 import PROMPT

OUT = ROOT / "outputs"
GREEN = colors.HexColor("#00665C")


def records(name):
    path = OUT / name
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def diagram():
    drawing = Drawing(470, 110)
    boxes = [(4, "Public APIs"), (123, "Spark + cache"), (242, "Task functions"), (361, "Streamlit + LLM")]
    for x, label in boxes:
        drawing.add(Rect(x, 55, 104, 32, rx=5, fillColor=GREEN, strokeColor=None))
        drawing.add(String(x + 52, 67, label, textAnchor="middle", fillColor=colors.white,
                           fontName="Helvetica-Bold", fontSize=10))
        if x != boxes[-1][0]:
            drawing.add(Line(x + 104, 71, x + 116, 71, strokeColor=GREEN))
            drawing.add(Line(x + 116, 71, x + 112, 74, strokeColor=GREEN))
            drawing.add(Line(x + 116, 71, x + 112, 68, strokeColor=GREEN))
    drawing.add(String(4, 32, "Seattle SPD · MCPP / city boundaries · Xotelo · OpenStreetMap", fontSize=10))
    drawing.add(String(4, 15, "Homework temperature CSV joins the monthly incident rollup in Task 6.", fontSize=10))
    return drawing


def build(path, disclosure=None, contributions=None):
    styles = getSampleStyleSheet()
    styles["Normal"].leading = 15
    compact = ParagraphStyle("Compact", parent=styles["Normal"], fontSize=8.5, leading=11)
    elements = []

    def para(value, style="Normal"):
        selected = compact if style == "Compact" else styles[style]
        elements.append(Paragraph(escape(str(value)).replace("\n", "<br/>"), selected))
        elements.append(Spacer(1, 9))

    def page(title):
        if elements:
            elements.append(PageBreak())
        para(title, "Title")

    def table(headers, rows):
        if not rows:
            para("No measured results are available for this table.")
            return
        grid = [[Paragraph(escape(str(value)), compact) for value in row or []]
                for row in [headers, *rows]]
        item = Table(grid, colWidths=[470 / len(headers)] * len(headers))
        item.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDEEE8")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F7F5")]),
        ]))
        elements.extend([item, Spacer(1, 12)])

    page("SafeStay Seattle")
    para("CS4371 Group Project 2 · Group 5", "Heading2")
    para("Architecture and evidence", "Heading2")
    elements.append(diagram())
    para("The assistant parses a traveller’s request, validates the destination and required trip fields, and asks for missing details. Task functions compute the data results. The model receives a limited set of facts and writes a summary. A numeric check gates the summary before it can appear alongside the underlying tables.")
    para("The Streamlit map lets the traveller select a visit month and budget and inspect a dated hotel scenario. The Seattle data page provides the historical outlook, weather ranking, and recorded model comparison.")
    para("Reproducibility", "Heading2")
    para("The README documents task commands, service configuration, cache replay, and submission checks. The report reads generated outputs directly. Empty tables identify data or model runs that still need evidence.")

    page("Task 1 · Spark pipeline")
    para("Seattle SPD offence rows are filtered on offence date for 2022–2024 and downloaded in Socrata pages. Only fields needed for analysis are selected. The raw Parquet and incident API cache stay outside the archive. Spark removes exact duplicates, invalid dates, missing neighbourhoods, invalid coordinates, and points outside the Seattle polygon. Reports with multiple offences are reduced to one stable representative.")
    para("The NIBRS categories PERSON and PERSONS map to persons. PROPERTY maps to property. All remaining categories map to other. Multi-offence reports choose persons before property before other, then earliest occurrence and a stable hash. The rollup includes counts and the three most common representative offence types.")
    path_summary = OUT / "t1_summary.txt"
    if path_summary.exists():
        table(("Cleaning and retrieval audit",), [[line] for line in path_summary.read_text().splitlines()])
    else:
        para("Task 1 has no completed Spark audit yet.")

    page("Task 2 · Monthly neighbourhood outlook")
    para("The selected-month count divides the sum across three years by three. City share divides that neighbourhood’s selected-month sum by the city sum. Seasonal ratio divides the selected-month average by the average over all 36 months. The three rankings cover most reported incidents, largest seasonal increases and fewest reported incidents, with persons and property counts alongside.")
    for label in ("july", "october"):
        values = records(f"t2_outlook_{label}.csv")
        highest = sorted((row for row in values if row.get("rank_highest")),
                         key=lambda row: int(row["rank_highest"]))
        para(f"{label.title()} outlook", "Heading2")
        table(("Neighbourhood", "Average reports", "City share %", "Seasonal ratio"),
              [[row[k] for k in ("neighbourhood", "average_reported_incidents", "city_share_percent", "seasonal_ratio")]
               for row in highest][:5])

    page("Task 3 · Model comparison")
    para("Two providers receive identical neighbourhood names. Each estimates monthly counts and rates each neighbourhood from 1 to 5, first from memory, then with Task 1 averages included in CSV form. Code validates each answer and reports omitted, invented, duplicate, or invalid records. The average uses all 36 months. Spearman uses mean ranks for ties. Percentage error excludes zero actual counts.")
    comp = OUT / "t3_llm_answers.json"
    comparison = json.loads(comp.read_text())["runs"] if comp.exists() else []
    table(("Model / condition", "Spearman", "Top 5 overlap", "Median error %"),
          [[row["model"] + " / " + row["condition"], row["metrics"].get("spearman", "—"),
            row["metrics"].get("top_5_overlap", "—"), row["metrics"].get("median_percentage_error", "—")]
           for row in comparison])
    if len(comparison) == 4 and all(row["metrics"] for row in comparison):
        for row in comparison:
            para(f"{row['model']} / {row['condition']} · Missing {len(row['validation']['missing'])} · Invented {len(row['validation']['invented'])} · Validation issues {len(row['validation']['validation_errors'])}.")
        for provider in dict.fromkeys(row["provider"] for row in comparison):
            conditions = {row["condition"]: row["metrics"] for row in comparison
                          if row["provider"] == provider}
            untreated, supplied = conditions["without_data"], conditions["with_data"]
            x, y = untreated.get("spearman"), supplied.get("spearman")
            if x is not None and y is not None:
                direction = "rose" if y > x else "fell" if y < x else "held steady"
                para(f"{provider.title()} rank correlation {direction} from {x:.3f} to {y:.3f} when supplied the measured counts.")
        para("For a traveller’s answer, SafeStay uses the Task 1 rollup as the numeric source and labels standalone model counts as estimates.")
    else:
        para("The two-provider run is pending. A conclusion about reliability requires all four measured comparisons.")

    page("Task 4 · Hotel search")
    para("The Xotelo catalogue is filtered to Seattle hotel coordinates inside an MCPP boundary. Rates are searched per hotel with check-in, check-out, adults and USD. The app preserves all reported booking site rates, and identifies the cheapest rate, its site and the estimated total before separately charged taxes or fees.")
    para("A ray-casting implementation handles polygon boundaries and holes. Haversine distances select every alternative within 2 km. The budget comparison checks both the cheapest hotel overall and the cheapest outside the five highest-count neighbourhoods for the selected month.")
    hotels = records("t4_hotels.csv")
    priced = sorted((row for row in hotels if row["nightly_usd"]), key=lambda row: float(row["nightly_usd"]))
    if hotels:
        para(f"Hotel catalogue entries: {len(hotels)}. Hotels with a returned rate: {len(priced)}. Stay: {hotels[0]['check_in']} through {hotels[0]['check_out']}; guests: {hotels[0]['guests']}.")
    table(("Hotel", "Booking site", "USD / night", "Retrieved UTC"),
          [[row[k] for k in ("hotel", "cheapest_site", "nightly_usd", "retrieved_at")] for row in priced[:5]])
    nearby = records("t4_nearby.csv")
    if nearby:
        para("Nearby examples: " + ", ".join(dict.fromkeys(row["selected_hotel"] for row in nearby)))

    page("Task 5 · Assistant and grounding")
    para("The chat retains user turns and validated trip fields across Streamlit reruns. The extractor can ask for missing trip details or decline a request beyond Seattle travel planning. The answer stage receives selected result rows. The same number check gates generated summaries in Tasks 2 and 8. Cached price timestamps remain attached to the reported quotes.")
    para("Extraction system prompt", "Heading2")
    para(EXTRACT_PROMPT, "Compact")
    para("Answer and summary system prompt", "Heading2")
    para(SUMMARY_PROMPT, "Compact")

    page("Task 6 · When to visit")
    para("Seattle daily mean temperatures are filtered to 2020–2024. For each calendar month, the system measures how far its mean temperature is from 70°F and averages the citywide incident total over the same month in 2022–2024.")
    para("The score is 1 minus the weighted sum of min–max scaled temperature distance and incident count. The weights are 70% and 30%. The heavier weather weight reflects the visit-comfort objective. The smaller incident component describes historical reported activity without estimating individual risk.")
    table(("Rank", "Month", "Mean °F", "Distance °F", "Mean reports", "Score"),
          [[row["rank"], month_name[int(row["month"])], row["average_temperature_f"], row["distance_from_70_f"],
            row["average_reported_incidents"], row["score"]] for row in records("t6_best_months.csv")])

    page("Task 7 · Evaluation")
    para("The evaluation compares hand-labelled fields and routing decisions with the same assistant used in the app. Each request records the number check, elapsed time, live calls, and cache hits. Follow-up questions are evaluated on the fields they request. Appendix B must be incorporated before the graded run.")
    evaluations = records("t7_evaluation.csv")
    if evaluations:
        total = sum(int(row["fields_checked"]) for row in evaluations)
        matched = sum(int(row["fields_matched"]) for row in evaluations)
        table(("Measurement", "Result"), [
            ["Field matches", f"{matched}/{total}"],
            ["Correct actions", f"{sum(row['action_matches'] == 'True' and row['follow_up_fields_match'] != 'False' for row in evaluations)}/{len(evaluations)}"],
            ["Number checks passed", f"{sum(row['number_check_passed'] == 'True' for row in evaluations)}/{sum(bool(row['number_check_passed']) for row in evaluations)}"],
            ["Median latency", f"{median(float(row['seconds']) for row in evaluations):.3f} s"],
            ["Live calls", sum(int(row["live_api_calls"]) for row in evaluations)],
            ["Travel data mode", evaluations[0].get("data_mode", "Recorded data run")],
        ])
        if evaluations[0].get("data_mode") == "saved responses only":
            para("The model was allowed to call its provider. Hotel and attraction lookups replayed saved responses. This measures cache replay and model behavior. It does not measure uncached travel API latency or quote coverage for new stays.")
        para("Failure examples", "Heading2")
        misses = [row for row in evaluations if row["action_matches"] != "True" or row["all_fields_match"] != "True"
                  or row["follow_up_fields_match"] == "False" or row["number_check_passed"] == "False"]
        para("Observed mismatches: " + (", ".join(row["case"] for row in misses[:8]) or "none recorded."))
    else:
        para("The integrated model evaluation is pending. Counts from simulated providers are excluded.")

    page("Task 8 · Places and neighbourhoods")
    para("OpenStreetMap supplies named places and Wikipedia/Wikidata tags. Each place is assigned to an MCPP polygon and annotated with nearby hotel availability within 1 km and the month’s neighbourhood incident average.")
    para("Attraction weights are 45% for a Wikipedia/Wikidata tag, 30% for lower reported incident counts, and 25% for nearby hotel count capped at ten. Neighbourhood weights are 45% for attraction density by count, 25% for lower reported incidents, 20% for hotels within budget and 10% for a lower median within-budget price. Missing context earns zero for the relevant component.")
    for label in ("july", "october"):
        rows = records(f"t8_attractions_{label}.csv")
        para(f"{label.title()} ranked places", "Heading2")
        table(("Place", "Neighbourhood", "Nearby hotels", "Score"),
              [[row[k] for k in ("attraction", "neighbourhood", "hotels_within_1_km", "score")] for row in rows[:3]])
        area_rows = records(f"t8_neighbourhoods_{label}.csv")
        if area_rows:
            para("Highest-ranked neighbourhoods: " + ", ".join(row["neighbourhood"] for row in area_rows[:5]))
        source_path = OUT / f"t8_sources_{label}.json"
        if source_path.is_file():
            osm = json.loads(source_path.read_text(encoding="utf-8"))[0]
            para(f"{osm['name']} · retrieved {osm['retrieved_at']} UTC.", "Compact")

    page("Responsible use and limitations")
    para("The reported incident count reflects what gets reported, recorded and released. Visitor exposure also depends on time, activity and how many people use an area. The interface avoids guarantees about personal safety or labels that can stigmatise residents. Using counts as a ranking input can still change which areas users notice. The map and tables give the context behind the order.")
    para("A grounded response still needs semantic review. A number check verifies membership in the supplied facts, but the model can attach an otherwise valid number to the wrong statement. The app keeps the source tables visible. Hotel rates depend on date and occupancy and can change. The system does not reserve rooms or accept payments.")
    table(("Source", "Use and terms reference"), [
        ["Seattle SPD", "Public-domain incident data; dataset tazs-3rd5."],
        ["Seattle GIS", "Seattle Area Polygon and SPD MCPP; observe the City’s data terms and accuracy caveats."],
        ["OpenStreetMap / Overpass", "Credit OpenStreetMap contributors; ODbL details at openstreetmap.org/copyright."],
        ["Xotelo", "Use the public hotel listing and rate API and preserve quote conditions; xotelo.com."],
        ["Model providers", "Use the course-permitted free provider and follow its usage and rate limits."],
    ])
    para("Contributions", "Heading2")
    para(contributions.read_text(encoding="utf-8") if contributions else
         "Team member names and actual contributions await verification. Add the names and checked work before submission.")

    page("Appendix · AI use disclosure")
    para(disclosure.read_text(encoding="utf-8") if disclosure else
         "OpenAI Codex assisted with project planning, source, documentation, report generation and development checks. The submitting team must add who used each tool, which work it affected and what each member personally reviewed or changed. Include every complete AI development chat as a PDF in ai_transcripts/.")
    para("Task 3 comparison system prompt", "Heading2")
    para(PROMPT, "Compact")
    para("Task 3 user prompts and results are kept verbatim in t3_llm_answers.json after a run. The extraction user message contains the current request, previous user turns and validated trip state. Answer and ranking prompts supply only the result rows selected for summarization.")
    path.parent.mkdir(parents=True, exist_ok=True)

    def footer(canvas, doc):
        canvas.setFillColor(GREEN)
        canvas.setFont("Helvetica", 9)
        canvas.drawString(54, 32, "SafeStay Seattle · Group 5")
        canvas.drawRightString(558, 32, str(doc.page))

    SimpleDocTemplate(str(path), leftMargin=70, rightMargin=70, topMargin=52, bottomMargin=52,
                      title="SafeStay Seattle | Group 5").build(elements, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "submission/SafeStay-Report-DRAFT.pdf")
    parser.add_argument("--disclosure", type=Path)
    parser.add_argument("--contributions", type=Path)
    args = parser.parse_args()
    build(args.output, args.disclosure, args.contributions)
