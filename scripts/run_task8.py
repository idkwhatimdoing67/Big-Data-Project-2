"""CLI runner to generate Task 8 outputs for two example months (July & October)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.attractions import (
    enrich_attractions,
    fetch_seattle_attractions,
    generate_task8_summary,
    rank_attractions,
    rank_neighbourhoods,
)
from src.geo_utils import load_seattle_neighbourhoods

GEOJSON_PATH = Path("data/input/seattle_neighbourhoods.geojson")
HOTELS_CSV = Path("outputs/t4_hotels.csv")
OUTPUT_DIR = Path("outputs")
EXAMPLE_MONTHS = [7, 10]
DEFAULT_BUDGET_USD = 250.0


def load_task2_month(month: int) -> pd.DataFrame:
    """Load Member 1's Task 2 CSV (or return empty DataFrame if not ready yet)."""
    path = OUTPUT_DIR / f"t2_outlook_{month}.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["neighbourhood_id", "monthly_incident_avg"])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    neighbourhoods = load_seattle_neighbourhoods(GEOJSON_PATH)
    hotels_with_rates = pd.read_csv(HOTELS_CSV).to_dict(orient="records")

    attractions, meta = fetch_seattle_attractions(neighbourhoods, force_live=False)
    print(f"Fetched {len(attractions)} Seattle attractions | meta={meta}")

    for month in EXAMPLE_MONTHS:
        task2_df = load_task2_month(month)
        enriched = enrich_attractions(attractions, hotels_with_rates, task2_df)

        top10 = rank_attractions(enriched, top_n=10)
        top5 = rank_neighbourhoods(
            enriched,
            hotels_with_rates,
            task2_df,
            max_price_per_night=DEFAULT_BUDGET_USD,
            top_n=5,
        )
        summary = generate_task8_summary(top10, top5, month)

        top10.to_csv(OUTPUT_DIR / f"t8_attractions_{month}.csv", index=False)
        top5.to_csv(OUTPUT_DIR / f"t8_neighbourhoods_{month}.csv", index=False)
        (OUTPUT_DIR / f"t8_summary_{month}.md").write_text(summary, encoding="utf-8")
        print(f"Saved Task 8 deliverables for month {month}.")


if __name__ == "__main__":
    main()