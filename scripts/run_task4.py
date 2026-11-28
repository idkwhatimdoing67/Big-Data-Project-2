"""CLI runner to generate outputs/t4_hotels.csv and outputs/t4_nearby.csv."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.geo_utils import load_seattle_neighbourhoods
from src.hotels import fetch_hotel_rates, fetch_seattle_hotels, find_nearby_hotels

GEOJSON_PATH = Path("data/input/seattle_neighbourhoods.geojson")
OUTPUT_DIR = Path("outputs")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    neighbourhoods = load_seattle_neighbourhoods(GEOJSON_PATH)

    hotels, _ = fetch_seattle_hotels(neighbourhoods, limit=50, force_live=False)
    hotels_with_rates, meta = fetch_hotel_rates(
        hotels,
        check_in="2027-07-15",  # Future date within Xotelo's ~11-month window
        nights=3,
        guests=2,
        force_live=False,
    )

    hotels_df = pd.DataFrame(hotels_with_rates)
    hotels_df.to_csv(OUTPUT_DIR / "t4_hotels.csv", index=False)
    print(f"Saved {len(hotels_df)} hotels to outputs/t4_hotels.csv | meta={meta}")

    # Generate nearby alternatives for at least two selected hotels
    selected_ids = [h["hotel_id"] for h in hotels_with_rates[:2]]
    nearby_rows = []
    for hid in selected_ids:
        nearby_rows.extend(find_nearby_hotels(hid, hotels_with_rates, radius_km=2.0))

    nearby_df = pd.DataFrame(nearby_rows)
    nearby_df.to_csv(OUTPUT_DIR / "t4_nearby.csv", index=False)
    print(f"Saved {len(nearby_df)} nearby rows to outputs/t4_nearby.csv")


if __name__ == "__main__":
    main()