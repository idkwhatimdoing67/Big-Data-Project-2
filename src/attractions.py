"""Task 8: OpenStreetMap attractions, enrichment, scoring, and Groq summary."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests

from src.geo_utils import assign_neighbourhood, haversine_km

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
DEFAULT_CACHE_DIR = Path("cache/overpass")

# Single Overpass query for Seattle covering all required Task 8 categories
SEATTLE_OVERPASS_QUERY = """
[out:json][timeout:60];
area["name"="Seattle"]["admin_level"="8"]->.seattle;
(
  nwr["tourism"~"^(museum|gallery|viewpoint|zoo|aquarium|theme_park|attraction)$"]["name"](area.seattle);
  nwr["leisure"="park"]["name"](area.seattle);
);
out center tags;
"""


def fetch_seattle_attractions(
    neighbourhoods: list[dict[str, Any]],
    force_live: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one Overpass query for Seattle attractions and assign neighbourhoods."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(SEATTLE_OVERPASS_QUERY.encode("utf-8")).hexdigest()[:24]
    cache_file = cache_dir / f"overpass_{key}.json"

    if not force_live and cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
        payload = cached["payload"]
        retrieved_at = datetime.fromisoformat(cached["retrieval_time_utc"])
        meta = {
            "source": "openstreetmap_overpass",
            "retrieval_time_utc": cached["retrieval_time_utc"],
            "is_cached": True,
            "cache_age_seconds": int((datetime.now(timezone.utc) - retrieved_at).total_seconds()),
        }
    else:
        time.sleep(1.0)
        resp = requests.post(
            OVERPASS_URL,
            data={"data": SEATTLE_OVERPASS_QUERY},
            headers={
                "User-Agent": "SafeStay-Seattle-Group05/1.0 (course-project)",
                "Accept": "application/json",
            },
            timeout=65,
        )
        resp.raise_for_status()
        payload = resp.json()
        now_iso = datetime.now(timezone.utc).isoformat()
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump({"retrieval_time_utc": now_iso, "payload": payload}, f)
        meta = {
            "source": "openstreetmap_overpass",
            "retrieval_time_utc": now_iso,
            "is_cached": False,
            "cache_age_seconds": 0,
        }

    seen_names: set[str] = set()
    attractions: list[dict[str, Any]] = []

    for el in payload.get("elements", []):
        tags = el.get("tags", {})
        name = tags.get("name", "").strip()
        if not name or name.lower() in seen_names:
            continue

        lat = el.get("lat") or (el.get("center") or {}).get("lat")
        lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if lat is None or lon is None:
            continue

        seen_names.add(name.lower())
        nb_id, nb_name = assign_neighbourhood(float(lat), float(lon), neighbourhoods)
        category = tags.get("tourism") or tags.get("leisure") or "attraction"
        has_wiki = bool(tags.get("wikipedia") or tags.get("wikidata"))

        attractions.append(
            {
                "attraction_id": f"{el.get('type', 'el')}_{el.get('id')}",
                "name": name,
                "category": category,
                "lat": float(lat),
                "lon": float(lon),
                "has_wiki": has_wiki,
                "neighbourhood_id": nb_id,
                "neighbourhood_name": nb_name,
            }
        )

    return attractions, meta


def _min_max_norm(series: pd.Series, invert: bool = False) -> pd.Series:
    """Scale a numeric series to [0, 1]. Handles constant/all-NaN series safely."""
    valid = series.dropna()
    if valid.empty:
        return pd.Series(0.0, index=series.index)
    lo, hi = valid.min(), valid.max()
    if hi == lo:
        norm = pd.Series(0.5, index=series.index)
    else:
        norm = (series - lo) / (hi - lo)
    norm = norm.fillna(0.0)
    return (1.0 - norm) if invert else norm


def enrich_attractions(
    attractions: list[dict[str, Any]],
    hotels_with_rates: list[dict[str, Any]],
    task2_month_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach Task 2 monthly incident average and Task 4 hotel proximity (within 1 km).
    Expects task2_month_df to have columns: ['neighbourhood_id', 'monthly_incident_avg'].
    """
    incident_lookup = (
        task2_month_df.set_index("neighbourhood_id")["monthly_incident_avg"].to_dict()
        if not task2_month_df.empty
        else {}
    )

    rows: list[dict[str, Any]] = []
    for attr in attractions:
        nearby_hotels = []
        for h in hotels_with_rates:
            if haversine_km(attr["lat"], attr["lon"], h["lat"], h["lon"]) <= 1.0:
                nearby_hotels.append(h)

        priced_nearby = [
            h for h in nearby_hotels if h.get("cheapest_nightly_rate") is not None
        ]
        if priced_nearby:
            cheapest = min(priced_nearby, key=lambda h: h["cheapest_nightly_rate"])
            cheapest_name = cheapest["hotel_name"]
            cheapest_price = cheapest["cheapest_nightly_rate"]
        else:
            cheapest_name = None
            cheapest_price = np.nan

        rows.append(
            {
                **attr,
                "monthly_incident_avg": incident_lookup.get(attr["neighbourhood_id"], np.nan),
                "hotels_within_1km": len(nearby_hotels),
                "cheapest_nearby_hotel_name": cheapest_name,
                "cheapest_nearby_hotel_price": cheapest_price,
            }
        )

    return pd.DataFrame(rows)


def rank_attractions(enriched_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Score and return top N attractions.
    Scoring rule (0-1 normalized):
      0.35 * has_wiki (notability)
    + 0.25 * hotels_within_1km (accessibility)
    + 0.20 * inverted cheapest_nearby_hotel_price (affordability)
    + 0.20 * inverted monthly_incident_avg (lower reported incidents)
    """
    df = enriched_df.copy()
    df["score"] = (
        0.35 * df["has_wiki"].astype(float)
        + 0.25 * _min_max_norm(df["hotels_within_1km"], invert=False)
        + 0.20 * _min_max_norm(df["cheapest_nearby_hotel_price"], invert=True)
        + 0.20 * _min_max_norm(df["monthly_incident_avg"], invert=True)
    ).round(4)

    df = df.sort_values(
        by=["score", "has_wiki", "hotels_within_1km", "name"],
        ascending=[False, False, False, True],
    )
    return df.head(top_n).reset_index(drop=True)


def rank_neighbourhoods(
    enriched_attractions_df: pd.DataFrame,
    hotels_with_rates: list[dict[str, Any]],
    task2_month_df: pd.DataFrame,
    max_price_per_night: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Aggregate per neighbourhood and return top N recommendations.
    Scoring rule (0-1 normalized):
      0.35 * attraction_count
    + 0.30 * inverted monthly_incident_avg (lower reported incidents)
    + 0.20 * budget_hotel_count
    + 0.15 * inverted median_budget_hotel_price
    """
    hotels_df = pd.DataFrame(hotels_with_rates)
    budget_hotels = hotels_df[
        hotels_df["cheapest_nightly_rate"].notna()
        & (hotels_df["cheapest_nightly_rate"] <= max_price_per_night)
    ]

    attr_counts = (
        enriched_attractions_df.dropna(subset=["neighbourhood_id"])
        .groupby(["neighbourhood_id", "neighbourhood_name"])
        .size()
        .reset_index(name="attraction_count")
    )

    hotel_agg = (
        budget_hotels.dropna(subset=["neighbourhood_id"])
        .groupby("neighbourhood_id")["cheapest_nightly_rate"]
        .agg(budget_hotel_count="count", median_budget_hotel_price="median")
        .reset_index()
    )

    nb_df = attr_counts.merge(
        task2_month_df[["neighbourhood_id", "monthly_incident_avg"]],
        on="neighbourhood_id",
        how="left",
    ).merge(hotel_agg, on="neighbourhood_id", how="left")

    nb_df["budget_hotel_count"] = nb_df["budget_hotel_count"].fillna(0).astype(int)
    nb_df["score"] = (
        0.35 * _min_max_norm(nb_df["attraction_count"], invert=False)
        + 0.30 * _min_max_norm(nb_df["monthly_incident_avg"], invert=True)
        + 0.20 * _min_max_norm(nb_df["budget_hotel_count"], invert=False)
        + 0.15 * _min_max_norm(nb_df["median_budget_hotel_price"], invert=True)
    ).round(4)

    nb_df = nb_df.sort_values(
        by=["score", "attraction_count", "neighbourhood_name"],
        ascending=[False, False, True],
    )
    return nb_df.head(top_n).reset_index(drop=True)


def generate_task8_summary(
    top10_attractions: pd.DataFrame,
    top5_neighbourhoods: pd.DataFrame,
    month: int,
    llm_call: Callable[[str, str], str] | None = None,
    number_check: Callable[[str, list[pd.DataFrame]], bool] | None = None,
) -> str:
    """
    Send both ranked tables to Groq and validate with Member 3's number check.
    Falls back to markdown tables if LLM or validation is unavailable.
    """
    system_prompt = (
        "You are SafeStay, a concise Seattle travel assistant. "
        "Write a traveller-friendly summary using ONLY the provided CSV tables. "
        "Always refer to crime figures as 'reported incidents'. "
        "Do not invent numbers or mention demographics."
    )
    user_prompt = (
        f"Selected month: {month}\n\n"
        f"Top 10 Attractions (CSV):\n{top10_attractions.to_csv(index=False)}\n\n"
        f"Top 5 Neighbourhoods (CSV):\n{top5_neighbourhoods.to_csv(index=False)}\n\n"
        "Summarize the top places to visit and recommended neighbourhoods."
    )

    if llm_call is not None:
        response = llm_call(system_prompt, user_prompt)
        if number_check is None or number_check(response, [top10_attractions, top5_neighbourhoods]):
            return response

    # Safe fallback: display tables directly
    return (
        f"## Top 10 Attractions (Month {month})\n\n"
        f"{top10_attractions.to_markdown(index=False)}\n\n"
        f"## Top 5 Neighbourhoods (Month {month})\n\n"
        f"{top5_neighbourhoods.to_markdown(index=False)}\n"
    )