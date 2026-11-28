"""Task 4: Hotel search, rate fetching, budget filtering, and nearby alternatives."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from src.geo_utils import assign_neighbourhood, haversine_km

XOTELO_BASE_URL = "https://data.xotelo.com/api"
SEATTLE_LOCATION_KEY = "g60878"  # TripAdvisor/Xotelo location key for Seattle, WA
DEFAULT_CACHE_DIR = Path("cache/hotels")


def _default_cached_get(
    url: str,
    params: dict[str, Any],
    cache_key: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_live: bool = False,
    min_delay_sec: float = 1.0,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """
    Temporary local cached HTTP client.
    Replace with Member 3's shared cached HTTP client once published.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    hashed = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:24]
    cache_file = cache_dir / f"{hashed}.json"

    if not force_live and cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
        retrieved_at = datetime.fromisoformat(cached["retrieval_time_utc"])
        age_sec = int((datetime.now(timezone.utc) - retrieved_at).total_seconds())
        return cached["payload"], {
            "source": "xotelo",
            "retrieval_time_utc": cached["retrieval_time_utc"],
            "is_cached": True,
            "cache_age_seconds": age_sec,
            "api_unavailable": False,
        }

    try:
        time.sleep(min_delay_sec)
        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        now_iso = datetime.now(timezone.utc).isoformat()
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump({"retrieval_time_utc": now_iso, "payload": payload}, f)
        return payload, {
            "source": "xotelo",
            "retrieval_time_utc": now_iso,
            "is_cached": False,
            "cache_age_seconds": 0,
            "api_unavailable": False,
        }
    except Exception:
        # Fallback to cache if live call fails
        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                cached = json.load(f)
            retrieved_at = datetime.fromisoformat(cached["retrieval_time_utc"])
            age_sec = int((datetime.now(timezone.utc) - retrieved_at).total_seconds())
            return cached["payload"], {
                "source": "xotelo",
                "retrieval_time_utc": cached["retrieval_time_utc"],
                "is_cached": True,
                "cache_age_seconds": age_sec,
                "api_unavailable": True,
            }
        return None, {
            "source": "xotelo",
            "retrieval_time_utc": datetime.now(timezone.utc).isoformat(),
            "is_cached": False,
            "cache_age_seconds": None,
            "api_unavailable": True,
        }


def fetch_seattle_hotels(
    neighbourhoods: list[dict[str, Any]],
    limit: int = 50,
    force_live: bool = False,
    http_get: Callable = _default_cached_get,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch Seattle hotels with coordinates from Xotelo /list and assign neighbourhoods."""
    hotels: list[dict[str, Any]] = []
    offset = 0
    page_size = 30
    last_meta: dict[str, Any] = {}

    while len(hotels) < limit:
        params = {
            "location_key": SEATTLE_LOCATION_KEY,
            "offset": offset,
            "limit": page_size,
        }
        cache_key = f"xotelo_list_{SEATTLE_LOCATION_KEY}_{offset}_{page_size}"
        payload, meta = http_get(
            f"{XOTELO_BASE_URL}/list",
            params=params,
            cache_key=cache_key,
            force_live=force_live,
        )
        last_meta = meta
        if not payload:
            break

        items = payload.get("result", {}).get("list", [])
        if not items:
            break

        for item in items:
            geo = item.get("geo") or {}
            lat = geo.get("latitude")
            lon = geo.get("longitude")
            hotel_key = item.get("key")
            if lat is None or lon is None or not hotel_key:
                continue

            nb_id, nb_name = assign_neighbourhood(float(lat), float(lon), neighbourhoods)
            hotels.append(
                {
                    "hotel_id": hotel_key,
                    "hotel_name": item.get("name", "").strip(),
                    "lat": float(lat),
                    "lon": float(lon),
                    "neighbourhood_id": nb_id,
                    "neighbourhood_name": nb_name,
                }
            )
            if len(hotels) >= limit:
                break

        offset += page_size

    return hotels, last_meta


def fetch_hotel_rates(
    hotels: list[dict[str, Any]],
    check_in: str,
    nights: int,
    guests: int = 2,
    force_live: bool = False,
    http_get: Callable = _default_cached_get,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch per-site nightly rates from Xotelo /rates for each hotel."""
    check_in_dt = date.fromisoformat(check_in)
    check_out_dt = check_in_dt + timedelta(days=nights)
    check_out = check_out_dt.isoformat()

    results: list[dict[str, Any]] = []
    any_unavailable = False
    all_cached = True
    oldest_cache_age = 0
    latest_timestamp = ""

    for hotel in hotels:
        hotel_id = hotel["hotel_id"]
        params = {
            "hotel_key": hotel_id,
            "chk_in": check_in,
            "chk_out": check_out,
            "adults": guests,
            "currency": "USD",
        }
        cache_key = f"xotelo_rates_{hotel_id}_{check_in}_{check_out}_{guests}"
        payload, meta = http_get(
            f"{XOTELO_BASE_URL}/rates",
            params=params,
            cache_key=cache_key,
            force_live=force_live,
        )

        any_unavailable = any_unavailable or bool(meta.get("api_unavailable"))
        all_cached = all_cached and bool(meta.get("is_cached"))
        if meta.get("cache_age_seconds") is not None:
            oldest_cache_age = max(oldest_cache_age, int(meta["cache_age_seconds"]))
        latest_timestamp = meta.get("retrieval_time_utc", latest_timestamp)

        rates_list = (payload or {}).get("result", {}).get("rates", [])
        per_site_prices: dict[str, float] = {}
        for r in rates_list:
            site = r.get("name")
            price = r.get("rate")
            if site and price is not None:
                per_site_prices[str(site)] = float(price)

        if per_site_prices:
            cheapest_site = min(per_site_prices, key=per_site_prices.get)
            cheapest_nightly = per_site_prices[cheapest_site]
            stay_total = round(cheapest_nightly * nights, 2)
        else:
            cheapest_site = None
            cheapest_nightly = None
            stay_total = None

        results.append(
            {
                **hotel,
                "check_in": check_in,
                "check_out": check_out,
                "nights": nights,
                "guests": guests,
                "per_site_prices": json.dumps(per_site_prices, sort_keys=True),
                "cheapest_site": cheapest_site,
                "cheapest_nightly_rate": cheapest_nightly,
                "stay_total": stay_total,
                "source": meta.get("source", "xotelo"),
                "retrieval_time_utc": meta.get("retrieval_time_utc"),
                "is_cached": meta.get("is_cached"),
                "cache_age_seconds": meta.get("cache_age_seconds"),
            }
        )

    summary_meta = {
        "source": "xotelo",
        "retrieval_time_utc": latest_timestamp,
        "is_cached": all_cached,
        "cache_age_seconds": oldest_cache_age,
        "api_unavailable": any_unavailable,
        "check_in": check_in,
        "check_out": check_out,
        "nights": nights,
        "guests": guests,
    }
    return results, summary_meta


def filter_budget_options(
    hotels_with_rates: list[dict[str, Any]],
    max_price_per_night: float,
    high_incident_neighbourhood_ids: set[str] | list[str],
) -> dict[str, dict[str, Any] | None]:
    """Find cheapest hotel within budget overall and outside Task 2's top 5 neighbourhoods."""
    excluded = set(high_incident_neighbourhood_ids)
    within_budget = [
        h
        for h in hotels_with_rates
        if h.get("cheapest_nightly_rate") is not None
        and h["cheapest_nightly_rate"] <= max_price_per_night
    ]
    within_budget.sort(key=lambda h: (h["cheapest_nightly_rate"], h["hotel_name"]))

    cheapest_overall = within_budget[0] if within_budget else None
    outside_top5 = [h for h in within_budget if h.get("neighbourhood_id") not in excluded]
    cheapest_outside_top5 = outside_top5[0] if outside_top5 else None

    return {
        "cheapest_overall": cheapest_overall,
        "cheapest_outside_top5": cheapest_outside_top5,
    }


def find_nearby_hotels(
    selected_hotel_id: str,
    hotels_with_rates: list[dict[str, Any]],
    radius_km: float = 2.0,
) -> list[dict[str, Any]]:
    """Return every other hotel within radius_km of selected_hotel_id, cheapest first."""
    target = next((h for h in hotels_with_rates if h["hotel_id"] == selected_hotel_id), None)
    if target is None:
        return []

    nearby: list[dict[str, Any]] = []
    for h in hotels_with_rates:
        if h["hotel_id"] == selected_hotel_id:
            continue
        dist = haversine_km(target["lat"], target["lon"], h["lat"], h["lon"])
        if dist <= radius_km:
            nearby.append(
                {
                    "selected_hotel_id": target["hotel_id"],
                    "selected_hotel_name": target["hotel_name"],
                    "hotel_id": h["hotel_id"],
                    "hotel_name": h["hotel_name"],
                    "cheapest_nightly_rate": h.get("cheapest_nightly_rate"),
                    "cheapest_site": h.get("cheapest_site"),
                    "distance_km": round(dist, 3),
                    "neighbourhood_id": h.get("neighbourhood_id"),
                    "neighbourhood_name": h.get("neighbourhood_name"),
                }
            )

    # Sort cheapest first; put hotels without rates at the end; tie-break by distance
    nearby.sort(
        key=lambda x: (
            x["cheapest_nightly_rate"] is None,
            x["cheapest_nightly_rate"] if x["cheapest_nightly_rate"] is not None else float("inf"),
            x["distance_km"],
        )
    )
    return nearby