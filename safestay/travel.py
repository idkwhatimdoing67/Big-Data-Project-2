"""Tasks 4 and 8, Xotelo quotes and OpenStreetMap recommendations."""

import json
import os
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from math import isfinite
from statistics import median

from safestay.assistant import QUOTE_HORIZON_DAYS, today_in_seattle
from safestay.geo import MCPP_URL, coordinates, find_polygon, get_boundaries, haversine
from safestay.http import ApiResponse, HttpCache, ServiceError
from safestay.incidents import incident_source, outlook_lists, outlook_rows, rollups
from safestay.tasks import Results, Section, Source

XOTELO = "https://data.xotelo.com/api"
SERPAPI = "https://serpapi.com/search.json"
OVERPASS = ("https://overpass.private.coffee/api/interpreter",
            "https://overpass-api.de/api/interpreter",
            "https://z.overpass-api.de/api/interpreter")
OSM_CONDITIONS = "https://www.openstreetmap.org/copyright"
USER_AGENT = {"User-Agent": "SafeStay-CS4371-Group05/1.0 (Seattle coursework)"}
SEATTLE = "(47.48,-122.46,47.75,-122.22)"
OSM_QUERY = f"""[out:json][timeout:25];
(
  nwr["tourism"~"^(museum|gallery|viewpoint|zoo|aquarium|theme_park|attraction)$"]["name"]{SEATTLE};
  nwr["leisure"="park"]["name"]{SEATTLE};
);
out tags center;"""


def provider_result(data, field):
    return (isinstance(data, dict) and data.get("error") is None
            and isinstance(data.get("result"), dict) and isinstance(data["result"].get(field), list))


def reference_stay(month, today=None):
    today = today or today_in_seattle()
    first = date(today.year, month, 1)
    preferred = first.replace(day=15)
    if preferred <= today:
        preferred = preferred.replace(year=today.year + 1)
    if preferred > today + timedelta(days=335):
        earlier = preferred.replace(day=1)
        if earlier > today:
            preferred = earlier
    return preferred


def with_stay(trip):
    trip = dict(trip)
    if not all(trip.get(key) for key in ("check_in", "nights", "guests")):
        trip["reference_stay"] = True
    if not trip.get("check_in"):
        trip["check_in"] = reference_stay(trip["month"]).isoformat()
    trip.setdefault("nights", 3)
    trip.setdefault("guests", 2)
    trip.setdefault("max_price_per_night", 180)
    return trip


def quote_bounds(trip):
    start = date.fromisoformat(trip["check_in"])
    end = start + timedelta(days=trip["nights"])
    today = today_in_seattle()
    if start <= today or end > today + timedelta(days=QUOTE_HORIZON_DAYS):
        raise ServiceError("Choose future stay dates within roughly 11 months for hotel quotes.")
    return start.isoformat(), end.isoformat()


def get_catalogue(http, boundaries, size):
    hotels = []
    seen = set()
    for offset in range(0, 300, 30):
        result = http.request("xotelo", f"{XOTELO}/list",
                              params={"location_key": "g60878", "limit": 30, "offset": offset},
                              timeout=(5, 18), validate=lambda data: provider_result(data, "list"))
        page = result.data["result"]["list"]
        for entry in page:
            geo = entry.get("geo") or {}
            point = coordinates(geo.get("latitude"), geo.get("longitude"))
            if not (point and entry.get("name") and entry.get("key") and entry["key"] not in seen):
                continue
            if str(entry.get("accommodation_type", "")).casefold() != "hotel":
                continue
            area = find_polygon(*point, boundaries)
            if not area:
                continue
            seen.add(entry["key"])
            hotels.append({"hotel_id": entry["key"], "hotel": entry["name"],
                           "lat": point[0], "lon": point[1], "neighbourhood": area})
            if len(hotels) == size:
                return hotels
        if len(page) < 30:
            break
    return hotels


def backup_quotes(http, start, end, guests, boundaries):
    response = http.request(
        "serpapi", SERPAPI, params={"engine": "google_hotels", "q": "Seattle, Washington hotels",
                                   "check_in_date": start, "check_out_date": end, "adults": guests,
                                   "currency": "USD", "gl": "us", "hl": "en"},
        query_auth={"api_key": os.getenv("SERPAPI_API_KEY", "")},
        required_env=("SERPAPI_API_KEY",), timeout=(4, 12), failure_cooldown=300,
        validate=lambda value: isinstance(value, dict) and isinstance(value.get("properties"), list)
        and not value.get("error"),
    )
    rows = []
    for item in response.data["properties"]:
        name = item.get("name")
        gps = item.get("gps_coordinates") or {}
        point = coordinates(gps.get("latitude"), gps.get("longitude"))
        area = find_polygon(*point, boundaries) if point else None
        if not name or not area or item.get("type") != "hotel":
            continue
        rates = []
        for price in item.get("prices") or []:
            nightly = (price.get("rate_per_night") or {}).get("extracted_before_taxes_fees")
            if price.get("source") and type(nightly) in (int, float) and isfinite(nightly) and nightly > 0:
                rates.append({"site": price["source"], "nightly_usd": float(nightly)})
        if not rates:
            nightly = (item.get("rate_per_night") or {}).get("extracted_before_taxes_fees")
            if type(nightly) in (int, float) and isfinite(nightly) and nightly > 0:
                rates.append({"site": "Google Hotels (site unspecified)", "nightly_usd": float(nightly)})
        if not rates:
            continue
        rates.sort(key=lambda rate: (rate["nightly_usd"], rate["site"]))
        cheapest = rates[0]
        nights = (date.fromisoformat(end) - date.fromisoformat(start)).days
        rows.append({"hotel_id": "serpapi:" + str(item.get("property_token") or name),
                     "hotel": name, "lat": point[0], "lon": point[1], "neighbourhood": area,
                     "check_in": start, "check_out": end, "nights": nights, "guests": guests,
                     "booking_site_rates": rates, "cheapest_site": cheapest["site"],
                     "nightly_usd": cheapest["nightly_usd"],
                     "stay_total_usd": round(cheapest["nightly_usd"] * nights, 2),
                     "retrieved_at": response.retrieved_at, "provider_quote_at": None,
                     "quote_status": "cached backup" if response.cached else "live backup",
                     "quote_provider": "SerpApi Google Hotels"})
    return rows


def quotes(trip, http):
    if trip.get("saved_quotes_only") and not http.offline:
        http = HttpCache(http.directory, offline=True)
    start, end = quote_bounds(trip)
    boundaries, _ = get_boundaries(http)
    size = int(trip.get("hotel_limit", 50))
    primary_error = None
    try:
        catalogue = get_catalogue(http, boundaries, size)
    except ServiceError as error:
        primary_error, catalogue = error, []
    background = trip.get("background_quotes", False)
    rows = []
    for hotel in catalogue:
        params = {"hotel_key": hotel["hotel_id"], "chk_in": start, "chk_out": end,
                  "adults": trip["guests"], "rooms": 1, "currency": "USD"}
        rates, received, provider_time, status = [], None, None, "unavailable"
        try:
            result = http.request("xotelo", f"{XOTELO}/rates", params=params,
                                  refresh=bool(trip.get("refresh_quotes")), fallback=True,
                                  timeout=(3, 5) if background else (5, 12),
                                  failure_cooldown=300 if background else 0,
                                  validate=lambda data: provider_result(data, "rates"))
        except ServiceError:
            result = None
        if result:
            received = result.retrieved_at
            status = "cached fallback" if result.stale else ("cached" if result.cached else "live")
            timestamp = result.data.get("timestamp")
            if type(timestamp) in (int, float) and 1e9 <= timestamp < 1e14:
                provider_time = datetime.fromtimestamp(
                    timestamp / 1000 if timestamp > 1e11 else timestamp, timezone.utc,
                ).isoformat()
            for rate in result.data["result"]["rates"]:
                nightly = rate.get("rate")
                if rate.get("name") and type(nightly) in (int, float) and isfinite(nightly) and nightly > 0:
                    rates.append({"site": rate["name"], "nightly_usd": float(nightly)})
        rates.sort(key=lambda rate: (rate["nightly_usd"], rate["site"]))
        cheapest = rates[0] if rates else {}
        value = cheapest.get("nightly_usd")
        rows.append({
            **hotel, "check_in": start, "check_out": end, "nights": trip["nights"],
            "guests": trip["guests"], "booking_site_rates": rates,
            "cheapest_site": cheapest.get("site"), "nightly_usd": value,
            "stay_total_usd": round(value * trip["nights"], 2) if value is not None else None,
            "retrieved_at": received, "provider_quote_at": provider_time, "quote_status": status,
        })
    if not rows or any(row["quote_status"] == "unavailable" for row in rows):
        try:
            backup = backup_quotes(http, start, end, trip["guests"], boundaries)
        except ServiceError:
            if primary_error:
                raise primary_error
            return rows
        if not rows:
            return backup[:size]
        by_name = {}
        for row in backup:
            name = re.sub(r"[^a-z0-9]", "", row["hotel"].casefold())
            by_name.setdefault(name, []).append(row)
        for i, row in enumerate(rows):
            if row["quote_status"] != "unavailable":
                continue
            name = re.sub(r"[^a-z0-9]", "", row["hotel"].casefold())
            matches = [quote for quote in by_name.get(name, [])
                       if haversine(row["lat"], row["lon"], quote["lat"], quote["lon"]) < 0.25]
            if len(matches) == 1:
                rows[i] = {**matches[0], **{key: row[key] for key in
                           ("hotel_id", "hotel", "lat", "lon", "neighbourhood")}}
    return rows


def quote_sources(rows, trip):
    detail = (f"{'Reference stay' if trip.get('reference_stay') else 'Stay'} "
              f"{trip['check_in']}, {trip['nights']} nights, {trip['guests']} guests. "
              "Shown rates exclude any taxes or fees outside the provider nightly rate.")
    local = [row for row in rows if row.get("quote_provider") != "SerpApi Google Hotels"]
    backup = [row for row in rows if row.get("quote_provider") == "SerpApi Google Hotels"]
    sources = []
    for name, url, quotes in (("Xotelo hotel quotes", "https://xotelo.com/", local),
                              ("SerpApi Google Hotels backup", "https://serpapi.com/google-hotels-api", backup)):
        if not quotes and (rows or name != "Xotelo hotel quotes"):
            continue
        stamps = [row["retrieved_at"] for row in quotes if row["retrieved_at"]]
        statuses = {row["quote_status"].split()[0] for row in quotes if row["retrieved_at"]}
        cached = True if statuses == {"cached"} else False if statuses == {"live"} else None
        sources.append(Source(name, url, min(stamps) if stamps else None, cached, detail))
    return [*sources, Source("Seattle SPD MCPP boundary polygons", MCPP_URL)]


def hotel_sections(rows, trip, incident_rows):
    priced = sorted((row for row in rows if row["nightly_usd"] is not None),
                    key=lambda row: (row["nightly_usd"], row["hotel"]))
    limit = trip.get("max_price_per_night")
    budget = [row for row in priced if limit is None or row["nightly_usd"] <= limit]
    top = {row["neighbourhood"] for row in outlook_lists(incident_rows)[0][1]} if incident_rows else set()
    outside = [row for row in budget if row["neighbourhood"] not in top] if top else []
    highlights = [
        {"option": label, "hotel": row["hotel"], "neighbourhood": row["neighbourhood"],
         "booking_site": row["cheapest_site"], "nightly_usd": row["nightly_usd"],
         "stay_total_usd": row["stay_total_usd"], "retrieved_at": row["retrieved_at"],
         "quote_status": row["quote_status"]}
        for label, choices in (("Cheapest within budget" if limit is not None else "Cheapest hotel", budget),
                               ("Cheapest outside the areas with the most reported incidents", outside))
        for row in choices[:1]
    ]
    failures = sum(row["quote_status"] == "unavailable" for row in rows)
    stale = sum(row["quote_status"] == "cached fallback" for row in rows)
    messages = []
    if failures and trip.get("saved_quotes_only"):
        messages.append("Some hotels have no saved quote for this stay.")
    elif failures or stale:
        messages.append("The rate service did not answer some requests. Matching saved quotes are marked as cached fallback.")
    if not budget:
        messages.append("No returned quote was within the selected budget." if limit is not None
                        else "No nightly prices were available for this stay.")
    elif top and not outside:
        messages.append("No returned quote within budget was outside the highest-count neighbourhoods.")
    if not incident_rows:
        messages.append("The incident outlook is unavailable, so the area-filtered option could not be calculated.")
    sources = quote_sources(rows, trip)
    return [
        Section("Cheapest hotel options", highlights, sources + ([incident_source()] if incident_rows else []),
                " ".join(messages) or None),
        Section("Hotel rates by booking site", display_quotes(sorted(rows, key=lambda row: (
            row["nightly_usd"] is None, row["nightly_usd"] or 0, row["hotel"],
        ))), sources),
    ]


def display_quotes(rows):
    return [{key: value for key, value in row.items() if key not in {"booking_site_rates", "hotel_id"}}
            | {"booking_site_rates": "; ".join(f"{rate['site']} ${rate['nightly_usd']:.2f}"
                                              for rate in row["booking_site_rates"])}
            for row in rows]


def nearby_rows(rows, selected):
    for row in rows:
        if row["hotel_id"] == selected["hotel_id"]:
            continue
        distance = haversine(selected["lat"], selected["lon"], row["lat"], row["lon"])
        if distance <= 2:
            yield {"selected_hotel": selected["hotel"], "hotel": row["hotel"], "neighbourhood": row["neighbourhood"],
                   "distance_km": round(distance, 4), "nightly_usd": row["nightly_usd"],
                   "cheapest_site": row["cheapest_site"], "retrieved_at": row["retrieved_at"],
                   "quote_status": row["quote_status"]}


def nearby_options(rows, selected):
    return sorted(nearby_rows(rows, selected),
                  key=lambda row: (row["nightly_usd"] is None, row["nightly_usd"] or 0,
                                   row["distance_km"], row["hotel"]))


def attraction_catalogue(http, boundaries):
    configured = os.getenv("OVERPASS_URL")
    endpoints = (configured,) if configured else OVERPASS
    extract = http.directory / "osm_seattle_extract.json"
    result = None
    failure = None

    def fetch(client, endpoint):
        response = client.request("overpass", endpoint, params={"data": OSM_QUERY},
                                  headers=USER_AGENT, timeout=(5, 35),
                                  validate=lambda data: isinstance(data, dict) and
                                  bool(data.get("elements")) and not data.get("remark"))
        return ApiResponse({**response.data, "source": endpoint},
                           response.retrieved_at, response.cached)

    if not configured:
        saved = HttpCache(http.directory, offline=True)
        for endpoint in endpoints:
            try:
                result = fetch(saved, endpoint)
                http.cache_hits += saved.cache_hits
                break
            except ServiceError:
                continue
    if result is None and (configured or not extract.is_file()):
        for endpoint in endpoints:
            try:
                result = fetch(http, endpoint)
                break
            except ServiceError as error:
                failure = error
    if result is None:
        if not extract.is_file():
            raise failure or ServiceError("No saved Seattle attraction data.")
        data = json.loads(extract.read_text(encoding="utf-8"))
        result = ApiResponse(data, data["retrieved_at"], True)
    results = {}
    for element in result.data["elements"]:
        tags = element.get("tags") or {}
        name = (tags.get("name") or "").strip()
        position = element.get("center", element)
        point = coordinates(position.get("lat"), position.get("lon"))
        if not (name and point):
            continue
        area = find_polygon(*point, boundaries)
        if not area:
            continue
        row = {"osm_id": f"{element['type']}/{element['id']}", "attraction": name,
               "type": tags.get("tourism") or tags.get("leisure"), "lat": point[0], "lon": point[1],
               "neighbourhood": area, "has_wikipedia_or_wikidata": bool(tags.get("wikipedia") or tags.get("wikidata"))}
        key = (name.casefold(), area)
        previous = results.get(key)
        if previous is None or row["has_wikipedia_or_wikidata"] and not previous["has_wikipedia_or_wikidata"]:
            results[key] = row
    if len(results) < 30:
        raise ServiceError("OpenStreetMap returned fewer than 30 named attractions in Seattle neighbourhoods.")
    return sorted(results.values(), key=lambda row: (row["attraction"], row["osm_id"])), result


def place_rankings(attractions, hotels, incidents, budget):
    count = {row["neighbourhood"]: row["average_reported_incidents"] for row in incidents}
    max_incidents = max(count.values(), default=1) or 1
    priced = [row for row in hotels if row["nightly_usd"] is not None]
    areas = Counter(row["neighbourhood"] for row in attractions)
    budget_rates = defaultdict(list)
    for row in priced:
        if row["nightly_usd"] <= budget:
            budget_rates[row["neighbourhood"]].append(row["nightly_usd"])
    neighbourhoods = []
    max_attractions = max(areas.values(), default=1)
    max_budget_hotels = max(1, max((len(items) for items in budget_rates.values()), default=0))
    for area in sorted(set(areas) | set(count) | set(budget_rates)):
        observed = count.get(area)
        rates = budget_rates[area]
        middle = median(rates) if rates else None
        # Unknown incident context earns no incident component.
        incident_component = 1 - observed / max_incidents if observed is not None else 0
        score = (0.45 * areas[area] / max_attractions
                 + 0.25 * incident_component
                 + 0.20 * len(rates) / max_budget_hotels
                 + 0.10 * (1 - middle / budget if middle is not None else 0))
        neighbourhoods.append({"neighbourhood": area, "attraction_count": areas[area],
                               "average_reported_incidents": observed, "budget_hotels": len(rates),
                               "median_nightly_usd": middle, "score": round(score, 6)})
    place_rows = []
    for spot in attractions:
        adjacent = [row for row in hotels if haversine(spot["lat"], spot["lon"], row["lat"], row["lon"]) <= 1]
        available = sorted((row for row in adjacent if row["nightly_usd"] is not None),
                           key=lambda row: (row["nightly_usd"], row["hotel"]))
        cheapest = available[0] if available else {}
        observed = count.get(spot["neighbourhood"])
        incident_component = 1 - observed / max_incidents if observed is not None else 0
        score = (0.45 * spot["has_wikipedia_or_wikidata"] + 0.30 * incident_component
                 + 0.25 * min(len(adjacent), 10) / 10)
        place_rows.append({**spot, "average_reported_incidents": observed, "hotels_within_1_km": len(adjacent),
                           "cheapest_nearby_hotel": cheapest.get("hotel"),
                           "nearby_nightly_usd": cheapest.get("nightly_usd"),
                           "quote_retrieved_at": cheapest.get("retrieved_at"),
                           "quote_status": cheapest.get("quote_status"), "score": round(score, 6)})
    neighbourhoods.sort(key=lambda row: (-row["score"], row["neighbourhood"]))
    place_rows.sort(key=lambda row: (-row["score"], row["attraction"], row["osm_id"]))
    return ([{"rank": i, **row} for i, row in enumerate(place_rows, 1)],
            [{"rank": i, **row} for i, row in enumerate(neighbourhoods, 1)])


def place_results(trip, http, *, hotel_rows=None):
    trip = with_stay(trip)
    boundaries, boundaries_response = get_boundaries(http)
    attractions, osm = attraction_catalogue(http, boundaries)
    interest = trip.get("preferences", {}).get("interest", "").casefold()
    spot_type = {"museums": "museum", "galleries": "gallery", "parks": "park",
                 "zoos": "zoo", "aquariums": "aquarium", "viewpoints": "viewpoint"}.get(interest, interest)
    if spot_type in {"museum", "gallery", "park", "zoo", "aquarium", "viewpoint"}:
        attractions = [spot for spot in attractions if spot["type"] == spot_type]
    incident_rows = outlook_rows(trip["month"], rollups())
    warning = None
    if hotel_rows is None:
        try:
            hotel_rows = quotes(trip, http)
        except ServiceError as error:
            hotel_rows, warning = [], str(error)
        if trip.get("saved_quotes_only") and any(row["quote_status"] == "unavailable" for row in hotel_rows):
            warning = "Some hotels have no saved rates for this stay."
    if not any(row["nightly_usd"] is not None for row in hotel_rows):
        warning = "Hotel rates are unavailable for this stay. Rankings use the available attraction and incident data."
    places, neighbourhoods = place_rankings(attractions, hotel_rows, incident_rows, trip["max_price_per_night"])
    sources = [
        Source("OpenStreetMap contributors via BBBike extract" if "bbbike.org" in osm.data["source"]
               else "OpenStreetMap contributors via Overpass", OSM_CONDITIONS, osm.retrieved_at,
               detail=osm.data["source"]),
        incident_source(),
        Source("Seattle SPD MCPP boundary polygons", MCPP_URL, boundaries_response.retrieved_at),
        *(source for source in quote_sources(hotel_rows, trip) if source.url != MCPP_URL),
    ]
    sections = [Section("Top 10 places to visit", places[:10], sources, warning),
                Section("Top 5 neighbourhoods", neighbourhoods[:5], sources)]
    if trip.get("show_sightseeing_hotels") and hotel_rows:
        hotel_list = []
        for hotel in hotel_rows:
            coverage = sum(haversine(hotel["lat"], hotel["lon"], place["lat"], place["lon"]) <= 1
                           for place in places[:10])
            hotel_list.append(dict(hotel, recommended_places_within_1_km=coverage))
        hotel_list.sort(key=lambda row: (-row["recommended_places_within_1_km"],
                                         row["nightly_usd"] is None, row["nightly_usd"] or 0, row["hotel"]))
        sections.append(Section("Hotels near recommended places", display_quotes(hotel_list), sources))
    return Results(sections, attraction_points=attractions), places, neighbourhoods
