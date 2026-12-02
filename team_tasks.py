"""Production adapters used by SafeStay chat, the map, and evaluation."""

from datetime import date

from safestay import incidents, travel
from safestay.geo import get_boundaries
from safestay.http import ServiceError
from safestay.tasks import Results, Section, Source


def outlook(trip, http):
    return incidents.outlook(trip["month"])


def best_months(trip, http):
    return incidents.best_months(month=trip.get("month"))


def hotel_context(trip):
    month = trip.get("month") or date.fromisoformat(trip["check_in"]).month
    try:
        return incidents.outlook_rows(month, incidents.rollups())
    except ServiceError:
        return []


def hotels(trip, http):
    rows = travel.quotes(trip, http)
    sections = travel.hotel_sections(rows, trip, hotel_context(trip))
    preferences = trip.get("preferences", {})
    sites = [site.strip() for site in preferences.get("booking_sites", "").split(",") if site.strip()]
    if sites:
        count = preferences.get("hotel_count", "3")
        count = min(int(count), 10) if count.isdecimal() and int(count) > 0 else 3
        comparisons = []
        for row in rows:
            by_site = {rate["site"].casefold(): rate["nightly_usd"] for rate in row["booking_site_rates"]}
            rates = {site: by_site.get(site.casefold()) for site in sites}
            available = [rate for rate in rates.values() if rate is not None]
            if not available or (trip.get("max_price_per_night") is not None
                                 and min(available) > trip["max_price_per_night"]):
                continue
            comparisons.append((min(available), {"hotel": row["hotel"], **rates,
                                "quote_status": row["quote_status"], "retrieved_at": row["retrieved_at"]}))
        comparisons.sort(key=lambda item: (item[0], item[1]["hotel"]))
        sections.insert(0, Section("Requested booking-site comparison",
                                   [row for _, row in comparisons[:count]], travel.quote_sources(rows, trip),
                                   None if comparisons else "No quotes from the requested booking sites were available."))
    return Results(sections, hotel_points=rows)


def nearby(trip, http):
    rows = travel.quotes(trip, http)
    preferences = trip["preferences"]
    name = (preferences.get("hotel") or preferences["location"]).casefold().strip()
    selected = next((row for row in rows if row["hotel"].casefold() == name or row["hotel_id"].casefold() == name), None)
    if selected is None:
        matches = [row for row in rows if name in row["hotel"].casefold()]
        if len(matches) == 1:
            selected = matches[0]
    sources = travel.quote_sources(rows, trip)
    if selected is None and preferences.get("location"):
        spots, origin = travel.attraction_catalogue(http, get_boundaries(http)[0])
        matches = [spot for spot in spots if spot["attraction"].casefold() == name]
        if len(matches) == 1:
            spot = matches[0]
            selected = {"hotel_id": "", "hotel": spot["attraction"], "lat": spot["lat"], "lon": spot["lon"]}
            sources.append(Source("OpenStreetMap contributors", travel.OSM_CONDITIONS, origin.retrieved_at))
    if selected is None:
        raise ServiceError("I couldn't identify that hotel in the fetched Seattle catalogue. Use its full name from a hotel search.")
    return Results([Section(f"Alternatives near {selected['hotel']}", travel.nearby_options(rows, selected),
                            sources)])


def places(trip, http):
    return travel.place_results(trip, http)[0]


def map_results(trip, http):
    rows = []
    sections = []
    markers = []
    try:
        rows = travel.quotes(trip, http)
        sections = travel.hotel_sections(rows, trip, hotel_context(trip))
    except ServiceError as error:
        sections.append(Section("Hotel quotes", [], [], str(error)))
    try:
        recommendations, _, _ = travel.place_results(trip, http, hotel_rows=rows)
        sections.extend(recommendations.sections)
        markers = recommendations.attraction_points
    except ServiceError as error:
        sections.append(Section("Places and neighbourhoods", [], [], str(error)))
    return Results(sections, hotel_points=rows, attraction_points=markers)
