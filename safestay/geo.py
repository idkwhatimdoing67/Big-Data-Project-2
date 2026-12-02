"""Seattle WGS84 boundary lookup and distances without geometry libraries."""

from math import asin, cos, isfinite, radians, sin, sqrt

from safestay.http import ServiceError

ARCGIS = "https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services"
MCPP_URL = f"{ARCGIS}/MCPP/FeatureServer/0/query"
CITY_URL = f"{ARCGIS}/Seattle_Area_Polygon/FeatureServer/0/query"


def coordinates(lat, lon):
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    if isfinite(lat) and isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
        return lat, lon
    return None


def in_ring(x, y, ring):
    inside = False
    x1, y1 = ring[-1][:2]
    for vertex in ring:
        x2, y2 = vertex[:2]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if (abs(cross) <= 1e-12 and min(x1, x2) <= x <= max(x1, x2)
                and min(y1, y2) <= y <= max(y1, y2)):
            return True
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def in_polygon(lon, lat, rings):
    return bool(rings) and in_ring(lon, lat, rings[0]) and not any(
        in_ring(lon, lat, hole) for hole in rings[1:]
    )


def polygons(geojson):
    for feature in geojson["features"]:
        shape = feature.get("geometry") or {}
        if shape.get("type") == "Polygon":
            yield feature["properties"], shape["coordinates"]
        elif shape.get("type") == "MultiPolygon":
            for polygon in shape["coordinates"]:
                yield feature["properties"], polygon


def index_polygons(geojson, name_field=None):
    index = []
    for properties, rings in polygons(geojson):
        xs, ys = zip(*(point[:2] for point in rings[0]))
        name = str(properties.get(name_field, "")).strip().upper() if name_field else ""
        if name_field and not name:
            continue
        index.append((name, (min(xs), min(ys), max(xs), max(ys)), rings))
    return sorted(index, key=lambda value: value[0])


def find_polygon(lat, lon, index):
    for name, (west, south, east, north), rings in index:
        if west <= lon <= east and south <= lat <= north and in_polygon(lon, lat, rings):
            return name
    return None


def get_boundaries(http, *, city=False):
    result = http.request(
        "arcgis", CITY_URL if city else MCPP_URL,
        params={"where": "1=1", "outFields": "*", "returnGeometry": "true",
                "outSR": 4326, "f": "geojson"},
        validate=lambda value: isinstance(value, dict) and bool(value.get("features"))
        and not value.get("exceededTransferLimit"),
    )
    field = None
    if not city:
        properties = result.data["features"][0]["properties"]
        field = next((key for key in properties if key.upper() in {"MCPP", "MCPP_NAME", "NEIGHBORHOOD"}), None)
        if field is None:
            raise ServiceError("Seattle MCPP boundaries have an unexpected name field.")
    index = index_polygons(result.data, field)
    if not index:
        raise ServiceError("Seattle boundaries did not contain usable polygons.")
    return index, result


def haversine(lat1, lon1, lat2, lon2):
    a, b = radians(lat1), radians(lat2)
    value = sin((b - a) / 2) ** 2 + cos(a) * cos(b) * sin(radians(lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * asin(sqrt(min(1, value)))
