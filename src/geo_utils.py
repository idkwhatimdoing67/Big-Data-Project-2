"""Spatial utilities for SafeStay (Member 2): GeoJSON loading, ray-casting, and Haversine."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def normalize_name(name: str) -> str:
    """Normalize neighbourhood names for reliable matching with Member 1."""
    return " ".join(name.strip().lower().replace("-", " ").split())


def load_seattle_neighbourhoods(
    geojson_path: str | Path,
    id_mapping_path: str | Path | None = None,
    name_property: str = "S_HOOD",
) -> list[dict[str, Any]]:
    """
    Load Seattle neighbourhood polygons from GeoJSON and align with Member 1's IDs.

    Args:
        geojson_path: Path to Seattle neighbourhood GeoJSON (coordinates in [lon, lat]).
        id_mapping_path: Optional JSON/CSV mapping normalized names -> {neighbourhood_id, neighbourhood_name}.
        name_property: GeoJSON feature property holding the neighbourhood name
                       (confirm exact key after downloading Appendix A GeoJSON).
    """
    with open(geojson_path, "r", encoding="utf-8") as f:
        geojson = json.load(f)

    id_map: dict[str, dict[str, str]] = {}
    if id_mapping_path and Path(id_mapping_path).exists():
        with open(id_mapping_path, "r", encoding="utf-8") as f:
            raw_map = json.load(f)
        for k, v in raw_map.items():
            id_map[normalize_name(k)] = v

    neighbourhoods: list[dict[str, Any]] = []
    for idx, feature in enumerate(geojson.get("features", [])):
        props = feature.get("properties", {})
        raw_name = (
            props.get(name_property)
            or props.get("name")
            or props.get("NAME")
            or f"Unknown_{idx}"
        )
        norm = normalize_name(str(raw_name))
        mapped = id_map.get(norm, {})

        neighbourhoods.append(
            {
                "neighbourhood_id": mapped.get("neighbourhood_id", norm.replace(" ", "_")),
                "neighbourhood_name": mapped.get("neighbourhood_name", str(raw_name).strip()),
                "geometry": feature.get("geometry", {}),
            }
        )
    return neighbourhoods


def _point_in_ring(lat: float, lon: float, ring: list[list[float]]) -> bool:
    """
    Ray-casting point-in-polygon test for a single linear ring.
    GeoJSON coordinates are [lon, lat].
    """
    inside = False
    n = len(ring)
    if n < 3:
        return False

    x, y = lon, lat
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]

        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-15) + xi
        )
        if intersects:
            inside = not inside
        j = i

    return inside


def _point_in_polygon_coords(lat: float, lon: float, polygon_coords: list[list[list[float]]]) -> bool:
    """Check if point is inside outer ring and NOT inside any inner hole rings."""
    if not polygon_coords:
        return False
    if not _point_in_ring(lat, lon, polygon_coords[0]):
        return False
    for hole in polygon_coords[1:]:
        if _point_in_ring(lat, lon, hole):
            return False
    return True


def point_in_geometry(lat: float, lon: float, geometry: dict[str, Any]) -> bool:
    """Support both GeoJSON Polygon and MultiPolygon geometries."""
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates", [])

    if geom_type == "Polygon":
        return _point_in_polygon_coords(lat, lon, coords)
    if geom_type == "MultiPolygon":
        return any(_point_in_polygon_coords(lat, lon, poly) for poly in coords)
    return False


def assign_neighbourhood(
    lat: float | None,
    lon: float | None,
    neighbourhoods: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    """Return (neighbourhood_id, neighbourhood_name) for a WGS84 (lat, lon) point."""
    if lat is None or lon is None:
        return None, None

    for nb in neighbourhoods:
        if point_in_geometry(lat, lon, nb["geometry"]):
            return nb["neighbourhood_id"], nb["neighbourhood_name"]
    return None, None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 points in kilometres."""
    r = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))