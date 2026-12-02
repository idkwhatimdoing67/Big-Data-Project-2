"""Convert a public Seattle OSM extract to a small cache for an Overpass outage."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from safestay.http import HttpCache

SOURCE = "https://download.bbbike.org/osm/bbbike/Seattle/Seattle.osm.pbf"
TYPES = {"museum", "gallery", "viewpoint", "zoo", "aquarium", "theme_park", "attraction"}


def convert(path, destination):
    import osmium

    elements = []

    class Attractions(osmium.SimpleHandler):
        def capture(self, feature, kind, identity, points):
            tags = {key: feature.tags.get(key) for key in ("name", "tourism", "leisure", "wikidata", "wikipedia")}
            if not tags["name"] or (tags["tourism"] not in TYPES and tags["leisure"] != "park"):
                return
            usable = [(point.lat, point.lon) for point in points if point.valid()]
            if usable:
                lat, lon = zip(*usable)
                elements.append({"type": kind, "id": identity, "tags": tags,
                                 "center": {"lat": (min(lat) + max(lat)) / 2,
                                            "lon": (min(lon) + max(lon)) / 2}})

        def node(self, node):
            self.capture(node, "node", node.id, [node.location])

        def way(self, way):
            if way.tags.get("name"):
                self.capture(way, "way", way.id, (node.location for node in way.nodes))

        def area(self, area):
            if not area.from_way() and area.tags.get("name"):
                self.capture(area, "relation", area.orig_id(),
                             (node.location for ring in area.outer_rings() for node in ring))

    Attractions().apply_file(str(path), locations=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({
        "source": SOURCE,
        "retrieved_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "elements": elements,
    }, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(elements)} tagged OSM elements to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extract", type=Path)
    args = parser.parse_args()
    convert(args.extract, HttpCache().directory / "osm_seattle_extract.json")
