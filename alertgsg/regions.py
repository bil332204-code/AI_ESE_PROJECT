"""Named study regions (approximate bounding boxes, WGS84).

Boxes are deliberately generous rectangles around the forest areas; cells
without forest simply never get reliable alerts. Verify on a map before a
final experiment and adjust here if needed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    key: str
    name: str
    south: float
    west: float
    north: float
    east: float
    note: str

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.south, self.west, self.north, self.east)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.south + self.north) / 2, (self.west + self.east) / 2)

    def geojson(self) -> dict:
        s, w, n, e = self.bbox
        return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


REGIONS: dict[str, Region] = {
    r.key: r
    for r in [
        Region(
            "hazara",
            "Hazara forests (Galiyat, Siran, Kaghan), Khyber Pakhtunkhwa",
            33.90, 72.95, 35.10, 73.90,
            "Main study region. Temperate conifer forest; only DIST-ALERT covers ~34-35 N.",
        ),
        Region(
            "galiyat",
            "Galiyat / Ayubia National Park, Abbottabad",
            33.95, 73.30, 34.15, 73.50,
            "Small core area inside the Hazara box.",
        ),
        Region(
            "diamer",
            "Diamer and Astore forests, Gilgit-Baltistan",
            35.20, 73.60, 35.70, 74.60,
            "Second region: large conifer stands, reported timber smuggling.",
        ),
    ]
}


def get_region(key: str) -> Region:
    try:
        return REGIONS[key.lower()]
    except KeyError as exc:
        raise KeyError(f"Unknown region '{key}'. Known: {', '.join(REGIONS)}") from exc
