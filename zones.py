"""Geometry helpers: which approach zone is a point in?"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from .config import Approach

Point = Tuple[float, float]


def point_in_polygon(pt: Point, poly: Sequence[Point]) -> bool:
    """Ray-casting test. Counts how many polygon edges a horizontal ray from
    `pt` crosses; an odd number means the point is inside."""
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            x_cross = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def anchor_point(ltrb: Sequence[float], mode: str = "bottom_center") -> Point:
    """Reduce a bounding box to one point. Bottom-centre approximates where the
    wheels touch the road, which is more stable than the box centre for
    tall vehicles (buses/trucks) viewed from an elevated camera."""
    l, t, r, b = ltrb
    if mode == "center":
        return ((l + r) / 2.0, (t + b) / 2.0)
    return ((l + r) / 2.0, float(b))


class ZoneMap:
    def __init__(self, approaches: List[Approach]):
        self.approaches = approaches
        self.names = [a.name for a in approaches]

    def zone_of(self, pt: Point) -> Optional[str]:
        for a in self.approaches:
            if point_in_polygon(pt, a.polygon):
                return a.name
        return None
