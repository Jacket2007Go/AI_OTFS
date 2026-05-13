"""
canyon_map.py — Urban canyon geometry: building corners, segment boundaries,
blockage checks, and intersection utilities for OTFS canyon scenarios.
"""

import numpy as np
import json
import os
from typing import List, Optional

# Default canyon layout: 3 segments separated by building corners.
# Coordinates in environment units (same scale as region_size = 1000).
DEFAULT_BUILDINGS: List[np.ndarray] = [
    # Building 1: left block
    np.array([[100, 200], [300, 200], [300, 400], [100, 400]], dtype=np.float32),
    # Building 2: centre block
    np.array([[400, 300], [600, 300], [600, 500], [400, 500]], dtype=np.float32),
    # Building 3: right block
    np.array([[700, 200], [900, 200], [900, 400], [700, 400]], dtype=np.float32),
]

# x-axis boundaries separating canyon segments:
#   Segment 0: x < 350   Segment 1: 350 ≤ x < 650   Segment 2: x ≥ 650
DEFAULT_SEGMENT_BOUNDARIES: List[float] = [350.0, 650.0]


def get_segment(position: np.ndarray,
                boundaries: Optional[List[float]] = None) -> int:
    """
    Assign a canyon segment index to a 2-D position (x, y) by x-coordinate.

    Returns
    -------
    segment_id : int  0 … len(boundaries)
    """
    if boundaries is None:
        boundaries = DEFAULT_SEGMENT_BOUNDARIES
    x = float(position[0])
    for i, bnd in enumerate(boundaries):
        if x < bnd:
            return i
    return len(boundaries)


def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def _on_segment(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
    return (min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and
            min(p[1], r[1]) <= q[1] <= max(p[1], r[1]))


def _segments_intersect(p1: np.ndarray, p2: np.ndarray,
                         p3: np.ndarray, p4: np.ndarray) -> bool:
    """Return True if line segment p1-p2 intersects segment p3-p4."""
    d1 = _cross(p3, p4, p1)
    d2 = _cross(p3, p4, p2)
    d3 = _cross(p1, p2, p3)
    d4 = _cross(p1, p2, p4)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
       ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    if d1 == 0 and _on_segment(p3, p1, p4): return True
    if d2 == 0 and _on_segment(p3, p2, p4): return True
    if d3 == 0 and _on_segment(p1, p3, p2): return True
    if d4 == 0 and _on_segment(p1, p4, p2): return True
    return False


def is_blocked(pos_a: np.ndarray, pos_b: np.ndarray,
               buildings: Optional[List[np.ndarray]] = None) -> bool:
    """
    Return True if the LOS between pos_a and pos_b is blocked by a building edge.
    """
    if buildings is None:
        buildings = DEFAULT_BUILDINGS
    pa = pos_a.astype(np.float64)
    pb = pos_b.astype(np.float64)
    for bldg in buildings:
        n = len(bldg)
        for i in range(n):
            ea = bldg[i].astype(np.float64)
            eb = bldg[(i + 1) % n].astype(np.float64)
            if _segments_intersect(pa, pb, ea, eb):
                return True
    return False


def blockage_attenuation(pos_a: np.ndarray, pos_b: np.ndarray,
                          buildings: Optional[List[np.ndarray]] = None,
                          att_db: float = 20.0) -> float:
    """
    Return linear attenuation factor (0, 1] for canyon blockage.

    1.0  → unblocked LOS
    10^(-att_db/10) → blocked NLOS
    """
    if is_blocked(pos_a, pos_b, buildings):
        return float(10.0 ** (-att_db / 10.0))
    return 1.0


def load_canyon_layout(config_path: Optional[str]) -> dict:
    """
    Load canyon geometry from a JSON config file.
    Falls back to defaults when config_path is None.

    Expected JSON::

        {
            "buildings": [[[x0,y0],[x1,y1],...], ...],
            "segment_boundaries": [350.0, 650.0]
        }
    """
    if config_path is None:
        return {
            "buildings":           DEFAULT_BUILDINGS,
            "segment_boundaries":  DEFAULT_SEGMENT_BOUNDARIES,
        }
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Canyon layout config not found: {config_path}")
    with open(config_path, "r") as f:
        data = json.load(f)
    buildings  = [np.array(b, dtype=np.float32) for b in data["buildings"]]
    boundaries = [float(x) for x in data.get("segment_boundaries",
                                               DEFAULT_SEGMENT_BOUNDARIES)]
    return {"buildings": buildings, "segment_boundaries": boundaries}
