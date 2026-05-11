"""
Geometry utilities for IntentionInferencer ✨

"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np
from shapely.errors import TopologicalError
from shapely.geometry import Polygon
from shapely.prepared import prep  # speed boost for many-queries‑vs‑one polygon

from IntentionInferencer.types import (
    BBox,
    CrossingPair,
    FRAME_HEIGHT,
    FRAME_WIDTH,
)

# --------------------------------------------------
# Bounding‑box helpers
# --------------------------------------------------
def bbox_to_poly(bbox: BBox) -> Polygon:
    """
    Convert axis-aligned BBox to a Shapely Polygon.
    Ordering = clockwise from top-left.
    """
    x, y, w, h = bbox.as_tuple()

    # Skip invalid boxes
    if w < 1e-2 or h < 1e-2:
        print(f"[WARN] Skipping degenerate bbox: w={w:.4f}, h={h:.4f}")
        return None

    try:
        return Polygon([
            (x, y),
            (x + w, y),
            (x + w, y + h),
            (x, y + h),
            (x, y)  #always close the loop
        ])
    except (ValueError, TopologicalError) as e:
        print(f"[ERROR] Failed to build polygon from bbox {bbox}: {e}")
        return None


def polys_from_bboxes(bboxes: Sequence[BBox]) -> List[Polygon]:
    """Vector convenience wrapper."""
    # return [bbox_to_poly(bb) for bb in bboxes]
    return [p for p in (bbox_to_poly(bb) for bb in bboxes) if p is not None]



# --------------------------------------------------
# Intersection & collision checks
# --------------------------------------------------
def intersects(poly_a: Polygon, poly_b: Polygon, margin: float = 0.0) -> bool:
    """
    Test whether two polygons intersect, optionally expanding each side
    by `margin` pixels as a safety buffer.
    """
    if margin > 0.0:
        return poly_a.buffer(margin).intersects(poly_b.buffer(margin))
    return poly_a.intersects(poly_b)


def crossing_pairs(
    bboxes: Sequence[BBox], margin: float = 0.0
) -> List[CrossingPair]:
    """
    Given a list of bounding boxes for the current frame,
    return the index pairs (i, j) that overlap.

    O(N²) but fine for modest counts; upgrade to an R-tree later if needed.
    """
    polys = polys_from_bboxes(bboxes)
    n = len(polys)
    clashes: List[CrossingPair] = []
    for i in range(n):
        for j in range(i + 1, n):
            if intersects(polys[i], polys[j], margin):
                clashes.append((i, j))
    return clashes


# --------------------------------------------------
# Mask ↔︎ polygon queries
# --------------------------------------------------
def rasterize_polygon(poly: Polygon) -> np.ndarray:
    """
    Rasterize a Shapely polygon to a binary mask of shape (H, W).

    Notes:
        * Applies simple cv2.fillPoly on an empty image.
        * Polygon is clipped to frame bounds automatically by cv2.
    """
    mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)

    # cv2 expects int32 pts array, so round & cast
    pts = np.array([[(int(x), int(y)) for x, y in poly.exterior.coords]], dtype=np.int32)
    cv2.fillPoly(mask, pts, color=1)
    return mask.astype(bool)


def mask_contains(poly: Polygon, region_mask: np.ndarray, any_pixel: bool = True) -> bool:
    """
    Check whether `poly` overlaps with non-zero pixels in `region_mask`.

    Parameters
    ----------
    poly : Polygon
        Object polygon.
    region_mask : ndarray bool/uint8 (H, W)
        Pre-computed binary mask for a region.
    any_pixel : bool
        True  ➜ returns True if any overlap.  
        False ➜ returns True only if all poly pixels sit inside region.

    Returns
    -------
    bool
    """
    obj_mask = rasterize_polygon(poly)

    # logical AND → overlapping pixels
    overlap = obj_mask & region_mask

    if any_pixel:
        return bool(overlap.any())

    # strict containment: every obj pixel must be inside region
    return bool((obj_mask & ~region_mask).sum() == 0)


# --------------------------------------------------
# Utils for one‑to‑many queries (speed‑friendly)
# --------------------------------------------------
def polygon_overlaps_any(poly: Polygon, masks: Sequence[np.ndarray]) -> bool:
    """Return True if polygon touches any of the supplied masks."""
    obj_mask = rasterize_polygon(poly)
    for m in masks:
        if (obj_mask & m).any():
            return True
    return False


def mask_violations(
    polys: Sequence[Polygon],
    masks_by_cat: dict[int, np.ndarray],
    forbidden_map: dict[int, Tuple[int, ...]],
    any_pixel: bool = True,
) -> List[Tuple[int, int]]:
    """
    Check each polygon against its category's forbidden regions.

    Parameters
    ----------
    polys : list[Polygon]
        Polygons for objects (same order as metadata outside this function).
    masks_by_cat : dict[RegionCat, mask ndarray]
        Region masks keyed by their category value (int for speed).
    forbidden_map : dict[ObjCat, tuple[RegionCat, ...]]
        Domain rule table (e.g. pedestrian→(MOTORWAY, GREEN_BELT)).
    any_pixel : bool
        Forwarded to `mask_contains`.

    Returns
    -------
    list[(obj_idx, region_cat)]
        Each tuple means object i violates region region_cat.
    """
    violations: List[Tuple[int, int]] = []
    for idx, (poly, obj_cat) in enumerate(polys):
        for reg_cat in forbidden_map.get(int(obj_cat), ()):
            if reg_cat not in masks_by_cat:
                continue
            if mask_contains(poly, masks_by_cat[int(reg_cat)], any_pixel):
                violations.append((idx, int(reg_cat)))
    return violations


__all__ = [
    "bbox_to_poly",
    "polys_from_bboxes",
    "intersects",
    "crossing_pairs",
    "rasterize_polygon",
    "mask_contains",
    "polygon_overlaps_any",
    "mask_violations",
]
