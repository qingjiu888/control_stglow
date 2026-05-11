"""
Rule engine for IntentionInferencer 💡

Defines which object categories are FORBIDDEN in which semantic regions. 

"""

from __future__ import annotations

from typing import Tuple

from .types import ObjCat, RegionCat

# --------------------------------------------------
# Default forbidden‑region table 🛑
# --------------------------------------------------
# Each entry maps an ObjCat ➜ tuple of RegionCat that are off limits.
DEFAULT_FORBIDDEN_MAP: dict[ObjCat, Tuple[RegionCat, ...]] = {
    # 🚶‍♂️ Pedestrians / People
    ObjCat.IGNORED:    (RegionCat.MOTORWAY, RegionCat.GREEN_BELT),
    ObjCat.PEDESTRIAN: (RegionCat.MOTORWAY, RegionCat.GREEN_BELT),
    ObjCat.PEOPLE:     (RegionCat.MOTORWAY, RegionCat.GREEN_BELT),

    # 🚲 Bike‑like
    ObjCat.BICYCLE:   (RegionCat.SIDEWALK,  RegionCat.GREEN_BELT),
    ObjCat.TRICYCLE:  (RegionCat.MOTORWAY, RegionCat.GREEN_BELT),
    ObjCat.AWNING_TRICYCLE: (RegionCat.MOTORWAY, RegionCat.GREEN_BELT),

    # 🏍️ Motor‑bike
    ObjCat.MOTOR:     (RegionCat.SIDEWALK,  RegionCat.GREEN_BELT),

    # 🚗 Motor vehicles
    ObjCat.CAR:       (RegionCat.SIDEWALK,  RegionCat.GREEN_BELT),
    ObjCat.VAN:       (RegionCat.SIDEWALK,  RegionCat.GREEN_BELT),
    ObjCat.TRUCK:     (RegionCat.SIDEWALK,  RegionCat.GREEN_BELT),
    ObjCat.BUS:       (RegionCat.SIDEWALK,  RegionCat.GREEN_BELT),

    # Everything else: handled implicitly (no entry → no restrictions)
}

# --------------------------------------------------
# Tiny helper APIs
# --------------------------------------------------
def get_forbidden_regions(obj_cat: ObjCat) -> Tuple[RegionCat, ...]:
    """Return the tuple of regions that <obj_cat> must avoid."""
    return DEFAULT_FORBIDDEN_MAP.get(obj_cat, ())

def is_violation(obj_cat: ObjCat, region_cat: RegionCat) -> bool:
    """True if <obj_cat> is forbidden to be in <region_cat>."""
    return region_cat in get_forbidden_regions(obj_cat)

__all__ = [
    "DEFAULT_FORBIDDEN_MAP",
    "get_forbidden_regions",
    "is_violation",
]
