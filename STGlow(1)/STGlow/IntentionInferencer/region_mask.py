# region_masks.py
import numpy as np
from IntentionInferencer.types import RegionCat  # or utils.types if that's your path

def simple_masks(scene_id: int, H: int = 1080, W: int = 1920, *, exclusive: bool = True):
    """
    Build region masks. If `exclusive=True`, enforce disjoint masks by priority.
    """
    # Build raw (possibly overlapping) masks keyed by Enum (safer than .value)
    raw = {cat: np.zeros((H, W), dtype=bool) for cat in RegionCat}

    if scene_id == 1:
        raw[RegionCat.GREEN_BELT][0:120, :]    = True
        raw[RegionCat.SIDEWALK][:, :220]       = True
        raw[RegionCat.SIDEWALK][:, -220:]      = True
        raw[RegionCat.MOTORWAY][300:800, :]    = True
    else:  # scene 2
        raw[RegionCat.GREEN_BELT][-120:, :]    = True
        raw[RegionCat.SIDEWALK][:, 800:1120]   = True
        raw[RegionCat.MOTORWAY][:, :960]       = True

    if not exclusive:
        return [{"mask": m, "cat": cat} for cat, m in raw.items() if m.any()]

    # Priority: low → high (later overrides earlier)
    PRIORITY = [
        RegionCat.OTHERS,
        RegionCat.GREEN_BELT,
        RegionCat.SIDEWALK,
        RegionCat.ZEBRA_CROSSING,
        RegionCat.MOTORWAY,
    ]

    covered = np.zeros((H, W), dtype=bool)
    out = []
    for cat in PRIORITY:
        m = raw.get(cat)
        if m is None or not m.any():
            continue
        exclusive_m = m & ~covered
        if exclusive_m.any():
            out.append({"mask": exclusive_m, "cat": cat})
            covered |= exclusive_m

    # (Optional) if you want an explicit background:
    # bg = ~covered
    # if bg.any(): out.insert(0, {"mask": bg, "cat": RegionCat.OTHERS})

    return out
