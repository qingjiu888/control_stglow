"""
Main orchestrator for intention-inference checks 🦄

Usage
-----
from IntentionInferencer import IntentionInferencer
inf = IntentionInferencer()                    # or pass custom cfg / rule map
results = inf.process(
    frame_idx,
    trajs,          # list[dict] see docstring
    region_masks,   # list[dict] see docstring
)
print(results)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from shapely.geometry import Polygon

from IntentionInferencer.geometry import (
    bbox_to_poly,
    polys_from_bboxes,
    crossing_pairs,
    mask_violations,
)
from IntentionInferencer.rules import DEFAULT_FORBIDDEN_MAP
from IntentionInferencer.types import (
    BBox,
    ObjCat,
    RegionCat,
    RegionMask,
    TrajectoryPoint,
)

# ------------------------------------------------------------------
# Config dataclass (tweak thresholds etc. here)
# ------------------------------------------------------------------
@dataclass
class InferencerConfig:
    collision_margin: float = 0.0      # px to inflate bboxes before collision test
    any_pixel_overlap: bool = True     # True ➜ loose, False ➜ strict containment


# ------------------------------------------------------------------
class IntentionInferencer:
    """
    Inferencer that detects:

    1. Object-to-object collisions within a frame.
    2. Object-to-region-mask violations according to a rule table.

    Parameters
    ----------
    cfg : InferencerConfig
        Tunable thresholds & flags.
    rule_map : dict[ObjCat, tuple[RegionCat, ...]]
        Override of DEFAULT_FORBIDDEN_MAP if needed.
    """

    def __init__(
        self,
        cfg: InferencerConfig | None = None,
        rule_map: Dict[ObjCat, Tuple[RegionCat, ...]] | None = None,
    ):
        self.cfg = cfg or InferencerConfig()
        self.rule_map = rule_map or DEFAULT_FORBIDDEN_MAP

    # --------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------
    def process(
        self,
        frame_id: int,
        trajs: List[Dict],
        region_masks: List[Dict],
    ) -> Dict:
        """
        Parameters
        ----------
        frame_id : int
            Index of current frame (for logging only).
        trajs : list of dict
            Each dict: {"x":..,"y":..,"w":..,"h":..,"cat":..}
        region_masks : list of dict
            Each dict: {"mask": np.ndarray(H,W,bool), "cat": ..}

        Returns
        -------
        dict with keys:
            "frame_id", "crossings", "violations"
        """
        # 1️⃣ Convert data to internal structures
        bboxes, obj_cats, obj_ids = self._parse_trajs(trajs)
        polys = polys_from_bboxes(bboxes)

        masks_by_cat = {
            int(r["cat"]): r["mask"].astype(bool) for r in region_masks
        }

        # 2️⃣ Check collisions
        cross_idx = crossing_pairs(bboxes, margin=self.cfg.collision_margin)
        cross = [{
            "idx_pair":  (i, j),
            "id_pair":   (obj_ids[i], obj_ids[j]),
            "cat_pair":  (obj_cats[i].name, obj_cats[j].name),
                }
                for i, j in cross_idx]
        

        # 3️⃣ Check region violations
        poly_cat_pairs = list(zip(polys, obj_cats))
        viol_idx = mask_violations(
            polys=poly_cat_pairs,
            masks_by_cat=masks_by_cat,
            forbidden_map=self.rule_map,
            any_pixel=self.cfg.any_pixel_overlap,
        )

        # Re‑format with rich info
        viols = [
            {
                "obj_idx":        idx,
                "obj_id":         obj_ids[idx],
                "obj_cat":        obj_cats[idx].name,
                "obj_cat_val":    int(obj_cats[idx]),
                "region_cat":     RegionCat(reg).name,
                "region_cat_val": reg,
            }
            for idx, reg in viol_idx
        ]

        # 4️⃣ Bundle result
        return {
            "frame_id": frame_id,
            "crossings": cross,          # list[(idx_a, idx_b)]
            "violations": viols,         # list[(obj_idx, region_cat)]
        }

    # --------------------------------------------------------------
    # Internal helpers
    # --------------------------------------------------------------
    @staticmethod
    def _parse_trajs(trajs: List[Dict]) -> Tuple[List[BBox], List[ObjCat], List[int]]:
        """Validate & convert raw-dict trajectory list ➜ strongly-typed."""
        bboxes: List[BBox] = []
        cats: List[ObjCat] = []
        tids: List[int]    = []
        for t in trajs:
            bb = BBox(t["x"], t["y"], t["w"], t["h"])
            bboxes.append(bb)
            cats.append(ObjCat(int(t["cat"])))
            tids.append(int(t["tid"]))
        return bboxes, cats, tids


# ------------------------------------------------------------------
# Convenience re‑export so `from IntentionInferencer import ...` works.
# ------------------------------------------------------------------
__all__ = ["IntentionInferencer", "InferencerConfig"]


# ------------------------------------------------------------------
# A quick check
# ------------------------------------------------------------------
if __name__ == "__main__":
    # minimal fake example
    fake_trajs = [
        {"x": 100, "y": 100, "w": 50, "h": 80, "cat": 1},   # pedestrian
        {"x": 120, "y": 120, "w": 60, "h": 100, "cat": 4},  # car (collides)
    ]

    # A small motorway mask covering (0:200, 0:200)
    motorway_mask = np.zeros((1080, 1920), bool)
    motorway_mask[0:200, 0:200] = True
    fake_masks = [{"mask": motorway_mask, "cat": 3}]        # RegionCat.MOTORWAY

    inf = IntentionInferencer()
    res = inf.process(frame_id=0, trajs=fake_trajs, region_masks=fake_masks)
    print(res)

