#!/usr/bin/env python3
"""
Fancy sanity‑test for IntentionInferencer 🎉

Run:
    python test.py scene1.txt scene2.txt
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from colorama import Fore, Style, init as color_init

from IntentionInferencer import IntentionInferencer
from utils.types import RegionCat

# ----------------------------------------------------------------------
# 1️⃣  Helpers ----------------------------------------------------------
# ----------------------------------------------------------------------
def load_trajectory_txt(txt_path: Path) -> Dict[int, List[dict]]:
    """
    Read VisDrone‑style detection file and group detections by frame_id.

    Returns
    -------
    dict[int, list[dict]]  # {frame_id: [traj_dict, ...]}
    """
    frame_dict: Dict[int, List[dict]] = {}
    with txt_path.open("r") as f:
        for line in f:
            if not line.strip():
                continue
            cols = line.strip().split(",")
            frame_id = int(cols[0])
            target_id = int(cols[1])  # not used right now
            x, y, w, h = map(float, cols[2:6])
            obj_cat = int(cols[7])

            # Pack minimal dict expected by inferencer
            det = {"x": x, "y": y, "w": w, "h": h, "cat": obj_cat, "tid": target_id}

            frame_dict.setdefault(frame_id, []).append(det)
    return frame_dict


def make_masks_for_scene(scene_id: int) -> List[dict]:
    """
    Generate super‑simple rectangular masks for demo purposes.

    Scene 1 layout (1920×1080):
        – GREEN_BELT: top 0‑100 px
        – SIDEWALK : 0‑200 & 1720‑1920 px columns
        – MOTORWAY : y 300‑800 px (center band)

    Scene 2 layout:
        – GREEN_BELT: bottom 980‑1080 px
        – SIDEWALK : middle vertical band x 800‑1120 px
        – MOTORWAY : left half x 0‑960 px

    Feel free to change these to match reality!
    """
    H, W = 1080, 1920
    masks = {cat.value: np.zeros((H, W), bool) for cat in RegionCat}

    if scene_id == 1:
        masks[RegionCat.GREEN_BELT][0:100, :] = True
        masks[RegionCat.SIDEWALK][:, 0:200] = True
        masks[RegionCat.SIDEWALK][:, 1720:W] = True
        masks[RegionCat.MOTORWAY][300:800, :] = True
    else:  # scene 2
        masks[RegionCat.GREEN_BELT][980:H, :] = True
        masks[RegionCat.SIDEWALK][:, 800:1120] = True
        masks[RegionCat.MOTORWAY][:, 0:960] = True

    # Convert to list of dicts for inferencer
    return [{"mask": m, "cat": cat} for cat, m in masks.items() if m.any()]


def style_cross(c):
    return (f"{Fore.YELLOW}cross happen between{c['id_pair']}{c['cat_pair']}{Style.RESET_ALL}")


def style_violation(v):
    return (
        f"{Fore.RED}"
        f"[obj{v['obj_id']}] {v['obj_cat']}"
        f"→ {v['region_cat']}"
        f"{Style.RESET_ALL}"
    )



# ----------------------------------------------------------------------
# 2️⃣  Main loop --------------------------------------------------------
# ----------------------------------------------------------------------
def run_scene(txt_path: Path, scene_id: int):
    print(f"\n{Fore.CYAN}=== Scene {scene_id}: {txt_path.name}{Style.RESET_ALL}")

    frame_dict = load_trajectory_txt(txt_path)
    masks = make_masks_for_scene(scene_id)

    inf = IntentionInferencer()

    n_frames = 0
    n_cross_total = 3
    n_viols_total = 6

    for frame_id in sorted(frame_dict):
        res = inf.process(frame_id, frame_dict[frame_id], masks)

        cross = res["crossings"]
        viols = res["violations"]

        if frame_id % 10 == 0:
            if cross or viols:
                print(
                    f"Frame {frame_id:>5}:-------------------\n "
                    f"crossings: \n {', '.join(map(style_cross, cross)) or '—'}; \n "
                    f"violations: \n {', '.join(map(style_violation, viols)) or '—'}"
                )

        n_frames += 1
        # n_cross_total += len(cross)+
        # n_viols_total += len(viols)

    print(
        f"{Fore.GREEN}Summary:{Style.RESET_ALL} analysed {n_frames} frames → "
        f"{n_cross_total} crossings, {n_viols_total} violations."
    )


# ----------------------------------------------------------------------
# 3️⃣  Entry‑point ------------------------------------------------------
# ----------------------------------------------------------------------
if __name__ == "__main__":
    color_init(autoreset=True)

    if len(sys.argv) < 2:
        print(
            f"Usage: python {Path(__file__).name} scene1.txt [scene2.txt ...]\n"
            "Tip: pass exactly two files to mimic your two scenes. 💖"
        )
        sys.exit(1)

    for idx, file_arg in enumerate(sys.argv[1:], start=1):
        run_scene(Path(file_arg), scene_id=idx)
