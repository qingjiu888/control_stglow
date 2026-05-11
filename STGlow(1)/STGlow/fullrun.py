#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd
import numpy as np
from colorama import Fore, Style, init as color_init

from tools.predict_traj import PredictTraj
from IntentionInferencer.IntentionInferencer import IntentionInferencer

from IntentionInferencer.dataloading     import load_and_enrich
from IntentionInferencer.region_mask    import simple_masks
from IntentionInferencer.types     import RegionCat
from IntentionInferencer.visualize import save_vis, save_paths_grid_auto

# ------------------------------------------------------------
def style_cross(c):
    return (f"{Fore.YELLOW}[cross] objs {c['id_pair']} {c['cat_pair']}{Style.RESET_ALL}")

def style_violation(v):
    return (f"{Fore.RED}[obj{v['obj_id']}] {v['obj_cat']} → {v['region_cat']}{Style.RESET_ALL}")

# ------------------------------------------------------------
def run_scene(txt_path: Path, scene_id: int,
              predictor_cfg: Path, gpu: str = "0", vis=True):
    print(f"\n{Fore.CYAN}=== Scene {scene_id}: {txt_path.name}{Style.RESET_ALL}")

    # 1. Load + enrich
    df = load_and_enrich(txt_path, fps=30)

    # 2. PredictTraj (one model reused for all tracks)
    predictor = PredictTraj(config_file=str(predictor_cfg), gpu=gpu)
    pred_store: Dict[int, pd.DataFrame] = {}  # tid ➜ Nx3 array (x,y,z)
    observed_store: Dict[int, np.ndarray] = {}

    scale = 0.1
    for tid, g in df.groupby("tid"):
        # -------------------------------------------------
        # 1️⃣  Prepare scaled input for PredictTraj
        g_scaled = g.copy()
        g_scaled[["x","y","vx","vy","ax","ay"]] *= scale
        input_arr = g_scaled[["x","y","z","vx","vy","ax","ay","cat"]].values

        # -------------------------------------------------
        # 2️⃣  Forecast
        observed_store[tid] = g[["x","y"]].values
        pred_xyz = predictor.predict(input_arr)[0]  # (pred_len, 3)

        # Scale x,y back
        pred_xyz[:, 0:2] *= 1/scale

        # -------------------------------------------------
        # 3️⃣  Build future-frame dataframe ONLY
        last_row   = g.iloc[-1]
        pred_len   = pred_xyz.shape[0]
        future_ids = range(int(last_row.frame)+1, int(last_row.frame)+1+pred_len)

        pred_df = pd.DataFrame({
            "frame" : future_ids,
            "tid"   : tid,
            "pred_x": pred_xyz[:,0],
            "pred_y": pred_xyz[:,1],
            "pred_z": pred_xyz[:,2],
            # reuse bbox size & category from last obs (adjust if you have better source)
            "w"     : last_row.w,
            "h"     : last_row.h,
            "cat": int(last_row["cat"]),
        })

        pred_store[tid] = pred_df  
    # after building pred_store for all tids
    past_tracks = {tid: arr for tid, arr in observed_store.items()}  # (N_i, 2)
    pred_tracks = {tid: df[["pred_x", "pred_y"]].to_numpy()
                for tid, df in pred_store.items()}                # (30, 2)



    # 3. Intention inference
    masks = simple_masks(scene_id, exclusive=True)
    inf   = IntentionInferencer()

    n_frames = n_cross_total = n_viols_total = 0

    # Merge all tracks back by frame for inferencer
    merged = pd.concat(pred_store.values())
    for frame_id, g in merged.groupby("frame"):
        # Build mini-dicts expected by inferencer
        detections: List[dict] = [
            {"x" : row.pred_x,
             "y" : row.pred_y,
             "w" : row.w,
             "h" : row.h,
             "cat": int(row["cat"]),
             "tid": int(row["tid"])}
            for _, row in g.iterrows()
        ]

        res   = inf.process(frame_id, detections, masks)
        cross = res["crossings"]
        viols = res["violations"]

        if frame_id % 10 == 0 and (cross or viols):
            print(
                f"Frame {frame_id:>5}:---------------\n "
                f"crossings : {', '.join(map(style_cross, cross)) or '—'}\n "
                f"violations: {', '.join(map(style_violation, viols)) or '—'}"
            )

        n_frames     += 1
        n_cross_total += len(cross)
        n_viols_total += len(viols)

    print(f"{Fore.GREEN}Summary:{Style.RESET_ALL} {n_frames} frames → "
          f"{n_cross_total} crossings, {n_viols_total} violations.")
    
    # after printing Summary:
    if vis:
        # assemble per-tid arrays
        past_tracks = {tid: arr[:90] for tid, arr in observed_store.items()}
        pred_tracks = {tid: df[["pred_x","pred_y"]].to_numpy()
                    for tid, df in pred_store.items()}

        # choose a representative frame_id for filenames (last predicted frame)
        summary_frame_id = max(int(df["frame"].max()) for df in pred_store.values())

        save_vis(summary_frame_id, masks, past_tracks, pred_tracks,
                    out_dir=Path("vis_out") / f"scene{scene_id}")

        H, W = masks[0]["mask"].shape
        save_paths_grid_auto(
            frame_id,
            past_tracks=past_tracks,
            pred_tracks=pred_tracks,
            out_dir=Path("vis_out") / f"scene{scene_id}" / "grid",
            H=H, W=W,
            margin_ratio=0.05,
            target_width_px=1600,  # try 1280/1440/1600/1920
            dpi=220,               # bump to taste
        )


        print("picture saved!!!")

    

# ------------------------------------------------------------
def main():
    color_init(autoreset=True)

    txt_files = [
        "/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/testdata/001.txt",
        # "/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/testdata/002.txt"
    ]

    cfg_path = "/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/configs/stglow_ETH.yml"
    gpu_id = "0"

    for idx, txt in enumerate(txt_files, start=1):
        run_scene(Path(txt), idx, Path(cfg_path), gpu=gpu_id, vis=True)

if __name__ == "__main__":
    main()
