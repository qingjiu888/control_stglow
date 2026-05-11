# visualize.py
from pathlib import Path
from typing import List
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from IntentionInferencer.types import RegionCat

PALETTE = {
    RegionCat.GREEN_BELT     : "#6abd45",
    RegionCat.SIDEWALK       : "#e6b422",
    RegionCat.MOTORWAY       : "#E16C90",
    RegionCat.ZEBRA_CROSSING : "#d81b60",
    RegionCat.OTHERS         : "#FFFFFF",  
}

# Draw order: low → high (later painted last = on top)
DRAW_ORDER = [
    RegionCat.OTHERS,    
    RegionCat.GREEN_BELT,
    RegionCat.SIDEWALK,
    RegionCat.ZEBRA_CROSSING,
    RegionCat.MOTORWAY,
]

def paint_masks(masks: List[dict]) -> np.ndarray:
    """Render disjoint masks into an RGB image without blending."""
    H, W = masks[0]["mask"].shape
    rgb  = np.zeros((H, W, 3), dtype=np.float32)

    by_cat = {m["cat"]: m["mask"] for m in masks}

    for cat in DRAW_ORDER:
        m = by_cat.get(cat)
        if m is None:
            continue
        c = np.array(mcolors.to_rgb(PALETTE.get(cat, "#ffffff")), dtype=np.float32)
        rgb[m] = c  # hard overwrite, no alpha mixing

    return rgb

import itertools
from matplotlib.ticker import AutoLocator, AutoMinorLocator

def _color_cycle():
    # Nice default cycle; distinct per tid
    return itertools.cycle(plt.rcParams['axes.prop_cycle'].by_key().get('color',
                      ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd',
                       '#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf']))

def save_vis(frame_id: int,
                   masks: List[dict],
                   past_tracks,
                   pred_tracks,
                   out_dir: Path):
    out_dir = Path(out_dir); out_dir.mkdir(exist_ok=True, parents=True)
    H, W = masks[0]["mask"].shape

    bg = paint_masks(masks)

    fig, ax = plt.subplots(figsize=(W/240, H/240), dpi=120)
    ax.imshow(bg, origin="upper")

    colors = _color_cycle()
    handles = []

    # one color per tid; solid for observed, dashed for predicted
    for tid in sorted(set(past_tracks.keys()) | set(pred_tracks.keys())):
        c = next(colors)
        past = past_tracks.get(tid)
        pred = pred_tracks.get(tid)

        if past is not None and len(past):
            h1, = ax.plot(past[:,0], past[:,1],
                          lw=0.8, marker="o", ms=1, mew=0.2, mfc="none",
                          linestyle="-", color=c, alpha=0.95,
                          label=f"obs tid={tid}", zorder=3)
            handles.append(h1)
        if pred is not None and len(pred):
            h2, = ax.plot(pred[:,0], pred[:,1],
                          lw=0.8, marker="o", ms=1, mew=0.2, mfc="none",
                          linestyle="--", color=c, alpha=0.95,
                          label=f"pred tid={tid}", zorder=4)
            handles.append(h2)

    ax.set_axis_off()
    if handles:
        ax.legend(handles=handles, loc="lower left", fontsize=6, frameon=False, ncol=2)

    out_path = out_dir / f"frame{frame_id:05d}.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


from matplotlib.ticker import AutoLocator, AutoMinorLocator

def save_paths_grid_auto(
    frame_id: int,
    past_tracks,
    pred_tracks,
    out_dir: Path,
    H: int,
    W: int,
    margin_ratio: float = 0.05,
    target_width_px: int = 1280,
    dpi: int = 200,
):
    """
    Multi-track version: takes dicts of tid→(N,2) arrays.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    # ---- gather all points ----
    pts = []
    for arr in past_tracks.values():
        if arr is not None and len(arr):
            pts.append(arr)
    for arr in pred_tracks.values():
        if arr is not None and len(arr):
            pts.append(arr)

    if pts:
        all_pts = np.vstack(pts)
        xmin, xmax = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
        ymin, ymax = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
        xr = max(1.0, xmax - xmin)
        yr = max(1.0, ymax - ymin)
        xmin -= xr * margin_ratio
        xmax += xr * margin_ratio
        ymin -= yr * margin_ratio
        ymax += yr * margin_ratio
        xmin, xmax = max(0.0, xmin), min(float(W), xmax)
        ymin, ymax = max(0.0, ymin), min(float(H), ymax)
    else:
        xmin, xmax, ymin, ymax = 0.0, float(W), 0.0, float(H)

    # ---- figure size from desired pixel width & aspect ----
    data_aspect = (ymax - ymin) / max(1e-6, (xmax - xmin))
    fig_w_in = target_width_px / dpi
    fig_h_in = max(3.0, fig_w_in * data_aspect)

    fig, ax = plt.subplots(figsize=(fig_w_in, fig_h_in), dpi=dpi)

    # limits & aspect
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)  # invert y
    ax.set_aspect("equal", adjustable="box")

    # grid
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(AutoLocator())
    ax.yaxis.set_major_locator(AutoLocator())
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(True, which="major", linewidth=0.6, alpha=0.6)
    ax.grid(True, which="minor", linewidth=0.3, alpha=0.3)

    # plot all tids with distinct colors
    import itertools
    colors = itertools.cycle(plt.rcParams['axes.prop_cycle'].by_key()['color'])
    for tid in sorted(set(past_tracks) | set(pred_tracks)):
        c = next(colors)
        past = past_tracks.get(tid)
        pred = pred_tracks.get(tid)
        if past is not None and len(past):
            ax.plot(past[:, 0], past[:, 1], lw=0.8,
                    linestyle="-", color=c, alpha=0.9, label=f"obs {tid}")
        if pred is not None and len(pred):
            ax.plot(pred[:, 0], pred[:, 1], lw=0.8, 
                    linestyle="--", color=c, alpha=0.95, label=f"pred {tid}")

    ax.legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")

    out_path = out_dir / f"frame{frame_id:05d}_grid.png"
    fig.savefig(out_path, bbox_inches=None)
    plt.close(fig)
