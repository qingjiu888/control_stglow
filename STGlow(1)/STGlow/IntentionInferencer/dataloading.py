# src/dataloading.py
from pathlib import Path
import pandas as pd
from typing import Literal

COLS = ["frame","tid","x","y","w","h","score","cat","trunc","occ"]

def load_and_enrich(txt_path: Path, *, fps: int = 30,
                    coord: Literal["topleft","center"]="topleft") -> pd.DataFrame:
    """
    Read VisDrone txt ➜ DataFrame enriched with
    vx, vy, ax, ay (pixels / second, pixels / second²) and z = 0.

    Parameters
    ----------
    txt_path : Path       – VisDrone-style file
    fps      : int|float  – frames per second of the video
    coord    : {"topleft","center"}
                 • "topleft": keep original x,y (default)
                 • "center" : convert x,y to bbox centre before diff
    """
    df = pd.read_csv(txt_path, names=COLS)
    df = df.sort_values(["tid","frame"]).reset_index(drop=True)

    # optional centre coords
    if coord == "center":
        df["x"] += df["w"] / 2
        df["y"] += df["h"] / 2

    # ── velocity: Δpx / frame  → multiply by fps → px / second
    df[["vx","vy"]] = df.groupby("tid")[["x","y"]].diff().fillna(0.0) * fps

    # ── acceleration: Δv / frame  (px / frame²)
    # multiply by fps again to scale to px / second² (⚠️ fps²!)
    df[["ax","ay"]] = (
        df.groupby("tid")[["vx","vy"]].diff().fillna(0.0) * fps
    )
    

    # ── static z-axis
    df["z"] = 0.0

    return df
