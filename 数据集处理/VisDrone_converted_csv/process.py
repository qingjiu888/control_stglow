#!/usr/bin/env python3
"""
VisDrone TXT ➜ per-track CSV converter ✨
"""

from pathlib import Path
import pandas as pd
import numpy as np

# ---------------- CONFIG ----------------
ROOT       = Path(__file__).resolve().parent
SRC_DIR    = ROOT / "test_renamed"              # where 001.txt lives
OUT_DIR    = ROOT / "test_converted_filtered_withz_12030_0.1"  # new folder for per-track CSVs
FPS        = 30                            # VisDrone default; used only if you want px/sec
USE_CENTER = False                          # False → top-left corner
MIN_LEN    = 3                             # min frames to keep a track
SCALE      = 10
# ----------------------------------------

OUT_DIR.mkdir(exist_ok=True)

cols = ["frame","tid","x","y","w","h","score","cat","trunc","occ"]

def enrich_track(df: pd.DataFrame) -> pd.DataFrame:
    """Add velocity & acceleration columns."""
    if USE_CENTER:
        df["x"] = df["x"] + df["w"] / 2.0
        df["y"] = df["y"] + df["h"] / 2.0

    df = df.sort_values("frame").reset_index(drop=True)
    df[["v_x","v_y"]] = df[["x","y"]].diff().fillna(0)
    df[["a_x","a_y"]] = df[["v_x","v_y"]].diff().fillna(0)

    df["x"] /= SCALE
    df["y"] /= SCALE
    df["v_x"] /= SCALE
    df["v_y"] /= SCALE
    df["a_x"] /= SCALE
    df["a_y"] /= SCALE

    #  If you want pixels/second (optional):
    df[["v_x","v_y"]] *= FPS
    df[["a_x","a_y"]] *= FPS

    df["z"] = 0
    return df[["x", "y", "z", "v_x", "v_y", "a_x", "a_y", "cat"]]


def process_file(path: Path):
    df = pd.read_csv(path, header=None, names=cols)
    df = df.query("trunc == 0 and occ == 0")

    for tid, g in df.groupby("tid"):
        g = g.copy()
        g = g.sort_values("frame").reset_index(drop=True)

        if len(g) < 100:
            continue

        cat = g["cat"].mode()[0]
        if cat == 0:
            continue

        # Break into chunks of max 240 frames
        chunk_size = 239
        num_chunks = (len(g) + chunk_size - 1) // chunk_size

        for i in range(num_chunks):
            chunk = g.iloc[i * chunk_size: (i + 1) * chunk_size].copy()
            if len(chunk) < 3:
                continue

            traj_len = len(chunk)  # 💡 count before enriching
            track_df = enrich_track(chunk)
            
            out_name = f"{path.stem}_obj{tid}_cat{cat}_traj{i}_len{traj_len}.csv"
            track_df.to_csv(OUT_DIR / out_name, index=False, header=False)
            print(f"  saved {out_name:>40}  ({traj_len} frames)")


def main():
    txts = sorted(SRC_DIR.glob("*.txt"))
    print(f"Found {len(txts)} txt files. Converting…\n")
    for p in txts:
        print(f"➡️  {p.name}")
        process_file(p)
    print("\n✨ All done! CSV tracks live in", OUT_DIR)

if __name__ == "__main__":
    main()
