#!/usr/bin/env python3
"""
Quick-n-cute VisDrone renamer 💅
"""

from pathlib import Path
import csv
import shutil   # safer than os.rename for cross-disk moves

ROOT = Path(__file__).resolve().parent
SRC  = ROOT / "test_original"
DST  = ROOT / "test_renamed"   # or SRC if you want in-place

DST.mkdir(exist_ok=True)

# Alphabetical (already matches numeric order inside names)
txt_files = sorted(SRC.glob("*.txt"))

mapping_path = ROOT / "test_rename_map.csv"
with mapping_path.open("w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["old_name", "new_name"])

    for idx, file in enumerate(txt_files, start=1):
        new_name = f"{idx:03}.txt"
        target   = DST / new_name

        shutil.copy2(file, target)     # keep metadata; swap to .move() if you prefer
        writer.writerow([file.name, new_name])

        print(f"✔️  {file.name} → {new_name}")

print(f"\nAll done, darling! 💖 Mapping saved to {mapping_path}")
