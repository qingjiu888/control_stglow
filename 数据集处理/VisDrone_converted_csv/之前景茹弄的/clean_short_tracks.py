from pathlib import Path
import re

# ---------------- CONFIG ----------------
ROOT     = Path(__file__).resolve().parent
CLEAN_DIR = ROOT / "test_converted_filtered_withz_12030_0.1"
MIN_LEN  = 120
# ----------------------------------------

# Pattern: ..._len123.csv
pattern = re.compile(r"_len(\d+)\.csv$")

deleted = 0

for file in CLEAN_DIR.glob("*.csv"):
    match = pattern.search(file.name)
    if not match:
        print(f"❗️Skipped: {file.name} (no length found)")
        continue

    length = int(match.group(1))
    if length < MIN_LEN:
        file.unlink()
        print(f"🗑️ Deleted: {file.name} (len={length})")
        deleted += 1

print(f"\n✨ All done, babe! {deleted} short files tossed out! 💖")
