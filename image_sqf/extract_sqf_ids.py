"""
Extract item IDs from all .sqf files in this directory and write a combined
list to all_ids.txt in the same directory.

Scans every *.sqf file found alongside this script, streams unsquashfs output
line-by-line (no memory spike), and writes each item ID once (deduplicates
across sqf files).

Usage:
  python extract_sqf_ids.py
"""

import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
OUTPUT     = SCRIPT_DIR / "all_ids.txt"


def stream_ids_from_sqf(sqf_path: Path, seen: set[str], out_f) -> tuple[int, int]:
    """Stream item IDs from one sqf file into out_f, skipping IDs already in seen.
    Returns (new_ids_added, total_jpgs_found).
    """
    print(f"\n[{sqf_path.name}] Streaming ...")
    try:
        proc = subprocess.Popen(
            ["unsquashfs", "-l", str(sqf_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError:
        print("ERROR: 'unsquashfs' not found.")
        sys.exit(1)

    new_ids      = 0
    total_jpgs   = 0
    folder_count = 0
    current_folder      = None
    folder_image_count  = 0

    for line in proc.stdout:
        line  = line.rstrip("\n")
        parts = line.split("/")
        last  = parts[-1]

        if last.endswith(".jpg"):
            item_id = last[:-4]
            total_jpgs += 1
            folder_image_count += 1
            if item_id not in seen:
                out_f.write(item_id + "\n")
                seen.add(item_id)
                new_ids += 1
        elif last == "" or "." not in last:
            folder_path = "/".join(parts)
            if folder_path != current_folder:
                if current_folder is not None and folder_image_count > 0:
                    print(f"  folder {folder_count:>4d}: {current_folder}  ({folder_image_count:,} images)")
                    folder_image_count = 0
                current_folder = folder_path
                folder_count += 1

    if current_folder is not None and folder_image_count > 0:
        print(f"  folder {folder_count:>4d}: {current_folder}  ({folder_image_count:,} images)")

    proc.wait()
    if proc.returncode != 0:
        err = proc.stderr.read()
        print(f"ERROR: unsquashfs exited {proc.returncode}:\n{err}")
        sys.exit(1)

    print(f"  -> {folder_count} folders, {total_jpgs:,} JPEGs found, {new_ids:,} new IDs written")
    return new_ids, total_jpgs


def main():
    sqf_files = sorted(SCRIPT_DIR.glob("*.sqf"))
    if not sqf_files:
        print(f"No .sqf files found in {SCRIPT_DIR}")
        sys.exit(1)

    print(f"Found {len(sqf_files)} sqf file(s):")
    for f in sqf_files:
        print(f"  {f.name}")
    print(f"Output: {OUTPUT}\n")

    seen: set[str] = set()
    grand_total_new  = 0
    grand_total_jpgs = 0

    with open(OUTPUT, "w", encoding="utf-8") as out_f:
        for sqf_path in sqf_files:
            new_ids, total_jpgs = stream_ids_from_sqf(sqf_path, seen, out_f)
            grand_total_new  += new_ids
            grand_total_jpgs += total_jpgs

    print(f"\n{'='*60}")
    print(f"Total JPEGs across all sqf files : {grand_total_jpgs:,}")
    print(f"Unique IDs written to all_ids.txt: {grand_total_new:,}")
    if grand_total_jpgs != grand_total_new:
        print(f"  ({grand_total_jpgs - grand_total_new:,} duplicates removed)")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()