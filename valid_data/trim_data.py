"""
Filter product, log, and review files to keep only rows whose item_id
appears in all_ids.txt (images with confirmed downloads).

Input files  (field 0 = item_id, separator = \x01):
  tianchi_2014001_rec_tmall_product.txt
  tianchi_2014002_rec_tmall_log_parta.txt
  tianchi_2014002_rec_tmall_log_partb.txt
  tianchi_2014002_rec_tmall_log_partc.txt
  tianchi_2014003_rec_tmall_review.txt

Output files written to the same directory as this script (valid_data/).

Usage:
  python trim_data.py
"""

from pathlib import Path

BASE      = Path("/scratch/yw8866/rec-tmall")
OUT_DIR   = Path(__file__).parent          # valid_data/
VALID_IDS = BASE / "image_sqf" / "all_ids.txt"
SEP       = "\x01"

FILES = [
    BASE / "tianchi_2014001_rec_tmall_product.txt",
    BASE / "tianchi_2014002_rec_tmall_log_parta.txt",
    BASE / "tianchi_2014002_rec_tmall_log_partb.txt",
    BASE / "tianchi_2014002_rec_tmall_log_partc.txt",
    BASE / "tianchi_2014003_rec_tmall_review.txt",
]


def load_valid_ids(path: Path) -> set[str]:
    print(f"Loading valid IDs from {path} ...")
    ids: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            iid = line.strip()
            if iid:
                ids.add(iid)
    print(f"  {len(ids):,} valid IDs loaded.\n")
    return ids


def filter_file(src: Path, valid_ids: set[str], out_dir: Path) -> None:
    dst = out_dir / src.name
    kept = skipped = 0
    with (
        open(src, "r", encoding="utf-8", errors="replace") as fin,
        open(dst, "w", encoding="utf-8") as fout,
    ):
        for line in fin:
            item_id = line.split(SEP, 1)[0].strip()
            if item_id in valid_ids:
                fout.write(line)
                kept += 1
            else:
                skipped += 1
    total = kept + skipped
    pct   = kept / total * 100 if total else 0
    print(f"  {src.name}")
    print(f"    kept={kept:,}  skipped={skipped:,}  total={total:,}  ({pct:.1f}% retained)")
    print(f"    -> {dst}")


def main():
    valid_ids = load_valid_ids(VALID_IDS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for src in FILES:
        if not src.exists():
            print(f"  [SKIP] not found: {src}")
            continue
        filter_file(src, valid_ids, OUT_DIR)

    print("\nDone.")


if __name__ == "__main__":
    main()