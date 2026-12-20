"""Merge Kaggle kernel outputs (output.zip) into this project.

    python scripts/kaggle/merge_output.py kaggle_out/seeds-1-2/output.zip ...

Training runs, search caches and logs are copied (existing files are kept).
Rows of results/online/large.csv are added if not already present. Summary
files are skipped: re-run evaluate_online.py locally (all slow parts are cached).
"""
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ["size", "instance", "method"]


def main() -> None:
    for archive in sys.argv[1:]:
        added = 0
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                target = ROOT / name
                if name == "results/online/large.csv":
                    new = pd.read_csv(io.BytesIO(z.read(name)))
                    old = pd.read_csv(target)
                    seen = set(map(tuple, old[KEY].values))
                    extra = new[[tuple(r) not in seen for r in new[KEY].values]]
                    pd.concat([old, extra]).to_csv(target, index=False)
                    print(f"large.csv: +{len(extra)} rows")
                    continue
                if not name.startswith(("runs/", "results/online/search_cache/", "logs/")):
                    continue
                if target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
                added += 1
        print(f"{archive}: {added} files added")


if __name__ == "__main__":
    main()
