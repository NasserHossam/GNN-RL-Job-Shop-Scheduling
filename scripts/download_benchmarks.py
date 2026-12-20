"""Download classic JSSP benchmark instances (Taillard ta01-ta80, DMU, FT, LA)
from the JSPLIB collection (https://github.com/tamy0612/JSPLIB) into data/raw/.

    python scripts/download_benchmarks.py ta01 ta02 ... | --all-taillard
Instances are in the standard "machine time" format read by jssp.load_instance.
"""
import argparse
import json
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/tamy0612/JSPLIB/master"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--all-taillard", action="store_true")
    args = ap.parse_args()
    names = list(args.names)
    if args.all_taillard:
        names += [f"ta{i:02d}" for i in range(1, 81)]
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads(urllib.request.urlopen(f"{BASE}/instances.json").read())
    (OUT / "instances.json").write_text(json.dumps(meta, indent=1))
    for name in names:
        urllib.request.urlretrieve(f"{BASE}/instances/{name}", OUT / f"{name}.txt")
        print("downloaded", name)


if __name__ == "__main__":
    main()
