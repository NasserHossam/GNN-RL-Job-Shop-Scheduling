"""Train the GNN behaviour-cloning baseline (non-RL) on CP-SAT expert schedules.

    python train_bc.py --n_jobs 6 --n_machines 6 --seed 0 --out runs/bc-gin_6x6_s0
"""
import argparse
from pathlib import Path

from jssp.imitation import DEFAULTS, train_bc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    for key, val in DEFAULTS.items():
        ap.add_argument(f"--{key}", type=type(val), default=val)
    args = vars(ap.parse_args())
    out = args.pop("out") or Path("runs") / (
        f"bc-{args['encoder']}_{args['n_jobs']}x{args['n_machines']}_s{args['seed']}")
    print(f"training -> {out}")
    train_bc(args, out)


if __name__ == "__main__":
    main()
