"""Train a GNN + PPO dispatching policy.

    python train.py --config configs/gin_6x6.yaml --seed 0
    python train.py --config configs/gin_6x6.yaml --seed 1 --encoder mlp --out runs/mlp_6x6_s1
Any key of jssp.ppo.DEFAULTS can be overridden on the command line.
"""
import argparse
from pathlib import Path

import yaml

from jssp.ppo import DEFAULTS, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path)
    ap.add_argument("--out", type=Path)
    for key, val in DEFAULTS.items():
        ap.add_argument(f"--{key}", type=type(val), default=None)
    args = ap.parse_args()
    cfg = dict(yaml.safe_load(args.config.read_text())) if args.config else {}
    cfg.update({k: v for k, v in vars(args).items()
                if k in DEFAULTS and v is not None})
    full = {**DEFAULTS, **cfg}
    out = args.out or Path("runs") / (
        f"{full['encoder']}_{full['n_jobs']}x{full['n_machines']}_s{full['seed']}")
    print(f"training -> {out}")
    best = train(cfg, out)
    print(f"best checkpoint: {best}")


if __name__ == "__main__":
    main()
