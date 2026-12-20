"""Plot validation makespan vs. environment steps, mean +- std over seeds per method.

    python scripts/plot_curves.py runs/gin_6x6_s* runs/mlp_6x6_s* --out figures/curves_6x6.png
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/curves.png"))
    args = ap.parse_args()
    groups = defaultdict(list)
    for run in args.runs:
        log = pd.read_csv(run / "log.csv").dropna(subset=["val_makespan"])
        groups[re.sub(r"_s\d+$", "", run.name)].append(
            log.set_index("env_steps").val_makespan.astype(float))
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, series in groups.items():
        df = pd.concat(series, axis=1)
        mean, std = df.mean(axis=1), df.std(axis=1).fillna(0)
        ax.plot(mean.index, mean, label=f"{name} (n={df.shape[1]})")
        ax.fill_between(mean.index, mean - std, mean + std, alpha=0.2)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("validation makespan (greedy)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
