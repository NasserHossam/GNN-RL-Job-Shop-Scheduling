"""Gantt chart of one instance scheduled by CP-SAT, the best rule and a trained policy.

    python scripts/plot_gantt.py --model runs/gin_6x6_s0/best.pt --out figures/gantt_ft06.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jssp import FT06, load_instance  # noqa: E402
from jssp.baselines import solve_cpsat, solve_rule  # noqa: E402
from jssp.models import load_model  # noqa: E402
from jssp.ppo import run_policy  # noqa: E402


def draw(ax, inst, start, title):
    cmap = plt.get_cmap("tab20")
    for j in range(inst.n_jobs):
        for k in range(inst.n_machines):
            ax.barh(inst.mach[j, k], inst.proc[j, k], left=start[j, k],
                    color=cmap(j % 20), edgecolor="black", linewidth=0.4)
    for machine, s, e in inst.downtime:
        ax.barh(machine, e - s, left=s, color="lightgrey", hatch="///", edgecolor="grey")
    mk = (start + inst.proc).max()
    ax.axvline(mk, color="red", linestyle="--", linewidth=1)
    ax.set_title(f"{title} - makespan {mk:.0f}")
    ax.set_yticks(range(inst.n_machines), [f"M{i}" for i in range(inst.n_machines)])
    ax.invert_yaxis()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default=None, help="benchmark file (default ft06)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--rule", default="FDD/MWKR")
    ap.add_argument("--out", type=Path, default=Path("figures/gantt.png"))
    args = ap.parse_args()
    inst = load_instance(args.instance) if args.instance else FT06
    panels = [(solve_cpsat(inst, 30)["start"], "CP-SAT"),
              (solve_rule(inst, args.rule)[1], args.rule),
              (run_policy(load_model(args.model), [inst])["start"][0], "GNN + PPO (greedy)")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.2 * len(panels) + 1), sharex=True)
    for ax, (st, title) in zip(axes, panels):
        draw(ax, inst, st, title)
    axes[-1].set_xlabel("time")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
