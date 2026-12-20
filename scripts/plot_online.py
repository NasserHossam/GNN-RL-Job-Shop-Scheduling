"""Figures for the online experiments (reads results/online/per_instance.csv).

    python scripts/plot_online.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_online import SCENARIOS, make_set  # noqa: E402
from jssp.online import online_rule, realised_end, solve_replan  # noqa: E402
from jssp.online_rl import load_policy, run_online  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2 = "#191919", "#666666"
METHODS = [  # (key, label, colour); fixed order in every panel
    ("CP-SAT re-planning", "CP-SAT re-planning", AQUA),
    ("ppoexit-hetero + search", "GNN, RL + search", BLUE),
    ("bcexit-hetero + search", "GNN, imitation + search", BLUE),
    ("ppoexit-mlp + search", "MLP, RL + search", ORANGE),
    ("ppoexit-hetero", "GNN, RL", BLUE),
    ("bc-hetero", "GNN, imitation", BLUE),
    ("ppoexit-mlp", "MLP, RL", ORANGE),
    ("bc-mlp", "MLP, imitation", ORANGE),
    ("untrained + search", "Untrained + search", GREY),
    ("FDD/MWKR", "Rule: FDD/MWKR", GREY),
]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": "#d0d0d0",
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK})


def gaps() -> None:
    df = pd.read_csv(ROOT / "results/online/per_instance.csv")
    df = df.groupby(["scenario", "method", "instance"]).gap.mean().reset_index()  # over seeds
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharey=True, sharex=True)
    for ax, scen in zip(axes.flat, SCENARIOS):
        for y, (key, _, colour) in enumerate(METHODS):
            g = df[(df.scenario == scen) & (df.method == key)].gap
            ci = 1.96 * g.std(ddof=1) / np.sqrt(len(g))
            ax.plot([g.mean() - ci, g.mean() + ci], [y, y], color=colour, lw=2, zorder=2)
            ax.plot(g.mean(), y, "o", color=colour, ms=8, mec="white", mew=1.5, zorder=3)
            ax.annotate(f"{g.mean():.1f}", (g.mean() + ci, y), xytext=(5, 0), color=INK2,
                        textcoords="offset points", va="center", fontsize=8)
        ax.set_title(scen, fontsize=10, loc="left")
        ax.grid(axis="x", color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
        ax.margins(x=0.12)
    axes[0, 0].set_yticks(range(len(METHODS)), [m[1] for m in METHODS])
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlim(left=0)
    for ax in axes[1]:
        ax.set_xlabel("gap to hindsight optimum (%)")
    fig.suptitle("Online scheduling: mean over 5 training seeds, 95 % CI over test instances (lower is better)",
                 x=0.01, ha="left", fontsize=11)
    handles = [Line2D([], [], marker="o", ls="", ms=7, color=c, label=t) for c, t in
               ((AQUA, "Solver"), (BLUE, "Learned, GNN"), (ORANGE, "Learned, no GNN"),
                (GREY, "Rule / untrained control"))]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    save(fig, "online_gaps.png")


def reaction_time() -> None:
    df = pd.read_csv(ROOT / "results/online/large.csv")
    df["gap"] = 100 * (df.makespan / df.lower_bound - 1)
    # quality: per instance, mean over training seeds. Time: seed 0 and the solvers only,
    # which were all timed on the same laptop (other seeds were evaluated on Kaggle).
    seed = df.method.str.extract(r"_s(\d+)", expand=False)
    df.loc[seed.notna() & (seed != "0"), "seconds_per_replan"] = np.nan
    df["method"] = df.method.str.replace(r"_s\d+", "", regex=True)
    df = df.groupby(["size", "instance", "method"])[["gap", "seconds_per_replan"]].mean().reset_index()
    points = [("ppoexit-hetero", "GNN, RL", BLUE, (8, -3)),
              ("ppoexit-hetero + search", "GNN, RL + search (1 seed)", BLUE, None),
              ("ppo-mlp", "MLP, RL", ORANGE, (-50, -3)),
              ("FDD/MWKR", "FDD/MWKR", GREY, (8, -3))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, size in zip(axes, ("30x20", "50x20")):
        d = df[df["size"] == size]
        stat = d.groupby("method").agg(gap=("gap", "mean"), sd=("gap", "std"), n=("gap", "size"),
                                       t=("seconds_per_replan", "mean"))
        stat["ci"] = 1.96 * stat.sd / np.sqrt(stat.n)
        sat = stat.loc[["CP-SAT 1s", "CP-SAT 5s", "CP-SAT 15s"]]
        ax.plot(sat.t, sat.gap, color=AQUA, lw=2, zorder=1)
        for key, row in sat.iterrows():
            mark(ax, row, AQUA, key, (9, -3) if key == "CP-SAT 15s" else (-60, -12))
        for key, label, colour, offset in points:
            mark(ax, stat.loc[key], colour, label,
                 offset or ((8, 4) if size == "30x20" else (6, 20)))
        ax.set_xscale("log")
        ax.set_xlim(0.012, 60)
        ax.set_xticks([0.1, 1, 10], ["0.1 s", "1 s", "10 s"])
        ax.set_title(f"{size} ({int(stat.n.max())} instances)", loc="left", fontsize=10)
        ax.set_xlabel("computing time per re-plan (log scale)")
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, which="both")
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("gap to lower bound (%)")
    fig.suptitle("Large shops: schedule quality vs computing time (lower left is better; learned: mean of 5 seeds; bars: 95 % CI over instances)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "online_reaction_time.png")


def mark(ax, row, colour, label, offset) -> None:
    ax.errorbar(row.t, row.gap, yerr=row.ci, fmt="o", color=colour, ms=8, mec="white", mew=1.5,
                elinewidth=1.5, zorder=3)
    ax.annotate(label, (row.t, row.gap), xytext=offset, textcoords="offset points", fontsize=8.5,
                color=INK)


def gantt(policy: str, label: str) -> None:
    idx = list(SCENARIOS).index("6x6 medium (unseen size)")
    inst = make_set(idx, SCENARIOS["6x6 medium (unseen size)"])[0]
    panels = [("CP-SAT re-planning", solve_replan(inst)["start"]),
              (label, run_online(load_policy(ROOT / policy), [inst])[1][0]),
              ("Rule: FDD/MWKR", online_rule([inst], "FDD/MWKR")[1][0])]
    colours = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    for ax, (title, start) in zip(axes, panels):
        cmax = 0
        for j in range(inst.n_jobs):
            for k in range(inst.n_machines):
                s, i = start[j, k], int(inst.mach[j, k])
                e = realised_end(inst, j, k, s)
                cmax = max(cmax, e)
                ax.barh(i, e - s, left=s, height=0.72, color=colours[j], edgecolor="white", lw=1.5)
                ax.text((s + e) / 2, i, str(j + 1), ha="center", va="center", fontsize=8,
                        color=INK)
        for i, s, e in inst.downtime:
            ax.barh(i, e - s, left=s, height=0.9, color="#ffffff", edgecolor=INK, hatch="////",
                    lw=0.8, zorder=3)
        ax.axvline(cmax, color=INK, lw=1, ls="--")
        ax.set_title(f"{title}: makespan {cmax:.0f}", loc="left", fontsize=10)
        ax.set_yticks(range(inst.n_machines), [f"M{i + 1}" for i in range(inst.n_machines)])
        ax.invert_yaxis()
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    late = ", ".join(f"job {j + 1} at {r}" for j, r in enumerate(inst.release) if r)
    axes[-1].set_xlabel(f"time   (numbers = jobs, hatched = breakdown, late arrivals: {late})")
    fig.tight_layout()
    save(fig, "online_gantt.png")


def save(fig, name: str) -> None:
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / name, dpi=160, facecolor="white")
    print("saved", name)


if __name__ == "__main__":
    gaps()
    reaction_time()
    gantt("runs/on-ppoexit-hetero_10x10_s0/best.pt", "GNN, RL (trained on 10×10)")
