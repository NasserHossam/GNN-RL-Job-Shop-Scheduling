"""Five-seed summary of the online results, printed as markdown.

    python scripts/summarize_seeds.py

"±" after a mean is the standard deviation across training seeds. Differences are
paired over test instances (seeds averaged first), mean ± 95 % CI.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCEN = ["10x10 none", "10x10 medium", "10x10 heavy (unseen)", "6x6 medium (unseen size)",
        "15x15 medium (unseen size)", "20x15 medium (unseen size)"]


def paired(a: pd.Series, b: pd.Series, relative: bool = False) -> str:
    d = (100 * (a / b - 1) if relative else a - b).dropna()
    return f"{d.mean():+.1f} ± {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.1f}"


def main() -> None:
    df = pd.read_csv(ROOT / "results/online/per_instance.csv")
    runs = df.groupby(["method", "scenario", "run"]).gap.mean()
    stat = runs.groupby(["method", "scenario"]).agg(["mean", "std", "count"])
    print("## Gap to hindsight optimum (%), mean ± std over seeds\n")
    for m in stat["mean"].unstack()["10x10 medium"].sort_values().index:
        cells = [f"{r['mean']:.2f}" + (f" ± {r['std']:.2f}" if r["count"] > 1 else "")
                 for r in (stat.loc[(m, s)] for s in SCEN)]
        print(f"| {m} ({int(stat.loc[(m, SCEN[0])]['count'])}) | " + " | ".join(cells) + " |")

    inst = df.groupby(["method", "scenario", "instance"]).gap.mean()
    print("\n## Paired differences (first minus second, gap points)\n")
    pairs = [("ppoexit-hetero", "bc-hetero"), ("ppoexit-hetero + search", "bcexit-hetero + search"),
             ("ppoexit-hetero + search", "ppoexit-hetero"),
             ("ppoexit-hetero + search", "ppoexit-mlp + search"), ("ppoexit-hetero", "ppoexit-mlp"),
             ("ppoexit-hetero", "ppo-hetero"), ("bcppo-hetero", "bc-hetero"),
             ("bcexit-hetero", "bc-hetero"), ("bc-nojob", "bc-hetero"), ("bc-nomach", "bc-hetero"),
             ("bc-mlp", "bc-hetero"), ("CP-SAT re-planning", "bcexit-hetero + search")]
    for a, b in pairs:
        print(f"| {a} - {b} | " + " | ".join(paired(inst[a, s], inst[b, s]) for s in SCEN) + " |")

    large = pd.read_csv(ROOT / "results/online/large.csv")
    large["method"] = large.method.str.replace(r"_s\d+", "", regex=True)
    mk = large.groupby(["method", "size", "instance"]).makespan.mean()
    print("\n## Large shops: GNN + RL (no search) vs others, % makespan (30x20 | 50x20)\n")
    for other in ["CP-SAT 1s", "CP-SAT 5s", "CP-SAT 15s", "ppo-mlp", "bc-mlp", "bc-hetero",
                  "bcexit-hetero", "ppo-hetero", "FDD/MWKR"]:
        print(f"| {other} | " + " | ".join(
            paired(mk["ppoexit-hetero", z], mk[other, z], True) for z in ("30x20", "50x20")) + " |")

    print("\n## Best validation makespan, mean ± std over seeds\n")
    best = {}
    for log in sorted((ROOT / "runs").glob("on-*_10x10_s?/log.csv")):
        col = [c for c in pd.read_csv(log, nrows=0).columns if "val" in c.lower()]
        if col:
            best.setdefault(log.parent.name[3:-8], []).append(pd.read_csv(log)[col[0]].min())
    for m, v in sorted(best.items(), key=lambda kv: np.mean(kv[1])):
        print(f"| {m} ({len(v)}) | {np.mean(v):.1f} ± {np.std(v, ddof=1):.1f} |")


if __name__ == "__main__":
    main()
