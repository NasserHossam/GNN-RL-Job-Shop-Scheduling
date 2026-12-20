"""Compare dispatching rules, CP-SAT and trained policies on a test set.

    python evaluate.py --n_jobs 6 --n_machines 6 --models runs/gin_6x6_s*/best.pt
    python evaluate.py --instances data/ta01.txt data/ta02.txt --models ...
    python evaluate.py ... --breakdowns 3 --late_frac 0.3   # dynamic robustness test

Writes a per-instance CSV and a summary table (mean +- std, gap to CP-SAT,
runtime). Several checkpoints of the same method (different seeds) are
grouped: the summary reports mean +- std across seeds.
"""
from __future__ import annotations

import argparse
import glob
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from jssp import add_disruptions, generate_set, load_instance, validate_schedule
from jssp.baselines import RULES, solve_cpsat, solve_rule
from jssp.models import load_model
from jssp.ppo import run_policy

TEST_SEED = 2024  # distinct from training (seed 0..k) and validation (12345) streams


def method_name(ckpt: Path) -> str:
    """runs/gin_6x6_s3/best.pt -> gin_6x6 (seed suffix stripped for grouping)."""
    return re.sub(r"_s\d+$", "", ckpt.parent.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_jobs", type=int, default=6)
    ap.add_argument("--n_machines", type=int, default=6)
    ap.add_argument("--n_instances", type=int, default=100)
    ap.add_argument("--instances", nargs="*", help="benchmark files instead of random")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--samples", type=int, default=0, help="also run best-of-K sampling")
    ap.add_argument("--rules", nargs="*", default=RULES)
    ap.add_argument("--cpsat_time", type=float, default=10.0)
    ap.add_argument("--no_cpsat", action="store_true")
    ap.add_argument("--breakdowns", type=int, default=0)
    ap.add_argument("--late_frac", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    if args.instances:
        insts = [load_instance(p) for p in args.instances]
        tag = args.tag or "benchmark"
    else:
        insts = generate_set(args.n_instances, args.n_jobs, args.n_machines, TEST_SEED, "test")
        tag = args.tag or f"random_{args.n_jobs}x{args.n_machines}"
    if args.breakdowns or args.late_frac:
        rng = np.random.default_rng(TEST_SEED + 1)
        insts = [add_disruptions(i, rng, args.breakdowns, frac_late_jobs=args.late_frac)
                 for i in insts]
        tag += f"_dyn_b{args.breakdowns}_l{args.late_frac}"

    rows = []  # (method, seed_run, instance, makespan, time)

    def record(method, run, makespans, starts, total_time):
        for inst, mk, st in zip(insts, makespans, starts):
            assert validate_schedule(inst, st) == mk, f"{method} produced invalid schedule"
            rows.append((method, run, inst.name, float(mk), total_time / len(insts)))

    if not args.no_cpsat:
        res = [solve_cpsat(i, time_limit=args.cpsat_time) for i in insts]
        for inst, r in zip(insts, res):
            rows.append(("CP-SAT", "0", inst.name, r["makespan"], r["time"]))
        n_opt = sum(r["optimal"] for r in res)
        print(f"CP-SAT: {n_opt}/{len(res)} proven optimal ({args.cpsat_time}s limit)")

    import time
    for rule in args.rules:
        t0 = time.perf_counter()
        out = [solve_rule(i, rule) for i in insts]
        record(rule, "0", [o[0] for o in out], [o[1] for o in out], time.perf_counter() - t0)

    ckpts = [Path(p) for pat in args.models for p in sorted(glob.glob(pat))]
    for ckpt in ckpts:
        model = load_model(ckpt)
        name, run = method_name(ckpt), ckpt.parent.name
        r = run_policy(model, insts, greedy=True)
        record(f"{name} (greedy)", run, r["makespan"], r["start"], r["time"])
        if args.samples:
            r = run_policy(model, insts, greedy=False, n_samples=args.samples)
            record(f"{name} (best-of-{args.samples})", run, r["makespan"], r["start"], r["time"])

    df = pd.DataFrame(rows, columns=["method", "run", "instance", "makespan", "time_s"])
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / f"{tag}_per_instance.csv", index=False)

    ref = df[df.method == "CP-SAT"].set_index("instance").makespan if not args.no_cpsat else None
    summary = []
    for method, g in df.groupby("method", sort=False):
        per_run = defaultdict(dict)
        for run, gr in g.groupby("run"):
            mk = gr.set_index("instance").makespan
            per_run[run]["mk"] = mk.mean()
            if ref is not None:
                per_run[run]["gap"] = 100 * (mk / ref.loc[mk.index] - 1).mean()
            per_run[run]["t"] = gr.time_s.mean()
        mks = np.array([v["mk"] for v in per_run.values()])
        row = {"method": method, "runs": len(per_run),
               "makespan_mean": mks.mean(), "makespan_std_across_runs": mks.std()}
        if ref is not None:
            gaps = np.array([v["gap"] for v in per_run.values()])
            row["gap_%_mean"], row["gap_%_std_across_runs"] = gaps.mean(), gaps.std()
        row["time_per_instance_s"] = np.mean([v["t"] for v in per_run.values()])
        summary.append(row)
    sm = pd.DataFrame(summary).sort_values("makespan_mean")
    sm.to_csv(args.out / f"{tag}_summary.csv", index=False)
    with open(args.out / f"{tag}_summary.md", "w") as f:
        f.write(f"# {tag} ({len(insts)} instances)\n\n")
        f.write(sm.to_markdown(index=False, floatfmt=".2f"))
        f.write("\n")
    print(sm.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
