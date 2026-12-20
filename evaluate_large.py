"""Large shops under a reaction-time limit: learned policy vs time-limited CP-SAT.

    python evaluate_large.py --models runs/on-bcexit-hetero_10x10_s0/best.pt ...

Policies were trained on 10x10 only. CP-SAT re-plans at every disruption with a
limit of 1, 5 or 15 s (4 workers); if it has no plan by then it gets more time,
so the measured time per re-plan is reported too. Optima are unknown at this
size, so gaps are relative to a simple lower bound (longest job / most loaded
machine, with hindsight) and therefore overstate the distance to the optimum.
Results are saved after every instance; re-running continues where it stopped.
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from jssp import add_disruptions, generate
from jssp.online import online_rule, solve_replan, validate_online
from jssp.online_rl import load_policy, run_online, run_search

SIZES = {"30x20": (30, 20, 6, 0.3, 15), "50x20": (50, 20, 6, 0.3, 10)}
TEST_SEED = 888_000


def lower_bound(inst) -> float:
    jobs = (inst.release + inst.proc.sum(1)).max()
    return float(max(jobs, np.bincount(inst.mach.ravel(), inst.proc.ravel()).max()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--limits", type=float, nargs="+", default=[1, 5, 15])
    ap.add_argument("--samples", type=int, default=8, help="0 = skip policy search")
    ap.add_argument("--out", type=Path, default=Path("results/online/large.csv"))
    args = ap.parse_args()
    df = pd.read_csv(args.out) if args.out.exists() else pd.DataFrame(
        columns=["size", "instance", "method", "makespan", "lower_bound", "seconds_per_schedule",
                 "seconds_per_replan"])
    have = set(zip(df["size"], df.instance, df.method))
    models = [(re.sub(r"^on-|_10x10", "", Path(p).parent.name), load_policy(p)) for p in args.models]
    rows = df.to_dict("records")

    for s, (size, (n, m, breakdowns, late, count)) in enumerate(SIZES.items()):
        rng = np.random.default_rng(TEST_SEED + s)
        insts = [add_disruptions(generate(n, m, rng), rng, breakdowns, frac_late_jobs=late)
                 for _ in range(count)]
        for i, inst in enumerate(insts):
            events = len({0} | {int(r) for r in inst.release} | {w[1] for w in inst.downtime})
            jobs = {r: (lambda r=r: online_rule([inst], r)) for r in ("FDD/MWKR", "MWKR", "FIFO")}
            for name, model in models:
                jobs[name] = lambda model=model: run_online(model, [inst])
            if args.samples:
                name, model = models[0]
                jobs[f"{name} + search"] = lambda model=model: run_search(model, [inst], args.samples)
            for lim in args.limits:
                def solve(lim=lim):
                    r = solve_replan(inst, lim)
                    return [r["makespan"]], [r["start"]]
                jobs[f"CP-SAT {lim:g}s"] = solve
            for method, run in jobs.items():
                if (size, i, method) in have:
                    continue
                t0 = time.perf_counter()
                mk, start = run()
                dt = time.perf_counter() - t0
                assert validate_online(inst, start[0]) == mk[0]
                rows.append(dict(size=size, instance=i, method=method, makespan=float(mk[0]),
                                 lower_bound=lower_bound(inst), seconds_per_schedule=dt,
                                 seconds_per_replan=dt / events))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
            print(size, i, flush=True)
    df = pd.DataFrame(rows)
    df["gap"] = 100 * (df.makespan / df.lower_bound - 1)
    print(df.groupby(["size", "method"])[["gap", "seconds_per_schedule", "seconds_per_replan"]]
          .mean().sort_values(["size", "gap"]).round(2).to_string())


if __name__ == "__main__":
    main()
