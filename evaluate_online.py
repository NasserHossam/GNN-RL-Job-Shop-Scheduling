"""Evaluate online policies on held-out disruption scenarios and instance sizes.

    python evaluate_online.py --models "runs/on-*_10x10_s*/best.pt" \
        --search "runs/on-*exit-*_10x10_s*/best.pt"

``--search`` policies are also run with policy-guided re-planning, next to an
untrained network as a control (how much is learning, how much is sampling?).

Gap = makespan / hindsight optimum - 1, where the hindsight optimum knows every
arrival and breakdown in advance (no online method can reach it in general).
References are cached in results/online/references, so re-runs are quick.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from jssp import add_disruptions, generate
from jssp.online import (ONLINE_RULES, OnlineBatchEnv, online_rule, solve_clairvoyant,
                         solve_replan, validate_online)
from jssp.online_rl import OnlinePolicy, choose, load_policy, run_online, run_search

TEST_SEED = 777_000
# name: (jobs, machines, breakdowns, late-job fraction, instances)
SCENARIOS = {
    "10x10 none": (10, 10, 0, 0.0, 100),
    "10x10 medium": (10, 10, 3, 0.3, 100),
    "10x10 heavy (unseen)": (10, 10, 10, 0.5, 100),
    "6x6 medium (unseen size)": (6, 6, 2, 0.3, 100),
    "15x15 medium (unseen size)": (15, 15, 5, 0.3, 30),
    "20x15 medium (unseen size)": (20, 15, 5, 0.3, 30),
}


def make_set(idx: int, spec: tuple) -> list:
    n, m, breakdowns, late, count = spec
    rng = np.random.default_rng(TEST_SEED + idx)
    return [add_disruptions(generate(n, m, rng), rng, breakdowns, frac_late_jobs=late)
            for _ in range(count)]


def references(name: str, insts: list, cache: Path, limit: float, workers: int) -> list[dict]:
    path = cache / (re.sub(r"\W+", "_", name).strip("_") + f"_{limit:g}s.json")
    if path.exists():
        return json.loads(path.read_text())
    rows = []
    for inst in insts:
        best = solve_clairvoyant(inst, limit, workers)
        t0 = time.perf_counter()
        re_ = solve_replan(inst, limit, workers)
        rows.append({"best": best["makespan"], "bound": best["bound"], "optimal": best["optimal"],
                     "replan": re_["makespan"], "replan_s": time.perf_counter() - t0,
                     "n_plans": len(re_["plans"])})
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def searched(model, run: str, scen: str, insts: list, k: int, cache: Path) -> np.ndarray:
    """Search results in small batches, cached because they are slow to compute."""
    path = cache / f"{run}_{re.sub(r'[^0-9a-z]+', '_', scen)}_k{k}.json"
    if path.exists():
        return np.array(json.loads(path.read_text()))
    import torch
    torch.manual_seed(0)
    out = []
    for i in range(0, len(insts), 25):
        mk, start = run_search(model, insts[i:i + 25], k)
        assert all(validate_online(a, b) == c for a, b, c in zip(insts[i:i + 25], start, mk))
        out += mk.tolist()
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return np.array(out)


def decision_ms(model, inst) -> float:
    """Mean latency of one decision for a single factory (batch size 1)."""
    env = OnlineBatchEnv([inst])
    times = []
    import torch
    with torch.no_grad():
        while not env.done:
            t0 = time.perf_counter()
            a, rec = choose(model, env)
            if rec is not None:
                times.append(time.perf_counter() - t0)
            env.step(a)
    return 1000 * float(np.mean(times))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--search", nargs="*", default=[])
    ap.add_argument("--samples", type=int, default=16, help="plans per re-planning")
    ap.add_argument("--limit", type=float, default=10.0, help="CP-SAT seconds per solve")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("results/online"))
    args = ap.parse_args()
    ckpts = [Path(p) for pat in args.models for p in sorted(glob.glob(pat))]
    import torch
    torch.manual_seed(0)
    guides = [("untrained", "untrained", OnlinePolicy().eval())] if args.search else []
    for p in sorted({p for pat in args.search for p in glob.glob(pat)}):
        run = Path(p).parent.name
        guides.append((re.sub(r"^on-|_10x10_s\d+$", "", run), run, load_policy(p)))
    rows, info = [], []
    for idx, (scen, spec) in enumerate(SCENARIOS.items()):
        insts = make_set(idx, spec)
        refs = references(scen, insts, args.out / "references", args.limit, args.workers)
        best = np.array([r["best"] for r in refs])
        info.append({"scenario": scen, "instances": len(insts),
                     "hindsight_optimal_proven": sum(r["optimal"] for r in refs),
                     "replan_s_per_solve": sum(r["replan_s"] for r in refs) /
                     sum(r["n_plans"] for r in refs)})

        def add(method, run, mk):
            for i, (v, b) in enumerate(zip(mk, best)):
                rows.append((scen, method, run, i, float(v), 100 * (v / b - 1)))

        add("CP-SAT re-planning", "-", [r["replan"] for r in refs])
        for rule in ONLINE_RULES:
            add(rule, "-", online_rule(insts, rule)[0])
        for ckpt in ckpts:
            model = load_policy(ckpt)
            mk, start = run_online(model, insts)
            for inst, s, v in zip(insts, start, mk):
                assert validate_online(inst, s) == v
            method = re.sub(r"^on-|_10x10_s\d+$", "", ckpt.parent.name)
            add(method, ckpt.parent.name, mk)
            if method == "ppo-hetero" and "policy_ms_per_decision" not in info[-1]:
                info[-1]["policy_ms_per_decision"] = decision_ms(model, insts[0])
        for method, run, model in guides:
            add(f"{method} + search", run, searched(model, run, scen, insts, args.samples,
                                                    args.out / "search_cache"))
        print("finished", scen, flush=True)

    df = pd.DataFrame(rows, columns=["scenario", "method", "run", "instance", "makespan", "gap"])
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "per_instance.csv", index=False)
    per_run = df.groupby(["scenario", "method", "run"]).gap.mean()
    table = per_run.groupby(["method", "scenario"]).mean().unstack()[list(SCENARIOS)]
    table = table.sort_values("10x10 medium")
    table.insert(0, "runs", per_run.groupby("method").apply(
        lambda g: g.index.get_level_values("run").nunique()))
    text = ("Mean gap to the hindsight optimum (%), lower is better\n\n" +
            table.to_markdown(floatfmt=".2f") + "\n\n" +
            pd.DataFrame(info).to_markdown(index=False, floatfmt=".2f") + "\n")
    (args.out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
