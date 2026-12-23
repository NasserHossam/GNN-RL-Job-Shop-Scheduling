"""Public benchmark test: the 80 Taillard instances (static, no disruptions).

    python scripts/download_benchmarks.py --all-taillard
    python evaluate_taillard.py               # everything
    python evaluate_taillard.py --greedy-only # rules and single-pass policies (fast)

The online policies (trained on random 10x10 shops) run zero-shot. Gap is relative
to the best known makespan in JSPLIB (optimum, else upper bound). JSPLIB lists none
for ta71-ta80; there the trivial lower bound is used, which can only overstate gaps.
Results are cached in results/taillard/per_instance.csv; re-running continues.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jssp import load_instance
from jssp.baselines import solve_cpsat
from jssp.online import online_rule, validate_online
from jssp.online_rl import load_policy, run_online, run_search

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "taillard" / "per_instance.csv"
GREEDY = ["ppoexit-hetero", "bc-hetero", "ppo-hetero", "ppoexit-mlp", "bc-mlp"]
SEARCH = ["ppoexit-hetero", "bcexit-hetero"]
SEARCH_SAMPLES = 8
COLUMNS = ["instance", "size", "method", "run", "makespan", "reference", "reference_kind"]


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(0)
    meta = {x["name"]: x for x in json.loads((ROOT / "data/raw/instances.json").read_text())}
    insts, ref = {}, {}
    for i in range(1, 81):
        name = f"ta{i:02d}"
        inst = load_instance(ROOT / f"data/raw/{name}.txt", name=name)
        insts[name] = inst
        m = meta[name]
        if m["optimum"] is not None:
            ref[name] = (m["optimum"], "optimum")
        elif m.get("bounds"):
            ref[name] = (m["bounds"]["upper"], "upper bound")
        else:
            load = np.bincount(inst.mach.ravel(), inst.proc.ravel()).max()
            ref[name] = (float(max(load, inst.proc.sum(1).max())), "lower bound")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
    done = {(r["instance"], r["method"], r["run"]) for r in rows}

    def add(names, method, run, makespans):
        for n, mk in zip(names, makespans):
            rows.append(dict(zip(COLUMNS, (n, f"{insts[n].n_jobs}x{insts[n].n_machines}", method,
                                           run, float(mk), *ref[n]))))
        pd.DataFrame(rows, columns=COLUMNS).to_csv(OUT, index=False)

    sizes: dict = {}
    for name, inst in insts.items():
        sizes.setdefault(inst.proc.shape, []).append(name)

    def todo(names, method, run):
        return [n for n in names if (n, method, run) not in done]

    def check(names, starts, makespans):
        for n, s, mk in zip(names, starts, makespans):
            assert validate_online(insts[n], s) == mk, f"invalid schedule on {n}"

    for names in sizes.values():
        for rule in ("FDD/MWKR", "MWKR"):
            if t := todo(names, rule, "-"):
                mk, start = online_rule([insts[n] for n in t], rule)
                check(t, start, mk)
                add(t, rule, "-", mk)
        for method in GREEDY:
            for seed in range(5):
                run = f"on-{method}_10x10_s{seed}"
                if t := todo(names, method, run):
                    model = load_policy(ROOT / "runs" / run / "best.pt")
                    mk, start = run_online(model, [insts[n] for n in t])
                    check(t, start, mk)
                    add(t, method, run, mk)
        print("greedy done", insts[names[0]].proc.shape, flush=True)

    if "--greedy-only" in sys.argv:
        return

    for name, inst in insts.items():
        if (name, "CP-SAT 10s", "-") not in done:
            add([name], "CP-SAT 10s", "-", [solve_cpsat(inst, time_limit=10, workers=4)["makespan"]])
    print("cp-sat done", flush=True)

    for shape, names in sizes.items():
        for method in SEARCH:
            for seed in range(5):
                run = f"on-{method}_10x10_s{seed}"
                if not (t := todo(names, f"{method} + search", run)):
                    continue
                model = load_policy(ROOT / "runs" / run / "best.pt")
                mk, start = run_search(model, [insts[n] for n in t], SEARCH_SAMPLES, max_batch=80)
                check(t, start, mk)
                add(t, f"{method} + search", run, mk)
                print("search", shape, run, flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
