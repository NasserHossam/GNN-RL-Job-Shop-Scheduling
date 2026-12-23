"""How well does each scheduler recover from a single machine breakdown?

    python evaluate_recovery.py

100 random 10x10 shops, all jobs present, each run twice: undisturbed, and with
one breakdown (random machine, start in the first half of the makespan lower
bound, repair time 20-100). Per shop:

* delay: makespan with the breakdown minus makespan without it;
* absorbed: the breakdown did not delay the finish at all (delay <= 0);
* recovery time: time after the repair until the disturbed run has completed at
  least as many operations as the undisturbed run had by the same moment.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jssp import add_disruptions, generate
from jssp.online import online_rule, realised_end, solve_replan
from jssp.online_rl import load_policy, run_online, run_search

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "recovery" / "per_instance.csv"
TEST_SEED = 999_000
N = 100
GREEDY = ["ppoexit-hetero", "bc-hetero", "ppoexit-mlp", "bc-mlp"]
SEARCH = ["ppoexit-hetero", "bcexit-hetero"]


def shops():
    rng = np.random.default_rng(TEST_SEED)
    base = [generate(10, 10, rng) for _ in range(N)]
    return base, [add_disruptions(i, rng, n_breakdowns=1) for i in base]


def ends(inst, start) -> np.ndarray:
    n, m = inst.proc.shape
    return np.sort([realised_end(inst, j, k, start[j, k]) for j in range(n) for k in range(m)])


def recovery_time(clean: np.ndarray, hit: np.ndarray, repaired: float) -> float:
    """First moment >= repair at which the disturbed run has caught up."""
    for t in np.unique(np.concatenate([[repaired], clean, hit])):
        if t >= repaired and (hit <= t).sum() >= (clean <= t).sum():
            return float(t - repaired)
    raise AssertionError("both runs finish all operations, so they must meet")


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(0)
    base, broken = shops()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
    done = {(r["method"], r["run"]) for r in rows}

    def evaluate(method, run, schedule):
        if (method, run) in done:
            return
        s0, s1 = schedule(base), schedule(broken)
        for i, (a, b) in enumerate(zip(base, broken)):
            (_, fail, repaired), = b.downtime
            clean, hit = ends(a, s0[i]), ends(b, s1[i])
            rows.append({"method": method, "run": run, "instance": i, "downtime": repaired - fail,
                         "makespan_clean": clean[-1], "makespan_hit": hit[-1],
                         "delay": hit[-1] - clean[-1], "absorbed": int(hit[-1] <= clean[-1]),
                         "recovery": recovery_time(clean, hit, repaired)})
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(method, run, flush=True)

    for rule in ("FDD/MWKR", "MWKR"):
        evaluate(rule, "-", lambda x, rule=rule: online_rule(x, rule)[1])
    for method in GREEDY:
        for seed in range(5):
            run = f"on-{method}_10x10_s{seed}"
            model = load_policy(ROOT / "runs" / run / "best.pt")
            evaluate(method, run, lambda x: run_online(model, x)[1])
    evaluate("CP-SAT re-planning", "-", lambda x: [solve_replan(i, 10, 4)["start"] for i in x])
    for method in SEARCH:
        for seed in range(5):
            run = f"on-{method}_10x10_s{seed}"
            model = load_policy(ROOT / "runs" / run / "best.pt")

            def searched(x):
                torch.manual_seed(seed)
                return np.concatenate([run_search(model, x[i:i + 25], 16)[1]
                                       for i in range(0, len(x), 25)])

            evaluate(f"{method} + search", run, searched)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
