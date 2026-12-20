"""Non-learning baselines: priority dispatching rules and an exact CP-SAT solver.

Dispatching rules use the *same* environment (same left-shift schedule
generation scheme) as the learned policy, so differences come only from the
decision of which job to dispatch next.
"""
from __future__ import annotations

import time

import numpy as np

from .env import JSSPEnv
from .instance import JSSPInstance


def _rule_scores(env: JSSPEnv, rule: str, rng: np.random.Generator) -> np.ndarray:
    """Priority per job; the job with the LOWEST score is dispatched."""
    jobs = np.arange(env.n)
    k = np.minimum(env.next_k, env.m - 1)
    p_next = env.proc[jobs, k]
    remaining_work = np.array([env.proc[j, env.next_k[j]:].sum() for j in jobs])
    remaining_ops = env.m - env.next_k
    if rule == "SPT":       # shortest processing time
        return p_next
    if rule == "LPT":       # longest processing time
        return -p_next
    if rule == "MWKR":      # most work remaining
        return -remaining_work
    if rule == "MOPNR":     # most operations remaining
        return -remaining_ops + 1e-6 * -remaining_work
    if rule == "FIFO":      # earliest job ready time (first come, first served)
        return env.job_ready.copy()
    if rule == "EST":       # earliest achievable start time on the machine
        return np.array([env.earliest_start(j) if env.next_k[j] < env.m else np.inf
                         for j in jobs])
    if rule == "FDD/MWKR":  # flow due date over most work remaining
        flow_due = env.inst.release + np.array(
            [env.proc[j, :env.next_k[j] + 1].sum() for j in jobs])
        return flow_due / np.maximum(remaining_work, 1e-9)
    if rule == "RANDOM":
        return rng.random(env.n)
    raise ValueError(f"unknown rule {rule}")


RULES = ["SPT", "LPT", "MWKR", "MOPNR", "FIFO", "EST", "FDD/MWKR", "RANDOM"]


def solve_rule(inst: JSSPInstance, rule: str, seed: int = 0) -> tuple[float, np.ndarray]:
    env = JSSPEnv(inst)
    rng = np.random.default_rng(seed)
    while not env.done:
        scores = _rule_scores(env, rule, rng)
        scores = np.where(env.mask, scores, np.inf)
        env.step(int(np.argmin(scores)))
    return env.makespan(), env.start.copy()


def solve_cpsat(inst: JSSPInstance, time_limit: float = 60.0, workers: int = 8,
                ) -> dict:
    """Solve with OR-Tools CP-SAT. Returns makespan, bound, optimality flag, schedule."""
    from ortools.sat.python import cp_model

    n, m = inst.proc.shape
    horizon = int(inst.proc.sum() + max(inst.release.max(), 0) +
                  sum(e - s for _, s, e in inst.downtime))
    model = cp_model.CpModel()
    starts = {}
    ends = {}
    per_machine: list[list] = [[] for _ in range(m)]
    for j in range(n):
        for k in range(m):
            p = int(inst.proc[j, k])
            s = model.NewIntVar(0, horizon, f"s{j}_{k}")
            e = model.NewIntVar(0, horizon, f"e{j}_{k}")
            iv = model.NewIntervalVar(s, p, e, f"i{j}_{k}")
            starts[j, k], ends[j, k] = s, e
            per_machine[int(inst.mach[j, k])].append(iv)
            if k > 0:
                model.Add(s >= ends[j, k - 1])
        model.Add(starts[j, 0] >= int(inst.release[j]))
    for machine, s, e in inst.downtime:
        per_machine[machine].append(model.NewIntervalVar(int(s), int(e - s), int(e), "down"))
    for ivs in per_machine:
        model.AddNoOverlap(ivs)
    cmax = model.NewIntVar(0, horizon, "cmax")
    model.AddMaxEquality(cmax, [ends[j, m - 1] for j in range(n)])
    model.Minimize(cmax)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    t0 = time.perf_counter()
    status = solver.Solve(model)
    elapsed = time.perf_counter() - t0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("CP-SAT found no solution")
    start = np.array([[solver.Value(starts[j, k]) for k in range(m)] for j in range(n)],
                     dtype=np.float64)
    return {
        "makespan": float(solver.ObjectiveValue()),
        "bound": float(solver.BestObjectiveBound()),
        "optimal": status == cp_model.OPTIMAL,
        "time": elapsed,
        "start": start,
    }
