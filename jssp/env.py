"""Job-shop scheduling as a sequential decision process over a disjunctive graph.

Decision process
----------------
* **Step**: pick one job; its next unscheduled operation is placed into the
  schedule. An episode therefore has exactly ``n_jobs * n_machines`` steps.
* **Schedule generation**: *left-shift insertion* - the operation starts at the
  earliest time that respects its job predecessor, its release time, and fits
  into an idle gap on its machine (gaps between scheduled operations or around
  breakdown windows). This yields active schedules.
* **Action mask**: jobs whose operations are all scheduled are infeasible, so
  precedence and machine-capacity constraints can never be violated.
* **Reward**: decrease of the makespan lower bound ``max LB`` (Zhang et al.,
  2020), divided by a per-instance scale. Undiscounted, the episode return
  equals ``(LB_initial - makespan) / scale``, so maximising return minimises
  makespan while giving dense feedback.

Graph observation
-----------------
Nodes are operations. Edges (undirected, plus self loops):
* conjunctive arcs between consecutive operations of a job;
* disjunctive arcs between consecutive *scheduled* operations on a machine,
  which grow as the schedule is built - the graph changes every step.

Node features: ``[LB / scale, scheduled, proc / max_proc, is_candidate,
machine_idle_frac]``.
"""
from __future__ import annotations

import bisect

import numpy as np

from .instance import JSSPInstance

N_FEATURES = 5


class JSSPEnv:
    """Single-instance simulator. Use :class:`JSSPGymEnv` for the Gymnasium API."""

    def __init__(self, inst: JSSPInstance):
        self.inst = inst
        self.n, self.m = inst.proc.shape
        self.N = self.n * self.m
        self.proc = inst.proc.astype(np.float64)
        self.mach = inst.mach
        self.scale = float(self.proc.mean() * self.m)
        self.max_proc = float(self.proc.max())
        # Static conjunctive adjacency (job precedence) + self loops.
        adj = np.eye(self.N, dtype=bool)
        for j in range(self.n):
            for k in range(self.m - 1):
                a, b = j * self.m + k, j * self.m + k + 1
                adj[a, b] = adj[b, a] = True
        self._adj0 = adj
        self.reset()

    # ------------------------------------------------------------------ core
    def reset(self) -> dict:
        n, m = self.n, self.m
        self.next_k = np.zeros(n, dtype=np.int64)
        self.job_ready = self.inst.release.astype(np.float64).copy()
        self.start = np.full((n, m), -1.0)
        self.end = np.full((n, m), -1.0)
        self.scheduled = np.zeros((n, m), dtype=bool)
        # per-machine sorted interval lists; op id -1 marks a breakdown window
        self.intervals: list[list[tuple[float, float, int]]] = [[] for _ in range(m)]
        for machine, s, e in self.inst.downtime:
            bisect.insort(self.intervals[machine], (float(s), float(e), -1))
        self.machine_order: list[list[int]] = [[] for _ in range(m)]
        self.busy = np.zeros(m)
        self.LB = self.job_ready[:, None] + np.cumsum(self.proc, axis=1)
        self.adj = self._adj0.copy()
        self.steps = 0
        return self.observe()

    def step(self, job: int) -> tuple[dict, float, bool, dict]:
        if not 0 <= job < self.n or self.next_k[job] >= self.m:
            raise ValueError(f"infeasible action: job {job}")
        k = int(self.next_k[job])
        op = job * self.m + k
        machine = int(self.mach[job, k])
        dur = self.proc[job, k]
        old_lb = self.LB.max()

        s = self.earliest_start(job)
        bisect.insort(self.intervals[machine], (s, s + dur, op))
        self.start[job, k], self.end[job, k] = s, s + dur
        self.scheduled[job, k] = True
        self.busy[machine] += dur
        self.job_ready[job] = s + dur
        self.next_k[job] += 1
        # lower bounds of this job's remaining operations
        self.LB[job, k] = s + dur
        if k + 1 < self.m:
            self.LB[job, k + 1:] = s + dur + np.cumsum(self.proc[job, k + 1:])
        self._insert_disjunctive(machine, op, s)

        self.steps += 1
        done = self.steps == self.N
        reward = float(old_lb - self.LB.max()) / self.scale
        info = {"makespan": float(self.end.max())} if done else {}
        return self.observe(), reward, done, info

    def earliest_start(self, job: int) -> float:
        """Left-shift insertion: earliest feasible start of the job's next op."""
        k = int(self.next_k[job])
        dur = self.proc[job, k]
        s = self.job_ready[job]
        for a, b, _ in self.intervals[int(self.mach[job, k])]:
            if b <= s:
                continue
            if s + dur <= a:
                break
            s = b
        return float(s)

    def _insert_disjunctive(self, machine: int, op: int, s: float) -> None:
        order = self.machine_order[machine]
        starts = [self.start.flat[o] for o in order]
        pos = bisect.bisect_right(starts, s)
        prev = order[pos - 1] if pos > 0 else None
        nxt = order[pos] if pos < len(order) else None
        if prev is not None and nxt is not None:
            self.adj[prev, nxt] = self.adj[nxt, prev] = False
        for nb in (prev, nxt):
            if nb is not None:
                self.adj[op, nb] = self.adj[nb, op] = True
        order.insert(pos, op)

    # ------------------------------------------------------------ observation
    @property
    def mask(self) -> np.ndarray:
        return self.next_k < self.m

    @property
    def candidates(self) -> np.ndarray:
        return np.arange(self.n) * self.m + np.minimum(self.next_k, self.m - 1)

    @property
    def done(self) -> bool:
        return self.steps == self.N

    def makespan(self) -> float:
        return float(self.end.max())

    def observe(self) -> dict:
        cand = self.candidates
        is_cand = np.zeros(self.N)
        is_cand[cand[self.mask]] = 1.0
        # fraction of each op's machine time already committed (machine load)
        horizon = max(self.LB.max(), 1.0)
        x = np.stack([
            self.LB.ravel() / self.scale,
            self.scheduled.ravel().astype(np.float64),
            self.proc.ravel() / self.max_proc,
            is_cand,
            (self.busy / horizon)[self.mach.ravel()],
        ], axis=1).astype(np.float32)
        return {"x": x, "adj": self.adj.copy(), "cand": cand.copy(), "mask": self.mask.copy()}

    def schedule(self) -> dict:
        return {"start": self.start.copy(), "end": self.end.copy()}


def validate_schedule(inst: JSSPInstance, start: np.ndarray) -> float:
    """Check a complete schedule for feasibility; return its makespan.

    Raises ``AssertionError`` on precedence, release, overlap or breakdown violations.
    """
    proc, mach = inst.proc, inst.mach
    n, m = proc.shape
    assert start.shape == (n, m) and np.all(start >= 0), "schedule incomplete"
    end = start + proc
    assert np.all(start[:, 0] >= inst.release - 1e-9), "release time violated"
    assert np.all(start[:, 1:] >= end[:, :-1] - 1e-9), "job precedence violated"
    for i in range(m):
        ivs = sorted([(start[j, k], end[j, k]) for j in range(n) for k in range(m)
                      if mach[j, k] == i] +
                     [(float(s), float(e)) for mm, s, e in inst.downtime if mm == i])
        for (a1, b1), (a2, _) in zip(ivs, ivs[1:]):
            assert a2 >= b1 - 1e-9, f"overlap on machine {i}"
    return float(end.max())


try:  # Gymnasium wrapper (optional dependency at import time)
    import gymnasium as gym
    from gymnasium import spaces

    class JSSPGymEnv(gym.Env):
        """Gymnasium interface. Each ``reset`` draws an instance from ``sampler``.

        ``sampler(rng) -> JSSPInstance``; instances must share n_jobs / n_machines.
        The action mask is exposed as ``info["action_mask"]``.
        """

        metadata = {"render_modes": []}

        def __init__(self, sampler, n_jobs: int, n_machines: int):
            self.sampler = sampler
            N = n_jobs * n_machines
            self.observation_space = spaces.Dict({
                "x": spaces.Box(-np.inf, np.inf, (N, N_FEATURES), np.float32),
                "adj": spaces.MultiBinary((N, N)),
                "cand": spaces.Box(0, N - 1, (n_jobs,), np.int64),
                "mask": spaces.MultiBinary(n_jobs),
            })
            self.action_space = spaces.Discrete(n_jobs)
            self.sim: JSSPEnv | None = None

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.sim = JSSPEnv(self.sampler(self.np_random))
            obs = self.sim.observe()
            return obs, {"action_mask": obs["mask"]}

        def step(self, action):
            obs, reward, done, info = self.sim.step(int(action))
            info["action_mask"] = obs["mask"]
            return obs, reward, done, False, info
except ImportError:  # pragma: no cover
    pass
