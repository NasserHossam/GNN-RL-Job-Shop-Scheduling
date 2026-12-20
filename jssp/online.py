"""Online job-shop simulator: disruptions are revealed only when they happen.

Unlike :mod:`jssp.env` (which builds a schedule offline with everything known),
this simulator moves a clock forward. At time t the scheduler knows only

* the jobs that have already arrived (``release <= t``), and
* the breakdowns that have already started (``start <= t``). When a machine
  fails its repair time becomes known.

An operation running on a machine that fails is paused and resumes after the
repair (preempt-resume).

Decisions: when a free, working machine has a waiting job, the agent picks the
job that machine processes next. With ``lookahead`` (default) it may also pick
a job that is still being processed elsewhere, provided that job is expected
to arrive before any candidate could finish on this machine (the conflict set
of Giffler & Thompson, 1960). The machine is then reserved and idles until the
job arrives; reservations are not cancelled if a breakdown delays that job.
``lookahead=False`` gives *non-delay* dispatching (a machine never waits).

One step commits one operation, so every episode has ``n_jobs * n_machines``
steps and same-size instances can be simulated in lock step with numpy.

Reward: decrease of a lower bound on the makespan computed from known
information, divided by a scale. It telescopes to ``(LB_0 - makespan) / scale``.
"""
from __future__ import annotations

import numpy as np

from .instance import JSSPInstance

N_OP_FEATURES = 12
N_MACHINE_FEATURES = 7


class OnlineBatchEnv:
    def __init__(self, instances: list[JSSPInstance], lookahead: bool = True):
        self.instances = instances
        self.lookahead = lookahead
        B = len(instances)
        n, m = instances[0].proc.shape
        if any(i.proc.shape != (n, m) for i in instances):
            raise ValueError("instances in a batch must share their size")
        self.B, self.n, self.m, self.N = B, n, m, n * m
        self.proc = np.stack([i.proc for i in instances]).astype(np.float64)
        self.mach = np.stack([i.mach for i in instances])
        self.release = np.stack([i.release for i in instances]).astype(np.float64)
        # breakdown windows padded with start = inf
        W = max(1, max(len(i.downtime) for i in instances))
        self.w_mach = np.zeros((B, W), dtype=np.int64)
        self.w_start = np.full((B, W), np.inf)
        self.w_len = np.zeros((B, W))
        for b, inst in enumerate(instances):
            for w, (i, s, e) in enumerate(inst.downtime):
                self.w_mach[b, w], self.w_start[b, w], self.w_len[b, w] = i, s, e - s

        self._b = np.arange(B)
        # tail[b, j, k] = work of job j from operation k to the end (tail[..., m] = 0)
        self.tail = np.zeros((B, n, m + 1))
        self.tail[:, :, :m] = np.cumsum(self.proc[:, :, ::-1], axis=2)[:, :, ::-1]

        self.t = self.release.min(axis=1)
        self.next_k = np.zeros((B, n), dtype=np.int64)
        self.job_free = self.release.copy()      # end of the job's running op, as currently known
        self.mach_free = np.zeros((B, m))        # end of the machine's running op, as currently known
        self.mach_job = np.full((B, m), -1)      # last job dispatched on the machine
        self.reserved = np.full((B, m), -1)      # job the machine is waiting for, or -1
        self.down_until = np.zeros((B, m))
        self.revealed = np.zeros((B, W), dtype=bool)
        self.start = np.full((B, n, m), -1.0)
        self.steps = 0
        self._reveal_failures()
        self._advance()
        # feature / reward scale uses only jobs known at the first decision
        known = self.arrived[:, :, None]
        self.p_mean = (self.proc * known).sum((1, 2)) / (known.sum((1, 2)) * m)
        self.scale = self.p_mean * m
        self._lb = self.lower_bound()

    # ---------------------------------------------------------------- state
    @property
    def arrived(self) -> np.ndarray:
        return self.release <= self.t[:, None]

    @property
    def next_mach(self) -> np.ndarray:
        k = np.minimum(self.next_k, self.m - 1)
        return np.take_along_axis(self.mach, k[:, :, None], 2)[:, :, 0]

    @property
    def mach_avail(self) -> np.ndarray:
        return np.maximum(self.mach_free, self.down_until)

    @property
    def mask(self) -> np.ndarray:
        """Jobs that may be committed to their next machine right now."""
        t = self.t[:, None]
        i = self.next_mach
        free = (self.mach_avail <= t) & (self.reserved < 0)
        wants = (self.next_k < self.m) & self.arrived & np.take_along_axis(free, i, 1)
        ready = wants & (self.job_free <= t)
        if not self.lookahead:
            return ready
        est = np.maximum(self.job_free, t)
        k = np.minimum(self.next_k, self.m - 1)
        ect = np.where(wants, est + np.take_along_axis(self.proc, k[:, :, None], 2)[:, :, 0], np.inf)
        b = np.broadcast_to(self._b[:, None], i.shape)
        first_ect = np.full((self.B, self.m), np.inf)
        np.minimum.at(first_ect, (b, i), ect)
        has_ready = np.zeros((self.B, self.m), dtype=bool)
        np.logical_or.at(has_ready, (b, i), ready)
        return wants & has_ready[b, i] & (est < first_ect[b, i])

    @property
    def expected_avail(self) -> np.ndarray:
        """When each machine can start its next undecided work, as currently known.

        For a reserved machine this is the expected start of the reserved job.
        """
        b = self._b[:, None]
        arrives = np.where(self.reserved >= 0, self.job_free[b, self.reserved], 0.0)
        return np.maximum(self.mach_avail, arrives)

    @property
    def finished(self) -> np.ndarray:
        """Environments in which every (known) operation has started."""
        return (self.next_k >= self.m).all(axis=1)

    @property
    def done(self) -> bool:
        return bool(self.finished.all())

    def known_world(self, idx: np.ndarray) -> "OnlineBatchEnv":
        """Copies of environments ``idx`` containing only what is known now.

        Jobs that have not arrived are removed and future breakdowns are
        deleted, so simulating the copy is planning, not peeking. Copies may
        need different numbers of steps; finished ones ignore further actions.
        """
        new = object.__new__(OnlineBatchEnv)
        new.__dict__.update({k: v[idx].copy() if isinstance(v, np.ndarray) else v
                             for k, v in self.__dict__.items()})
        new.instances = None
        new.B, new._b = len(idx), np.arange(len(idx))
        hidden = ~new.arrived
        new.next_k[hidden] = self.m
        new.job_free[hidden] = new.release[hidden] = 0.0
        new.proc[hidden] = 0.0
        new.tail[hidden] = 0.0
        new.w_start[~new.revealed] = np.inf
        return new

    def makespan(self) -> np.ndarray:
        return self.job_free.max(axis=1)

    def machine_load(self) -> np.ndarray:
        """Known, not yet started work per machine."""
        waiting = (np.arange(self.m) >= self.next_k[:, :, None]) & self.arrived[:, :, None]
        load = np.zeros((self.B, self.m))
        b = np.broadcast_to(self._b[:, None, None], self.mach.shape)
        np.add.at(load, (b, self.mach), self.proc * waiting)
        return load

    def lower_bound(self) -> np.ndarray:
        t = self.t[:, None]
        work = np.take_along_axis(self.tail, self.next_k[:, :, None], 2)[:, :, 0]
        job_lb = np.where(work > 0, np.maximum(self.job_free, t) + work, self.job_free)
        job_lb = np.where(self.arrived, job_lb, 0.0)
        load = self.machine_load()
        mach_lb = np.where(load > 0, np.maximum(self.expected_avail, t) + load, 0.0)
        return np.maximum(job_lb.max(1), mach_lb.max(1))

    # ------------------------------------------------------------- dynamics
    def step(self, jobs: np.ndarray) -> np.ndarray:
        b = np.flatnonzero(~self.finished)
        jobs = np.asarray(jobs)[b]
        if not self.mask[b, jobs].all():
            raise ValueError("infeasible action")
        self.reserved[b, self.next_mach[b, jobs]] = jobs
        self._start_reserved()
        self.steps += 1
        self._advance()
        if self.finished.any():
            self._finish()
        lb = self.lower_bound()
        reward = (self._lb - lb) / self.scale
        self._lb = lb
        return reward

    def _start_reserved(self) -> None:
        """Start every reserved job that has arrived at its (working) machine."""
        t = self.t[:, None]
        b, i = np.nonzero((self.reserved >= 0) & (self.expected_avail <= t))
        if len(b) == 0:
            return
        j = self.reserved[b, i]
        k = self.next_k[b, j]
        now = self.t[b]
        self.start[b, j, k] = now
        self.job_free[b, j] = self.mach_free[b, i] = now + self.proc[b, j, k]
        self.mach_job[b, i] = j
        self.next_k[b, j] += 1
        self.reserved[b, i] = -1

    def _reveal_failures(self) -> None:
        """Apply every breakdown whose start time has been reached."""
        b, w = np.nonzero(~self.revealed & (self.w_start <= self.t[:, None]))
        if len(b) == 0:
            return
        self.revealed[b, w] = True
        i, s, d = self.w_mach[b, w], self.w_start[b, w], self.w_len[b, w]
        self.down_until[b, i] = s + d
        busy = self.mach_free[b, i] > s
        b, i, d = b[busy], i[busy], d[busy]
        self.mach_free[b, i] += d
        self.job_free[b, self.mach_job[b, i]] += d

    def _advance(self) -> None:
        """Move each clock to the next decision (or until every operation has started)."""
        while True:
            idle = ~self.mask.any(axis=1) & (self.next_k < self.m).any(axis=1)
            if not idle.any():
                return
            t = self.t[:, None]
            future = lambda a: np.where(a > t, a, np.inf).min(axis=1)  # noqa: E731
            nxt = np.minimum.reduce([
                future(self.job_free), future(self.mach_avail),
                np.where(self.revealed, np.inf, self.w_start).min(axis=1)])
            self.t = np.where(idle, nxt, self.t)
            self._reveal_failures()
            self._start_reserved()

    def _finish(self) -> None:
        """Where all operations have started, let running ones (and late failures) play out."""
        fin = self.finished
        while True:
            running = self.mach_free > self.t[:, None]
            hit = (~self.revealed & (self.w_start < np.take_along_axis(
                self.mach_free, self.w_mach, 1)) & np.take_along_axis(running, self.w_mach, 1)
                   & fin[:, None])
            nxt = np.where(hit, self.w_start, np.inf).min(axis=1)
            if np.isinf(nxt).all():
                break
            self.t = np.where(np.isinf(nxt), self.t, nxt)
            self._reveal_failures()
        self.t = np.where(fin, np.maximum(self.t, self.makespan()), self.t)

    # ----------------------------------------------------------- observation
    def observe(self) -> dict[str, np.ndarray]:
        """Residual graph: unfinished operations of arrived jobs + machine nodes.

        Finished operations and jobs that have not arrived are masked out and
        zeroed, so the policy cannot see future arrivals or breakdowns.
        """
        B, n, m = self.B, self.n, self.m
        t = self.t[:, None]
        sc = self.scale[:, None]
        ks = np.arange(m)
        arrived = self.arrived
        waiting = (ks >= self.next_k[:, :, None]) & arrived[:, :, None]
        running = (ks == self.next_k[:, :, None] - 1) & (self.job_free > t)[:, :, None]
        active = waiting | running
        mask = self.mask
        job_start = np.maximum(self.job_free, t)                          # (B,n)
        work = np.take_along_axis(self.tail, self.next_k[:, :, None], 2)  # (B,n,1)
        # earliest start of each waiting op if the job never queued
        est = job_start[:, :, None] + work - self.tail[:, :, :m] - t[:, :, None]
        load = self.machine_load()
        avail = np.maximum(self.expected_avail, t) - t
        down = self.down_until > t
        mach_lb = avail + load
        horizon = np.maximum(self._lb - self.t, 1e-9)[:, None]
        bi = self._b[:, None, None]
        remaining = np.where(running, (self.job_free - t)[:, :, None], self.proc)
        job_rem = np.where(running, remaining + work, self.tail[:, :, :m])
        job_lb = (job_start - t)[:, :, None] + work
        selectable = (ks == self.next_k[:, :, None]) & mask[:, :, None]
        held = self.reserved[self._b[:, None], self.next_mach] == np.arange(n)
        held = (ks == self.next_k[:, :, None]) & (held & (self.next_k < m))[:, :, None]
        wait = np.where((self.next_k < m) & (self.job_free <= t), t - self.job_free, 0.0)
        s3, pm = sc[:, :, None], self.p_mean[:, None, None]
        x = np.stack(np.broadcast_arrays(
            running, selectable, held, remaining / pm, np.where(running, 0, est) / s3, job_rem / s3,
            (m - ks) / m, job_lb / horizon[:, :, None],
            wait[:, :, None] / s3 * (ks == self.next_k[:, :, None]),
            avail[bi, self.mach] / s3, down[bi, self.mach],
            mach_lb[bi, self.mach] / horizon[:, :, None]), axis=-1)
        x = (x * active[..., None]).reshape(B, self.N, -1).astype(np.float32)

        count = np.zeros((B, m))
        np.add.at(count, (np.broadcast_to(bi, self.mach.shape), self.mach), waiting)
        queue = np.zeros((B, m))
        np.add.at(queue, (np.broadcast_to(self._b[:, None], (B, n)), self.next_mach),
                  (self.next_k < m) & (self.job_free <= t))
        xm = np.stack([avail / sc, down, load / sc, mach_lb / horizon,
                       count / m, queue / m, self.reserved >= 0], axis=-1).astype(np.float32)
        cand = np.arange(n) * m + np.minimum(self.next_k, m - 1)
        return {"x": x, "xm": xm, "active": active.reshape(B, self.N),
                "mach": self.mach.reshape(B, self.N), "cand": cand, "mask": mask}


# --------------------------------------------------------------------- checks
def realised_end(inst: JSSPInstance, j: int, k: int, start: float) -> float:
    """End of an operation under preempt-resume breakdowns."""
    end = start + float(inst.proc[j, k])
    for i, s, e in sorted(inst.downtime, key=lambda d: d[1]):
        if i == inst.mach[j, k] and start < s < end:
            end += e - s
    return end


def validate_online(inst: JSSPInstance, start: np.ndarray) -> float:
    """Independent feasibility check of an executed schedule; returns its makespan."""
    n, m = inst.proc.shape
    assert np.all(start >= 0), "schedule incomplete"
    end = np.array([[realised_end(inst, j, k, start[j, k]) for k in range(m)] for j in range(n)])
    assert np.all(start[:, 0] >= inst.release), "job started before it arrived"
    assert np.all(start[:, 1:] >= end[:, :-1]), "job precedence violated"
    for i in range(m):
        ops = sorted((start[j, k], end[j, k]) for j in range(n) for k in range(m)
                     if inst.mach[j, k] == i)
        for (_, b1), (a2, _) in zip(ops, ops[1:]):
            assert a2 >= b1, f"overlap on machine {i}"
        for mm, s, e in inst.downtime:
            if mm == i:
                assert not any(s <= a < e for a, _ in ops), f"op started on failed machine {i}"
    return float(end.max())


# ------------------------------------------------------------------ baselines
ONLINE_RULES = ["SPT", "LPT", "MWKR", "MOPNR", "FIFO", "FDD/MWKR", "RANDOM"]


def online_rule(instances: list[JSSPInstance], rule: str, seed: int = 0,
                lookahead: bool = True) -> tuple[np.ndarray, np.ndarray]:
    env = OnlineBatchEnv(instances, lookahead)
    rng = np.random.default_rng(seed)
    while not env.done:
        k = np.minimum(env.next_k, env.m - 1)[:, :, None]
        p = np.take_along_axis(env.proc, k, 2)[:, :, 0]
        work = np.take_along_axis(env.tail, k, 2)[:, :, 0]
        if rule == "SPT":
            score = p
        elif rule == "LPT":
            score = -p
        elif rule == "MWKR":
            score = -work
        elif rule == "MOPNR":
            score = env.next_k - 1e-6 * work
        elif rule == "FIFO":
            score = env.job_free
        elif rule == "FDD/MWKR":
            score = (env.release + env.tail[:, :, 0] - work + p) / work
        elif rule == "RANDOM":
            score = rng.random((env.B, env.n))
        else:
            raise ValueError(f"unknown rule {rule}")
        env.step(np.where(env.mask, score, np.inf).argmin(1))
    return env.makespan(), env.start


def _solve_known(inst: JSSPInstance, now: float, started: np.ndarray, time_limit: float,
                 workers: int, hint: np.ndarray | None = None,
                 hindsight: bool = False) -> tuple[np.ndarray, float, bool]:
    """CP-SAT plan using only what is known at ``now``.

    Operations with ``started >= 0`` keep their start; all others start at or
    after ``now``. ``hindsight`` reveals the whole future. Returns planned starts (-1 for unknown jobs), the lower
    bound and whether the plan is proven optimal for the known information.
    """
    from ortools.sat.python import cp_model

    n, m = inst.proc.shape
    jobs = [j for j in range(n) if hindsight or inst.release[j] <= now]
    windows = [w for w in inst.downtime if hindsight or w[1] <= now]
    horizon = int(max(now, inst.release.max()) + inst.proc.sum() + sum(e - s for _, s, e in windows))
    model = cp_model.CpModel()
    S, E, per_machine = {}, {}, [[] for _ in range(m)]
    for j in jobs:
        for k in range(m):
            p, i = int(inst.proc[j, k]), int(inst.mach[j, k])
            fixed = started[j, k] >= 0
            lo = int(started[j, k]) if fixed else int(max(now, inst.release[j]))
            s = model.NewIntVar(lo, lo if fixed else horizon, "")
            e = model.NewIntVar(0, horizon, "")
            ext = []
            for mm, ws, we in windows:
                if mm != i:
                    continue
                before, span, after = (model.NewBoolVar("") for _ in range(3))
                model.AddExactlyOne(before, span, after)
                model.Add(e <= ws).OnlyEnforceIf(before)
                model.Add(s < ws).OnlyEnforceIf(span)
                model.Add(e > we).OnlyEnforceIf(span)
                model.Add(s >= we).OnlyEnforceIf(after)
                ext.append((we - ws) * span)
            size = model.NewIntVar(p, horizon, "")
            model.Add(size == p + sum(ext))
            per_machine[i].append(model.NewIntervalVar(s, size, e, ""))
            S[j, k], E[j, k] = s, e
            if k:
                model.Add(s >= E[j, k - 1])
            if hint is not None and hint[j, k] >= 0:
                model.AddHint(s, int(hint[j, k]))
    for ivs in per_machine:
        model.AddNoOverlap(ivs)
    cmax = model.NewIntVar(0, horizon, "")
    model.AddMaxEquality(cmax, [E[j, m - 1] for j in jobs])
    model.Minimize(cmax)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    ok = (cp_model.OPTIMAL, cp_model.FEASIBLE)
    status = solver.Solve(model)
    if status not in ok:  # wall-clock limit hit before any plan (e.g. busy CPU): retry longer
        solver.parameters.max_time_in_seconds = 10 * time_limit
        status = solver.Solve(model)
    if status not in ok:
        raise RuntimeError(f"CP-SAT found no plan within {11 * time_limit}s")
    plan = np.full((n, m), -1.0)
    for (j, k), s in S.items():
        plan[j, k] = solver.Value(s)
    return plan, solver.BestObjectiveBound(), status == cp_model.OPTIMAL


def solve_clairvoyant(inst: JSSPInstance, time_limit: float = 30.0, workers: int = 4) -> dict:
    """Optimum *with hindsight*: every arrival and breakdown known at time 0.

    No online method can beat this; it is the reference for the gap.
    """
    plan, bound, optimal = _solve_known(inst, 0, np.full(inst.proc.shape, -1.0),
                                        time_limit, workers, hindsight=True)
    return {"makespan": validate_online(inst, plan), "bound": bound, "optimal": optimal,
            "start": plan}


def solve_replan(inst: JSSPInstance, time_limit: float = 5.0, workers: int = 4) -> dict:
    """Predictive-reactive CP-SAT: re-optimise the remaining work at every disruption.

    Uses exactly the information the online policy has. Also returns the plans
    ``[(time, planned_starts)]``, which serve as expert labels for imitation.
    """
    events = sorted({0.0} | {float(r) for r in inst.release if r > 0} |
                    {float(s) for _, s, _ in inst.downtime})
    plan = np.full(inst.proc.shape, -1.0)
    plans = []
    for now in events:
        if not (inst.release <= now).any():
            continue
        started = np.where((plan >= 0) & (plan < now), plan, -1.0)
        plan, _, _ = _solve_known(inst, now, started, time_limit, workers,
                                  hint=plan if plans else None)
        plans.append((now, plan))
    return {"makespan": validate_online(inst, plan), "start": plan, "plans": plans}
