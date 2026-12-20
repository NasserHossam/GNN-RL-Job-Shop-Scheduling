"""Job-shop instances: random generation, benchmark file loading and disruptions.

An instance with ``n`` jobs and ``m`` machines is described by two ``(n, m)``
integer arrays:

* ``proc[j, k]`` - processing time of the k-th operation of job j
* ``mach[j, k]`` - machine (0-indexed) that processes that operation

Every job visits every machine exactly once (classic JSSP). Optional dynamic
elements used in the robustness experiments:

* ``release[j]``  - earliest time job j may start (late-arriving jobs)
* ``downtime``    - list of ``(machine, start, end)`` breakdown windows
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class JSSPInstance:
    proc: np.ndarray
    mach: np.ndarray
    name: str = "random"
    release: np.ndarray | None = None
    downtime: list[tuple[int, int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.proc = np.asarray(self.proc, dtype=np.int64)
        self.mach = np.asarray(self.mach, dtype=np.int64)
        if self.proc.shape != self.mach.shape:
            raise ValueError("proc and mach must have the same shape")
        n, m = self.proc.shape
        for j in range(n):
            if sorted(self.mach[j].tolist()) != list(range(m)):
                raise ValueError(f"job {j} must visit every machine exactly once")
        if self.release is None:
            self.release = np.zeros(n, dtype=np.int64)
        else:
            self.release = np.asarray(self.release, dtype=np.int64)

    @property
    def n_jobs(self) -> int:
        return self.proc.shape[0]

    @property
    def n_machines(self) -> int:
        return self.proc.shape[1]

    @property
    def n_ops(self) -> int:
        return self.proc.size

    @property
    def is_dynamic(self) -> bool:
        return bool(self.downtime) or bool(np.any(self.release > 0))


def generate(n_jobs: int, n_machines: int, rng: np.random.Generator,
             low: int = 1, high: int = 99, name: str = "random") -> JSSPInstance:
    """Taillard-style random instance: U[low, high] times, random machine order."""
    proc = rng.integers(low, high + 1, size=(n_jobs, n_machines))
    mach = np.stack([rng.permutation(n_machines) for _ in range(n_jobs)])
    return JSSPInstance(proc, mach, name=name)


def generate_set(n_instances: int, n_jobs: int, n_machines: int, seed: int,
                 prefix: str = "rnd") -> list[JSSPInstance]:
    rng = np.random.default_rng(seed)
    return [generate(n_jobs, n_machines, rng, name=f"{prefix}{n_jobs}x{n_machines}_{i:03d}")
            for i in range(n_instances)]


def add_disruptions(inst: JSSPInstance, rng: np.random.Generator,
                    n_breakdowns: int = 0, breakdown_len: tuple[int, int] = (20, 100),
                    frac_late_jobs: float = 0.0, horizon_frac: float = 0.5,
                    ) -> JSSPInstance:
    """Return a copy of ``inst`` with machine breakdowns and late job releases.

    Breakdown starts and release times are drawn in ``[0, horizon_frac * T]``,
    where T is a trivial makespan lower bound (max job length / machine load).
    """
    n, m = inst.proc.shape
    lb = max(inst.proc.sum(axis=1).max(), np.bincount(
        inst.mach.ravel(), weights=inst.proc.ravel(), minlength=m).max())
    horizon = max(1, int(horizon_frac * lb))
    downtime = list(inst.downtime)
    for _ in range(n_breakdowns):
        machine = int(rng.integers(m))
        start = int(rng.integers(0, horizon))
        length = int(rng.integers(breakdown_len[0], breakdown_len[1] + 1))
        downtime.append((machine, start, start + length))
    release = inst.release.copy()
    n_late = int(round(frac_late_jobs * n))
    if n_late:
        late = rng.choice(n, size=n_late, replace=False)
        release[late] = rng.integers(1, horizon + 1, size=n_late)
    return JSSPInstance(inst.proc.copy(), inst.mach.copy(), name=inst.name + "_dyn",
                        release=release, downtime=_merge_downtime(downtime))


def _merge_downtime(downtime: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Merge overlapping breakdown windows on the same machine."""
    merged: list[tuple[int, int, int]] = []
    for machine in sorted({d[0] for d in downtime}):
        windows = sorted((s, e) for mm, s, e in downtime if mm == machine)
        cur_s, cur_e = windows[0]
        for s, e in windows[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged.append((machine, cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((machine, cur_s, cur_e))
    return merged


def load_instance(path: str | Path, name: str | None = None) -> JSSPInstance:
    """Load a benchmark file in either common text format.

    * Standard / OR-Library: ``n m`` then n lines of ``machine time`` pairs.
    * Taillard: ``n m`` then n lines of times, then n lines of 1-indexed machines.
    Comment lines starting with ``#`` are ignored.
    """
    path = Path(path)
    lines = [ln.split("#")[0].strip() for ln in path.read_text().splitlines()]
    nums = [int(tok) for ln in lines if ln for tok in ln.split()]
    n, m = nums[0], nums[1]
    body = np.array(nums[2:], dtype=np.int64)
    if body.size == 2 * n * m:
        pairs = body.reshape(n, m, 2)
        times_first = body[: n * m].reshape(n, m)
        machines_second = body[n * m:].reshape(n, m)
        # Taillard files list all times first, then 1-indexed machine orders.
        if all(sorted(row.tolist()) == list(range(1, m + 1)) for row in machines_second):
            return JSSPInstance(times_first, machines_second - 1, name=name or path.stem)
        return JSSPInstance(pairs[:, :, 1], pairs[:, :, 0], name=name or path.stem)
    raise ValueError(f"cannot parse {path}: expected {2 * n * m} numbers, got {body.size}")


# Fisher & Thompson (1963) 6x6 instance, optimal makespan 55.
FT06 = JSSPInstance(
    proc=[[1, 3, 6, 7, 3, 6], [8, 5, 10, 10, 10, 4], [5, 4, 8, 9, 1, 7],
          [5, 5, 5, 3, 8, 9], [9, 3, 5, 4, 3, 1], [3, 3, 9, 10, 4, 1]],
    mach=[[2, 0, 1, 3, 5, 4], [1, 2, 4, 5, 0, 3], [2, 3, 5, 0, 1, 4],
          [1, 0, 2, 3, 4, 5], [2, 1, 4, 5, 0, 3], [1, 3, 5, 0, 4, 2]],
    name="ft06",
)
FT06_OPT = 55
