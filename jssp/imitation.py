"""GNN *non-RL* baseline: behaviour cloning of CP-SAT schedules.

Expert actions: replay the CP-SAT schedule in the environment, always
dispatching the candidate operation with the earliest CP-SAT start time.
Because the environment uses left-shift insertion, every operation starts no
later than in the CP-SAT schedule, so the replayed schedule is at least as good.
The same GNN actor is then trained with cross-entropy on (state, expert action).
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .baselines import solve_cpsat
from .env import N_FEATURES, JSSPEnv
from .instance import generate_set
from .models import build_model, save_model
from .ppo import _stack, run_policy

DEFAULTS = dict(n_jobs=6, n_machines=6, seed=0, encoder="gin", hidden=64, n_layers=3,
                n_train=400, cpsat_time=2.0, epochs=40, lr=1e-3, batch=256,
                val_size=64, val_seed=12345, threads=0)


def expert_trajectory(inst, cpsat_time: float) -> tuple[list[dict], list[int], float]:
    sol = solve_cpsat(inst, time_limit=cpsat_time, workers=4)
    env = JSSPEnv(inst)
    obs, acts = [], []
    while not env.done:
        o = env.observe()
        k = np.minimum(env.next_k, env.m - 1)
        t = np.where(env.mask, sol["start"][np.arange(env.n), k], np.inf)
        a = int(np.argmin(t))
        obs.append(o)
        acts.append(a)
        env.step(a)
    return obs, acts, env.makespan()


def train_bc(cfg: dict, out_dir) -> Path:
    cfg = {**DEFAULTS, **cfg}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    if cfg["threads"]:
        torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    n, m = cfg["n_jobs"], cfg["n_machines"]
    t0 = time.perf_counter()
    insts = generate_set(cfg["n_train"], n, m, seed=10_000 + cfg["seed"], prefix="bc")
    all_obs, all_act = [], []
    for inst in insts:
        o, a, _ = expert_trajectory(inst, cfg["cpsat_time"])
        all_obs += o
        all_act += a
    data = _stack(all_obs)
    acts = torch.tensor(all_act)
    print(f"expert data: {len(acts)} states in {time.perf_counter() - t0:.0f}s")

    model = build_model(cfg, N_FEATURES)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    val_set = generate_set(cfg["val_size"], n, m, cfg["val_seed"], prefix="val")
    best = np.inf
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "time_s", "loss", "acc", "val_makespan"])
        for ep in range(1, cfg["epochs"] + 1):
            model.train()
            perm = torch.randperm(len(acts))
            losses, accs = [], []
            for i in range(0, len(acts), cfg["batch"]):
                idx = perm[i:i + cfg["batch"]]
                logits, _ = model(data["x"][idx], data["adj"][idx], data["cand"][idx],
                                  data["mask"][idx])
                loss = F.cross_entropy(logits, acts[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
                accs.append((logits.argmax(-1) == acts[idx]).float().mean().item())
            val = float(run_policy(model, val_set)["makespan"].mean())
            if val < best:
                best = val
                save_model(model, out / "best.pt")
            log.writerow([ep, round(time.perf_counter() - t0, 1), np.mean(losses),
                          np.mean(accs), val])
            print(f"epoch {ep:3d} | loss {np.mean(losses):.3f} | acc {np.mean(accs):.3f} | "
                  f"val Cmax {val:.2f} (best {best:.2f})", flush=True)
    return out / "best.pt"
