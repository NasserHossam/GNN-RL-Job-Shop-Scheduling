"""PPO training (clipped objective, GAE, masked categorical policy) and policy rollout."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import N_FEATURES, JSSPEnv
from .instance import JSSPInstance, add_disruptions, generate, generate_set
from .models import build_model, save_model

DEFAULTS = dict(
    n_jobs=6, n_machines=6, seed=0,
    encoder="gin", hidden=64, n_layers=3,
    n_envs=16, iters=1000, lr=3e-4, epochs=3, minibatch=512,
    gamma=1.0, gae_lambda=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
    val_every=20, val_size=64, val_seed=12345,
    # dynamic training (0 = static JSSP)
    train_breakdowns=0, train_late_frac=0.0,
    threads=0,
    init="",  # optional checkpoint to warm-start from (e.g. behaviour cloning)
)


def _stack(obs: list[dict]) -> dict[str, torch.Tensor]:
    return {
        "x": torch.from_numpy(np.stack([o["x"] for o in obs])),
        "adj": torch.from_numpy(np.stack([o["adj"] for o in obs])),
        "cand": torch.from_numpy(np.stack([o["cand"] for o in obs])).long(),
        "mask": torch.from_numpy(np.stack([o["mask"] for o in obs])),
    }


@torch.no_grad()
def run_policy(model, instances: list[JSSPInstance], greedy: bool = True,
               n_samples: int = 1, seed: int = 0, batch_size: int = 64) -> dict:
    """Roll out the policy on each instance.

    ``greedy`` takes the argmax action. Otherwise ``n_samples`` schedules are
    sampled per instance and the best is kept. Instances in a batch must share
    their size. Returns makespans, start-time arrays and wall-clock seconds.
    """
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    reps = 1 if greedy else n_samples
    t0 = time.perf_counter()
    best = [np.inf] * len(instances)
    best_start: list = [None] * len(instances)
    jobs = [(i, r) for i in range(len(instances)) for r in range(reps)]
    for b0 in range(0, len(jobs), batch_size):
        chunk = jobs[b0:b0 + batch_size]
        envs = [JSSPEnv(instances[i]) for i, _ in chunk]
        obs = [e.observe() for e in envs]
        while not envs[0].done:
            t = _stack(obs)
            logits, _ = model(t["x"], t["adj"], t["cand"], t["mask"])
            if greedy:
                act = logits.argmax(-1)
            else:
                act = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(-1)
            obs = [e.step(int(a))[0] for e, a in zip(envs, act)]
        for (i, _), e in zip(chunk, envs):
            if e.makespan() < best[i]:
                best[i], best_start[i] = e.makespan(), e.start.copy()
    return {"makespan": np.array(best), "start": best_start,
            "time": time.perf_counter() - t0}


def train(cfg: dict, out_dir: str | Path) -> Path:
    cfg = {**DEFAULTS, **cfg}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    if cfg["threads"]:
        torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    n, m = cfg["n_jobs"], cfg["n_machines"]
    N = n * m

    model = build_model(cfg, N_FEATURES)
    if cfg["init"]:
        ckpt = torch.load(cfg["init"], map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    val_set = generate_set(cfg["val_size"], n, m, cfg["val_seed"], prefix="val")
    best_val = np.inf
    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["iter", "env_steps", "time_s", "train_makespan", "val_makespan",
                  "policy_loss", "value_loss", "entropy"])
    t_start = time.perf_counter()

    def sample_instance() -> JSSPInstance:
        inst = generate(n, m, rng)
        if cfg["train_breakdowns"] or cfg["train_late_frac"]:
            inst = add_disruptions(inst, rng, n_breakdowns=cfg["train_breakdowns"],
                                   frac_late_jobs=cfg["train_late_frac"])
        return inst

    B, T = cfg["n_envs"], N
    for it in range(1, cfg["iters"] + 1):
        # ---------------------------------------------------------- rollout
        model.eval()
        envs = [JSSPEnv(sample_instance()) for _ in range(B)]
        obs = [e.observe() for e in envs]
        buf_x = torch.zeros(T, B, N, N_FEATURES)
        buf_adj = torch.zeros(T, B, N, N, dtype=torch.bool)
        buf_cand = torch.zeros(T, B, n, dtype=torch.long)
        buf_mask = torch.zeros(T, B, n, dtype=torch.bool)
        buf_act = torch.zeros(T, B, dtype=torch.long)
        buf_logp = torch.zeros(T, B)
        buf_val = torch.zeros(T, B)
        buf_rew = torch.zeros(T, B)
        with torch.no_grad():
            for t in range(T):
                s = _stack(obs)
                logits, value = model(s["x"], s["adj"], s["cand"], s["mask"])
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                buf_x[t], buf_adj[t], buf_cand[t], buf_mask[t] = s["x"], s["adj"], s["cand"], s["mask"]
                buf_act[t], buf_logp[t], buf_val[t] = act, dist.log_prob(act), value
                step = [e.step(int(a)) for e, a in zip(envs, act)]
                obs = [r[0] for r in step]
                buf_rew[t] = torch.tensor([r[1] for r in step])
        train_mk = float(np.mean([e.makespan() for e in envs]))

        # --------------------------------------------------- GAE (episode ends at T)
        adv = torch.zeros(T, B)
        last = torch.zeros(B)
        for t in reversed(range(T)):
            next_v = buf_val[t + 1] if t + 1 < T else torch.zeros(B)
            delta = buf_rew[t] + cfg["gamma"] * next_v - buf_val[t]
            last = delta + cfg["gamma"] * cfg["gae_lambda"] * last
            adv[t] = last
        ret = adv + buf_val

        # ----------------------------------------------------------- update
        model.train()
        flat = lambda z: z.reshape(T * B, *z.shape[2:])  # noqa: E731
        fx, fadj, fcand, fmask = flat(buf_x), flat(buf_adj), flat(buf_cand), flat(buf_mask)
        fact, flogp, fadv, fret = flat(buf_act), flat(buf_logp), flat(adv), flat(ret)
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)
        stats = []
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(T * B)
            for i in range(0, T * B, cfg["minibatch"]):
                idx = perm[i:i + cfg["minibatch"]]
                logits, value = model(fx[idx], fadj[idx], fcand[idx], fmask[idx])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(fact[idx])
                ratio = torch.exp(logp - flogp[idx])
                a = fadv[idx]
                pl = -torch.min(ratio * a, ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * a).mean()
                vl = (value - fret[idx]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pl + cfg["vf_coef"] * vl - cfg["ent_coef"] * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
                opt.step()
                stats.append((pl.item(), vl.item(), ent.item()))
        pl_m, vl_m, ent_m = np.mean(stats, axis=0)

        # ------------------------------------------------------- validation
        val_mk = ""
        if it % cfg["val_every"] == 0 or it == cfg["iters"]:
            val_mk = float(run_policy(model, val_set, greedy=True)["makespan"].mean())
            if val_mk < best_val:
                best_val = val_mk
                save_model(model, out / "best.pt")
            print(f"it {it:5d} | train Cmax {train_mk:8.1f} | val Cmax {val_mk:8.2f} "
                  f"(best {best_val:8.2f}) | ent {ent_m:.3f} | "
                  f"{time.perf_counter() - t_start:7.0f}s", flush=True)
        log.writerow([it, it * B * T, round(time.perf_counter() - t_start, 2),
                      round(train_mk, 2), val_mk, round(pl_m, 5), round(vl_m, 5),
                      round(ent_m, 4)])
        log_f.flush()
    save_model(model, out / "last.pt")
    log_f.close()
    return out / "best.pt"
