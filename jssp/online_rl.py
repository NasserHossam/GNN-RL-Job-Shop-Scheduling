"""Heterogeneous GNN policy for online scheduling, trained by imitation and/or PPO.

Residual graph: operation nodes (unfinished operations of arrived jobs) and
machine nodes. Messages: job predecessor -> op, job successor -> op,
ops -> machine (mean over its unfinished ops), machine -> op.

Encoders: ``hetero`` (full), ``nojob`` (no predecessor / successor messages),
``nomach`` (no machine messages), ``mlp`` (no messages at all). All encoders
receive the same node features, which already include the state of each
operation's machine, so the MLP is an informed baseline.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .instance import JSSPInstance, add_disruptions, generate
from .models import mlp
from .online import N_MACHINE_FEATURES, N_OP_FEATURES, OnlineBatchEnv, solve_replan

ENCODERS = ("hetero", "nojob", "nomach", "mlp")


class HeteroLayer(nn.Module):
    def __init__(self, dim: int, use_job: bool, use_mach: bool):
        super().__init__()
        self.use_job, self.use_mach = use_job, use_mach
        self.op_net = mlp(dim * (1 + 2 * use_job + use_mach), dim, dim)
        self.op_norm = nn.LayerNorm(dim)
        if use_mach:
            self.mach_net = mlp(2 * dim, dim, dim)
            self.mach_norm = nn.LayerNorm(dim)

    def forward(self, h, hm, g):
        """h (A, D) active operations only, hm (B*m, D) machines, g: index tensors."""
        parts = [h]
        if self.use_job:
            padded = F.pad(h, (0, 0, 0, 1))  # last row = zeros for "no neighbour"
            parts += [padded[g["pred"]], padded[g["succ"]]]
        if self.use_mach:
            mean = torch.zeros_like(hm).index_add(0, g["mach"], h) / g["mach_count"]
            hm = self.mach_norm(hm + self.mach_net(torch.cat([hm, mean], -1)))
            parts.append(hm[g["mach"]])
        return self.op_norm(h + self.op_net(torch.cat(parts, -1))), hm


def graph_index(o: dict) -> dict:
    """Compact indexing so that only active operations are computed."""
    active, (B, m) = o["active"], o["xm"].shape[:2]
    N = active.shape[1]
    b, node = active.nonzero(as_tuple=True)
    A = len(b)
    pos = torch.full((B, N), A, device=active.device)  # A = index of the zero row
    pos[b, node] = torch.arange(A, device=active.device)
    k = node % m
    mach = b * m + o["mach"][b, node]
    return dict(
        batch=b, node=node, mach=mach,
        pred=torch.where(k > 0, pos[b, (node - 1).clamp(min=0)], A),
        succ=torch.where(k < m - 1, pos[b, (node + 1).clamp(max=N - 1)], A),
        mach_count=torch.bincount(mach, minlength=B * m).clamp(min=1).unsqueeze(-1),
        op_count=torch.bincount(b, minlength=B).clamp(min=1).unsqueeze(-1),
        cand=pos.gather(1, o["cand"]))


class OnlinePolicy(nn.Module):
    def __init__(self, hidden: int = 64, n_layers: int = 3, encoder: str = "hetero"):
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f"unknown encoder {encoder}")
        self.config = dict(hidden=hidden, n_layers=n_layers, encoder=encoder)
        self.use_mach = encoder in ("hetero", "nojob")
        self.embed_op = nn.Linear(N_OP_FEATURES, hidden)
        self.embed_mach = nn.Linear(N_MACHINE_FEATURES, hidden)
        self.layers = nn.ModuleList(
            HeteroLayer(hidden, encoder in ("hetero", "nomach"), self.use_mach)
            for _ in range(n_layers))
        self.actor = mlp(3 * hidden, hidden, 1)
        self.critic = mlp(2 * hidden, hidden, 1)

    def forward(self, o: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Inputs may live on the CPU; outputs are returned on the CPU, so only
        the network itself needs to be on a GPU."""
        device = self.embed_op.weight.device
        if device.type != "cpu":
            o = {k: v.to(device, non_blocking=True) for k, v in o.items()}
            logits, value = self._forward(o)
            return logits.cpu(), value.cpu()
        return self._forward(o)

    def _forward(self, o: dict) -> tuple[torch.Tensor, torch.Tensor]:
        ix = graph_index(o)
        B, m = o["xm"].shape[:2]
        h = self.embed_op(o["x"][ix["batch"], ix["node"]])
        hm = self.embed_mach(o["xm"]).flatten(0, 1)
        for layer in self.layers:
            h, hm = layer(h, hm, ix)
        D = h.shape[-1]
        ops = torch.zeros(B, D, device=h.device).index_add(0, ix["batch"], h) / ix["op_count"]
        g = torch.cat([ops, hm.view(B, m, D).mean(1)], -1)
        hc = F.pad(h, (0, 0, 0, 1))[ix["cand"]]
        logits = self.actor(torch.cat([hc, g.unsqueeze(1).expand(-1, hc.shape[1], -1)], -1))
        return (logits.squeeze(-1).masked_fill(~o["mask"], float("-inf")),
                self.critic(g).squeeze(-1))


def to_torch(obs: dict) -> dict:
    return {k: torch.from_numpy(v) for k, v in obs.items() if k != "cand"} | {
        "cand": torch.from_numpy(np.broadcast_to(obs["cand"], obs["mask"].shape).copy())}


def choose(model, env: OnlineBatchEnv, sample: bool = False, greedy: np.ndarray | None = None):
    """One decision per environment; the model is run only where there is a choice.

    Returns actions plus, for the environments with more than one startable
    job, (their indices, observation, actions, log-probs, values).
    """
    obs = env.observe()
    actions = obs["mask"].argmax(1)
    b = np.flatnonzero(obs["mask"].sum(1) > 1)
    if len(b) == 0:
        return actions, None
    obs["cand"] = np.broadcast_to(obs["cand"], obs["mask"].shape)
    o = {k: torch.from_numpy(v[b]) for k, v in obs.items()}
    logits, value = model(o)
    dist = torch.distributions.Categorical(logits=logits)
    a = dist.sample() if sample else logits.argmax(-1)
    if greedy is not None:  # these environments take the most likely action
        a = torch.where(torch.from_numpy(greedy[b]), logits.argmax(-1), a)
    actions[b] = a.numpy()
    return actions, (torch.from_numpy(b), o, a, dist.log_prob(a), value)


def cat_obs(chunks: list[dict]) -> dict:
    return {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}


def save_policy(model: OnlinePolicy, path) -> None:
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_policy(path) -> OnlinePolicy:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = OnlinePolicy(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


@torch.no_grad()
def run_online(model: OnlinePolicy, instances: list[JSSPInstance]) -> tuple[np.ndarray, np.ndarray]:
    """Greedy online execution. Sampling several schedules and keeping the best
    would need hindsight, so it is deliberately not offered here."""
    env = OnlineBatchEnv(instances)
    while not env.done:
        env.step(choose(model, env)[0])
    return env.makespan(), env.start


@torch.no_grad()
def run_search(model: OnlinePolicy, instances: list[JSSPInstance], n_samples: int = 32,
               max_batch: int = 512, record: bool = False):
    """Online execution with policy-guided re-planning.

    Whenever something new is revealed (arrival or breakdown), the policy
    simulates ``n_samples`` completions (one greedy, the rest sampled) of the
    *known* world, and the best plan is followed until the next revelation.
    This is the learned counterpart of CP-SAT re-planning: both use the same
    information. With ``record`` the executed decisions are returned as
    training targets.
    """
    env = OnlineBatchEnv(instances)
    B = env.B
    seen = np.full(B, -1)
    plans: list[list[int]] = [[] for _ in range(B)]
    obs_log, act_log = [], []
    while not env.done:
        info = env.arrived.sum(1) + env.revealed.sum(1)
        live = ~env.finished
        for chunk in np.array_split(np.flatnonzero(live & (info != seen)),
                                    max(1, int(np.ceil(B * n_samples / max_batch)))):
            if len(chunk) == 0:
                continue
            world = env.known_world(np.repeat(chunk, n_samples))
            greedy = np.arange(world.B) % n_samples == 0
            moves, alive = [], []
            while not world.done:
                alive.append(~world.finished)
                a = choose(model, world, sample=True, greedy=greedy)[0]
                moves.append(a)
                world.step(a)
            moves, alive = np.array(moves), np.array(alive)
            best = world.makespan().reshape(len(chunk), n_samples).argmin(1)
            for c, b in enumerate(chunk):
                r = c * n_samples + best[c]
                plans[b] = moves[alive[:, r], r].tolist()[::-1]
        seen = info
        act = np.array([p.pop() if p else 0 for p in plans])
        if record:
            o = env.observe()
            b = np.flatnonzero(o["mask"].sum(1) > 1)
            if len(b):
                o["cand"] = np.broadcast_to(o["cand"], o["mask"].shape)
                obs_log.append({k: torch.from_numpy(v[b]) for k, v in o.items()})
                act_log.append(torch.from_numpy(act[b]))
        env.step(act)
    if record:
        return env.makespan(), env.start, cat_obs(obs_log), torch.cat(act_log)
    return env.makespan(), env.start


def sample_disrupted(n: int, m: int, rng: np.random.Generator, max_breakdowns: int,
                     max_late: float) -> JSSPInstance:
    """Training distribution: disruption intensity itself is random per instance."""
    return add_disruptions(generate(n, m, rng), rng,
                           n_breakdowns=int(rng.integers(0, max_breakdowns + 1)),
                           frac_late_jobs=float(rng.uniform(0, max_late)))


COMMON = dict(n_jobs=10, n_machines=10, seed=0, encoder="hetero", hidden=64, n_layers=3,
              max_breakdowns=6, max_late=0.5, val_size=128, val_seed=12345, threads=0,
              device="cpu")
PPO_DEFAULTS = COMMON | dict(
    n_envs=32, iters=600, lr=3e-4, epochs=3, minibatch=256, gae_lambda=0.98,
    clip=0.2, ent_coef=0.005, vf_coef=0.5, max_grad_norm=0.5, val_every=20,
    critic_warmup=0, init="")
BC_DEFAULTS = COMMON | dict(n_train=600, cpsat_time=3.0, workers=4, epochs=30, lr=1e-3, batch=512)

EXIT_DEFAULTS = COMMON | dict(rounds=6, n_instances=256, n_samples=16, sim_batch=32, buffer=4,
                              epochs=4, lr=3e-4, batch=512, init="")


def _setup(cfg: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    if cfg["threads"]:
        torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["val_seed"])
    val = [sample_disrupted(cfg["n_jobs"], cfg["n_machines"], rng, cfg["max_breakdowns"],
                            cfg["max_late"]) for _ in range(cfg["val_size"])]
    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using the CPU", flush=True)
        device = "cpu"
    return OnlinePolicy(cfg["hidden"], cfg["n_layers"], cfg["encoder"]).to(device), val


def train_ppo(cfg: dict, out: Path) -> Path:
    cfg = PPO_DEFAULTS | cfg
    model, val = _setup(cfg, out)
    if cfg["init"]:
        model.load_state_dict(load_policy(cfg["init"]).state_dict())
        model.train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    rng = np.random.default_rng(cfg["seed"])
    B, T = cfg["n_envs"], cfg["n_jobs"] * cfg["n_machines"]
    best = float(run_online(model, val)[0].mean())
    save_policy(model, out / "best.pt")
    print(f"start | val Cmax {best:.2f}", flush=True)
    t0 = time.perf_counter()
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["iter", "env_steps", "time_s", "train_makespan", "val_makespan",
                      "policy_loss", "value_loss", "entropy"])
        log.writerow([0, 0, 0, "", best, "", "", ""])
        for it in range(1, cfg["iters"] + 1):
            for grp in opt.param_groups:  # linear decay to 10 %
                grp["lr"] = cfg["lr"] * (1 - 0.9 * (it - 1) / cfg["iters"])
            env = OnlineBatchEnv([sample_disrupted(cfg["n_jobs"], cfg["n_machines"], rng,
                                                   cfg["max_breakdowns"], cfg["max_late"])
                                  for _ in range(B)])
            recs, rews = [], []
            with torch.no_grad():
                while not env.done:
                    actions, rec = choose(model, env, sample=True)
                    recs.append(rec)
                    rews.append(torch.from_numpy(env.step(actions)).float())
            # GAE over real decisions only (gamma = 1): rewards collected during
            # forced moves are credited to the preceding decision.
            acc, last, next_v = torch.zeros(B), torch.zeros(B), torch.zeros(B)
            kept, advs, rets = [], [], []
            for rec, r in zip(reversed(recs), reversed(rews)):
                acc = acc + r
                if rec is None:
                    continue
                b, _, _, _, v = rec
                last[b] = acc[b] + next_v[b] - v + cfg["gae_lambda"] * last[b]
                next_v[b], acc[b] = v, 0.0
                kept.append(rec), advs.append(last[b].clone()), rets.append(last[b] + v)
            adv, ret = torch.cat(advs), torch.cat(rets)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            data = cat_obs([r[1] for r in kept])
            act, old = torch.cat([r[2] for r in kept]), torch.cat([r[3] for r in kept])

            stats = []
            for _ in range(cfg["epochs"]):
                for idx in torch.randperm(len(act)).split(cfg["minibatch"]):
                    logits, val_pred = model({k: x[idx] for k, x in data.items()})
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = (dist.log_prob(act[idx]) - old[idx]).exp()
                    a = adv[idx]
                    pl = -torch.min(ratio * a, ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * a).mean()
                    vl = F.mse_loss(val_pred, ret[idx])
                    ent = dist.entropy().mean()
                    loss = cfg["vf_coef"] * vl
                    if it > cfg["critic_warmup"]:
                        loss = loss + pl - cfg["ent_coef"] * ent
                    opt.zero_grad()
                    loss.backward()
                    if it <= cfg["critic_warmup"]:  # fit only the critic head first
                        for name, p in model.named_parameters():
                            if not name.startswith("critic"):
                                p.grad = None
                    nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
                    opt.step()
                    stats.append((pl.item(), vl.item(), ent.item()))
            val_mk = ""
            if it % cfg["val_every"] == 0 or it == cfg["iters"]:
                val_mk = float(run_online(model, val)[0].mean())
                if val_mk < best:
                    best = val_mk
                    save_policy(model, out / "best.pt")
                print(f"it {it:4d} | val Cmax {val_mk:.2f} (best {best:.2f}) | "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
            log.writerow([it, it * B * T, round(time.perf_counter() - t0, 1),
                          round(float(env.makespan().mean()), 2), val_mk,
                          *np.mean(stats, 0).round(5)])
            f.flush()
    save_policy(model, out / "last.pt")
    return out / "best.pt"


def expert_data(cfg: dict) -> tuple[dict, torch.Tensor]:
    """States and actions from CP-SAT re-planning; labels use only known information.

    At each state the expert dispatches the startable job whose operation comes
    first in the plan made at the latest disruption known at that time.
    """
    rng = np.random.default_rng(10_000 + cfg["seed"])
    obs, acts = [], []
    for _ in range(cfg["n_train"]):
        inst = sample_disrupted(cfg["n_jobs"], cfg["n_machines"], rng, cfg["max_breakdowns"],
                                cfg["max_late"])
        plans = solve_replan(inst, cfg["cpsat_time"], cfg["workers"])["plans"]
        env = OnlineBatchEnv([inst])
        while not env.done:
            plan = [p for t, p in plans if t <= env.t[0]][-1]
            k = np.minimum(env.next_k[0], env.m - 1)
            a = np.where(env.mask[0], plan[np.arange(env.n), k], np.inf).argmin()
            if env.mask[0].sum() > 1:  # forced moves carry no label information
                obs.append(to_torch(env.observe()))
                acts.append(int(a))
            env.step([a])
    return cat_obs(obs), torch.tensor(acts)


def train_bc(cfg: dict, out: Path) -> Path:
    cfg = BC_DEFAULTS | cfg
    model, val = _setup(cfg, out)
    t0 = time.perf_counter()
    cache = out.parent / (f"expert_{cfg['n_jobs']}x{cfg['n_machines']}_n{cfg['n_train']}"
                          f"_b{cfg['max_breakdowns']}_l{cfg['max_late']}_s{cfg['seed']}.pt")
    if cache.exists():
        data, act = torch.load(cache, weights_only=True)
    else:
        data, act = expert_data(cfg)
        torch.save((data, act), cache)
    print(f"expert data: {len(act)} states, {time.perf_counter() - t0:.0f}s", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    best = np.inf
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "time_s", "loss", "acc", "val_makespan"])
        for ep in range(1, cfg["epochs"] + 1):
            stats = []
            for idx in torch.randperm(len(act)).split(cfg["batch"]):
                logits, _ = model({k: x[idx] for k, x in data.items()})
                loss = F.cross_entropy(logits, act[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                stats.append((loss.item(), (logits.argmax(-1) == act[idx]).float().mean().item()))
            sched.step()
            mk = float(run_online(model, val)[0].mean())
            if mk < best:
                best = mk
                save_policy(model, out / "best.pt")
            loss, acc = np.mean(stats, 0)
            log.writerow([ep, round(time.perf_counter() - t0, 1), loss, acc, mk])
            f.flush()
            print(f"epoch {ep:2d} | loss {loss:.3f} | acc {acc:.3f} | val Cmax {mk:.2f} "
                  f"(best {best:.2f})", flush=True)
    return out / "best.pt"


def train_exit(cfg: dict, out: Path) -> Path:
    """Expert iteration: improve the policy from its own best plans (no solver).

    Each round, the current policy schedules fresh instances with
    :func:`run_search`; the executed decisions (best simulated makespan among
    ``n_samples`` plans, using known information only) become classification
    targets for the next policy. Started from a PPO policy, the whole pipeline
    learns from simulated makespans alone.
    """
    cfg = EXIT_DEFAULTS | cfg
    model, val = _setup(cfg, out)
    if cfg["init"]:
        model.load_state_dict(load_policy(cfg["init"]).state_dict())
    rng = np.random.default_rng(20_000 + cfg["seed"])
    best = float(run_online(model, val)[0].mean())
    save_policy(model, out / "best.pt")
    print(f"start | val Cmax {best:.2f}", flush=True)
    buffer: list[tuple[dict, torch.Tensor]] = []
    t0 = time.perf_counter()
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["round", "time_s", "search_makespan", "greedy_makespan", "loss",
                      "val_makespan"])
        log.writerow([0, 0, "", "", "", best])
        for rnd in range(1, cfg["rounds"] + 1):
            insts = [sample_disrupted(cfg["n_jobs"], cfg["n_machines"], rng,
                                      cfg["max_breakdowns"], cfg["max_late"])
                     for _ in range(cfg["n_instances"])]
            greedy = float(run_online(model, insts)[0].mean())
            found, obs, acts = [], [], []
            for i in range(0, len(insts), cfg["sim_batch"]):
                mk, _, o, a = run_search(model, insts[i:i + cfg["sim_batch"]],
                                         cfg["n_samples"], record=True)
                found.append(mk), obs.append(o), acts.append(a)
            buffer = (buffer + [(cat_obs(obs), torch.cat(acts))])[-cfg["buffer"]:]
            data, act = cat_obs([b[0] for b in buffer]), torch.cat([b[1] for b in buffer])
            opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
            for ep in range(cfg["epochs"]):
                for grp in opt.param_groups:
                    grp["lr"] = cfg["lr"] * (1 - ep / cfg["epochs"])
                losses = []
                for idx in torch.randperm(len(act)).split(cfg["batch"]):
                    loss = F.cross_entropy(model({k: x[idx] for k, x in data.items()})[0], act[idx])
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    losses.append(loss.item())
            mk = float(run_online(model, val)[0].mean())
            if mk < best:
                best = mk
                save_policy(model, out / "best.pt")
            search = float(np.concatenate(found).mean())
            log.writerow([rnd, round(time.perf_counter() - t0), search, greedy,
                          np.mean(losses), mk])
            f.flush()
            print(f"round {rnd} | train: greedy {greedy:.1f} -> search {search:.1f} | loss "
                  f"{np.mean(losses):.3f} | val Cmax {mk:.2f} (best {best:.2f}) | "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    save_policy(model, out / "last.pt")
    return out / "best.pt"
