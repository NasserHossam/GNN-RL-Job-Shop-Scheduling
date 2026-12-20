"""Train an online scheduling policy (disruptions revealed as they happen).

    python train_online.py bc  --seed 0                          # imitate CP-SAT re-planning
    python train_online.py ppo --seed 0                          # PPO from scratch
    python train_online.py ppo --seed 0 --encoder mlp            # no message passing
    python train_online.py ppo --seed 0 --init runs/on-bc-hetero_10x10_s0/best.pt --out ...
    python train_online.py exit --seed 0 --init runs/on-ppo-hetero_10x10_s0/best.pt
                                                                 # learn from own best plans
Any key of PPO_DEFAULTS / BC_DEFAULTS / EXIT_DEFAULTS in jssp/online_rl.py can be overridden.
"""
import argparse
from pathlib import Path

from jssp.online_rl import (BC_DEFAULTS, EXIT_DEFAULTS, PPO_DEFAULTS, train_bc, train_exit,
                            train_ppo)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="algo", required=True)
    for algo, defaults in (("ppo", PPO_DEFAULTS), ("bc", BC_DEFAULTS),
                           ("exit", EXIT_DEFAULTS)):
        p = sub.add_parser(algo)
        p.add_argument("--out", type=Path)
        for key, val in defaults.items():
            p.add_argument(f"--{key}", type=type(val), default=val)
    cfg = vars(ap.parse_args())
    algo, out = cfg.pop("algo"), cfg.pop("out")
    out = out or Path("runs") / (f"on-{algo}-{cfg['encoder']}_{cfg['n_jobs']}x"
                                 f"{cfg['n_machines']}_s{cfg['seed']}")
    print(f"training -> {out}", flush=True)
    print("best checkpoint:", {"ppo": train_ppo, "bc": train_bc, "exit": train_exit}[algo](cfg, out))


if __name__ == "__main__":
    main()
