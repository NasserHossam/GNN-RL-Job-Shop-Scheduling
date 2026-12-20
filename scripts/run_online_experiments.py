"""Run the 10x10 online training queue, two jobs at a time. Safe to re-run:
finished runs (marked by a DONE file) are skipped.

    python scripts/run_online_experiments.py --seeds 0
"""
import argparse
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def jobs_for(seed: int) -> list[tuple[str, list[str], str | None]]:
    """(run name, arguments, run that must finish first)"""
    s = f"_10x10_s{seed}"
    teacher = f"on-bc-hetero{s}"  # also creates the cached expert data
    jobs = [(teacher, ["bc", "--encoder", "hetero"], None),
            (f"on-ppo-hetero{s}", ["ppo", "--encoder", "hetero", "--iters", "300"], None),
            (f"on-bcppo-hetero{s}", ["ppo", "--encoder", "hetero", "--iters", "150", "--lr", "1e-4",
                                     "--critic_warmup", "10", "--init", f"runs/{teacher}/best.pt"],
             teacher),
            (f"on-ppo-mlp{s}", ["ppo", "--encoder", "mlp", "--iters", "300"], None)]
    jobs += [(f"on-bc-{e}{s}", ["bc", "--encoder", e], teacher) for e in ("mlp", "nojob", "nomach")]
    jobs += [(f"on-{new}{s}", ["exit", "--encoder", enc, "--init", f"runs/on-{old}{s}/best.pt"],
              f"on-{old}{s}") for new, enc, old in (("ppoexit-hetero", "hetero", "ppo-hetero"),
                                                    ("bcexit-hetero", "hetero", "bc-hetero"),
                                                    ("ppoexit-mlp", "mlp", "ppo-mlp"))]
    return [(name, args + ["--seed", str(seed)], need) for name, args, need in jobs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--quick", action="store_true", help="tiny settings, to test the pipeline")
    args = ap.parse_args()
    jobs = [j for s in args.seeds for j in jobs_for(s)]
    if args.quick:
        tiny = {"bc": ["--n_train", "4", "--epochs", "1", "--val_size", "8"],
                "ppo": ["--iters", "2", "--val_every", "1", "--val_size", "8"],
                "exit": ["--rounds", "1", "--n_instances", "4", "--n_samples", "2", "--epochs", "1",
                         "--val_size", "8"]}
        jobs = [(name, extra + tiny[extra[0]], need) for name, extra, need in jobs]
    finished = {name: threading.Event() for name, _, _ in jobs}
    ok = {}
    (ROOT / "logs").mkdir(exist_ok=True)

    def run(job):
        name, extra, need = job
        done = ROOT / "runs" / name / "DONE"
        try:
            if done.exists():
                ok[name] = True
                return
            if need:
                finished[need].wait()
                if not ok.get(need):
                    ok[name] = False
                    print(f"SKIPPED {name}: {need} failed", flush=True)
                    return
            t0 = time.time()
            with open(ROOT / "logs" / f"{name}.log", "w") as log:
                code = subprocess.run(
                    [sys.executable, "-u", "train_online.py", *extra, "--threads",
                     str(args.threads), "--device", args.device, "--out", f"runs/{name}"],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
            ok[name] = code == 0
            if ok[name]:
                done.touch()
            print(f"{'done' if ok[name] else 'FAILED'} {name} ({(time.time() - t0) / 60:.1f} min)",
                  flush=True)
        finally:
            finished[name].set()

    with ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(run, jobs))
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
