"""Build private Kaggle script kernels that train and evaluate extra seeds.

    python scripts/kaggle/build_kernels.py --user <kaggle-username> --groups 1,2 3,4
    kaggle kernels push -p kaggle_build/seeds-1-2

Each kernel unpacks the project (embedded as a zip), installs OR-Tools if
needed, picks CPU or GPU by timing a short training run, trains its seeds,
evaluates them (solver results are shipped in, not recomputed) and leaves
everything in /kaggle/working/output.zip. Merge it back with
``scripts/kaggle/merge_output.py``.
"""
import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INCLUDE = ["jssp/*.py", "scripts/*.py", "train_online.py", "evaluate_online.py",
           "evaluate_large.py", "requirements.txt", "results/online/references/*.json",
           "results/online/large.csv"]

RUNNER = r'''
import base64, glob, io, os, shutil, subprocess, sys, time, traceback, zipfile

SEEDS = __SEEDS__
W = os.environ.get("KAGGLE_WORKING", "/kaggle/working")
QUICK = os.environ.get("JSSP_QUICK") == "1"  # local rehearsal
P = os.path.join(W, "project")
zipfile.ZipFile(io.BytesIO(base64.b64decode(PROJECT))).extractall(P)
os.chdir(P)
os.makedirs("logs", exist_ok=True)


def sh(*args):
    print("$", " ".join(args), flush=True)
    subprocess.run(list(args), check=True)


py = sys.executable
try:
    try:
        import ortools  # noqa: F401
    except ImportError:
        sh(py, "-m", "pip", "install", "-q", "ortools")
    import torch
    cpus = os.cpu_count() or 2
    threads = str(max(1, cpus // 2))
    print(f"cpus={cpus} cuda={torch.cuda.is_available()}", flush=True)
    # pick the faster device for this machine with a short PPO run
    timing = {}
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        t0 = time.time()
        sh(py, "train_online.py", "ppo", "--iters", "4", "--val_every", "100", "--val_size", "8",
           "--threads", threads, "--device", dev, "--out", f"runs/bench_{dev}")
        timing[dev] = time.time() - t0
        shutil.rmtree(f"runs/bench_{dev}")
    device = min(timing, key=timing.get)
    print("device timing (s):", timing, "-> using", device, flush=True)

    sh(py, "-u", "scripts/run_online_experiments.py", "--seeds", *map(str, SEEDS),
       "--parallel", "2", "--threads", threads, "--device", device, *(["--quick"] if QUICK else []))
    for s in SEEDS:
        sh(py, "-u", "evaluate_large.py", "--samples", "0", "--models",
           *[f"runs/on-{m}_10x10_s{s}/best.pt" for m in
             ("ppoexit-hetero", "bcexit-hetero", "ppo-hetero", "bc-hetero", "ppo-mlp", "bc-mlp")])
    pats = [f"runs/on-*_10x10_s{s}/best.pt" for s in SEEDS]
    search = [f"runs/on-{m}_10x10_s{s}/best.pt" for s in SEEDS for m in ("ppoexit-hetero", "ppoexit-mlp")]
    sh(py, "-u", "evaluate_online.py", "--models", *pats, "--search", *search,
       "--out", "results/online", *(["--samples", "2"] if QUICK else []))
    print("ALL DONE", flush=True)
except Exception:
    traceback.print_exc()
    print("FAILED - packing partial results", flush=True)
finally:
    with zipfile.ZipFile(os.path.join(W, "output.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for path in glob.glob("runs/**/*", recursive=True) + glob.glob("results/**/*", recursive=True) \
                + glob.glob("logs/*"):
            if os.path.isfile(path) and not os.path.basename(path).startswith("expert_"):
                z.write(path)
    os.chdir(W)
    shutil.rmtree(P, ignore_errors=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--groups", nargs="+", default=["1,2", "3,4"])
    ap.add_argument("--out", type=Path, default=ROOT / "kaggle_build")
    args = ap.parse_args()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for pat in INCLUDE:
            for f in sorted(ROOT.glob(pat)):
                z.write(f, f.relative_to(ROOT).as_posix())
    payload = base64.b64encode(buf.getvalue()).decode()
    for group in args.groups:
        seeds = [int(s) for s in group.split(",")]
        slug = "jssp-gnn-rl-seeds-" + "-".join(map(str, seeds))
        d = args.out / slug
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.py").write_text(f'PROJECT = "{payload}"\n' + RUNNER.replace("__SEEDS__", str(seeds)))
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{args.user}/{slug}", "title": slug, "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": True, "dataset_sources": [],
            "competition_sources": [], "kernel_sources": []}, indent=2))
        print(f"built {d} ({len(payload) / 1e6:.2f} MB embedded)")


if __name__ == "__main__":
    main()
