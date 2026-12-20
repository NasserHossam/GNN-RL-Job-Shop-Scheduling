#!/usr/bin/env bash
# Train seeds 1-4, then evaluate all seeds. Safe to re-run: finished training runs and
# cached solver / search results are skipped.
set -e
cd "$(dirname "$0")/.."
python -u scripts/run_online_experiments.py --seeds 1 2 3 4
python -u evaluate_online.py --models "runs/on-*_10x10_s*/best.pt" \
    --search runs/on-bcexit-hetero_10x10_s0/best.pt "runs/on-ppoexit-hetero_10x10_s*/best.pt" \
             "runs/on-ppoexit-mlp_10x10_s*/best.pt"
for s in 1 2 3 4; do
  python -u evaluate_large.py --samples 0 --models \
      runs/on-{ppoexit-hetero,bcexit-hetero,ppo-hetero,bc-hetero,ppo-mlp,bc-mlp}_10x10_s$s/best.pt
done
echo ALL DONE
