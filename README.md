# Graph Reinforcement Learning for (Dynamic) Job-Shop Scheduling

Graph neural network policies that run a job shop **online**: machines break down and jobs
arrive late, and the scheduler finds out only when it happens. Policies are trained by
reinforcement learning (PPO) or by imitating an optimiser, and compared with dispatching
rules, learned policies without a GNN, and an exact solver (OR-Tools CP-SAT) that re-plans at
every disruption.

**Headline:** on 50×20 shops, five times the number of jobs seen in training, the RL-trained GNN beats CP-SAT limited to 1 s per
re-plan by 4.3 ± 0.9 % (mean of five training seeds, 95 % CI over 10 instances). On small shops, or with more time, CP-SAT is better.

> Undergraduate project — *GNN + RL, Project 2: Self-Adaptive Graph RL for Dynamic Job-Shop Scheduling*.

<!-- RESULTS:START -->
## Main results: online scheduling with hidden disruptions

Policies were trained on 10×10 shops only, with **five training seeds** each; all other sizes are zero-shot.
*RL* = PPO from scratch, then self-improvement on its own best simulated plans; it never uses a solver.
*Imitation* = learned from CP-SAT re-planning. *Search* = at every disruption, simulate 16 plans with the
policy using known information only, and follow the best.

### 1. Large shops with little time to react

At 50×20 the RL-trained GNN gives better schedules than CP-SAT limited to 1 s per re-plan and matches CP-SAT at 5 s,
using about 0.2 s of computation per disruption. At 30×20 it only ties CP-SAT at 1 s, and with 15 s CP-SAT is better at both sizes.

![Quality vs computing time](figures/online_reaction_time.png)

Makespan of GNN + RL (no search) relative to each method, averaged over seeds, then paired over instances
(mean ± 95 % CI, negative = GNN + RL better):

| Compared with | 30×20 (15 instances) | 50×20 (10 instances) |
|---|---:|---:|
| CP-SAT, 1 s per re-plan | +0.9 ± 1.0 % | **−4.3 ± 0.9 %** |
| CP-SAT, 5 s per re-plan | +7.4 ± 1.4 % | +0.1 ± 1.3 % |
| CP-SAT, 15 s per re-plan | +9.4 ± 1.2 % | +4.1 ± 1.3 % |
| PPO without a GNN (MLP) | **−3.4 ± 0.8 %** | **−4.8 ± 0.7 %** |
| GNN trained by imitation | −0.3 ± 0.7 % | +0.3 ± 0.9 % |
| Best rule at 10×10 (FDD/MWKR) | **−8.8 ± 1.0 %** | **−8.4 ± 1.2 %** |

### 2. Sizes a solver handles easily

Mean gap to the **hindsight optimum** (%), which knows every arrival and breakdown in advance. Lower is better.
Learned methods: mean ± standard deviation over five training seeds.

| Method | 10×10, no disruption | 10×10 medium | 10×10 heavy † | 6×6 † | 15×15 † | 20×15 † |
|---|---:|---:|---:|---:|---:|---:|
| CP-SAT re-planning (10 s limit) | 0.00 | 2.99 | 2.55 | 2.33 | 2.00 | 1.43 |
| **GNN, imitation + search** ‡ | 4.98 ± 0.55 | 4.72 ± 0.24 | 4.81 ± 0.12 | 3.03 ± 0.11 | 8.14 ± 0.39 | 7.64 ± 0.23 |
| **GNN, RL + search** | 5.58 ± 0.09 | 5.40 ± 0.15 | 5.53 ± 0.21 | 3.71 ± 0.21 | 7.93 ± 0.40 | 7.01 ± 0.51 |
| MLP, RL + search | 6.00 ± 0.35 | 5.31 ± 0.20 | 5.71 ± 0.05 | 4.11 ± 0.34 | 8.88 ± 0.61 | 8.31 ± 0.57 |
| GNN, imitation | 8.80 ± 0.46 | 7.24 ± 0.09 | 7.53 ± 0.05 | 5.20 ± 0.28 | 10.62 ± 0.17 | 9.56 ± 0.46 |
| GNN, RL | 9.55 ± 0.35 | 8.02 ± 0.23 | 7.79 ± 0.23 | 5.42 ± 0.31 | 10.50 ± 0.40 | 10.02 ± 0.33 |
| MLP, imitation | 10.12 ± 0.28 | 8.45 ± 0.28 | 8.66 ± 0.37 | 7.29 ± 0.48 | 11.75 ± 0.41 | 10.99 ± 0.68 |
| MLP, RL | 10.39 ± 0.25 | 8.37 ± 0.39 | 8.30 ± 0.23 | 6.49 ± 0.35 | 12.49 ± 0.20 | 11.96 ± 0.85 |
| Untrained GNN + search (control) | 20.58 | 17.95 | 16.19 | 8.10 | 23.95 | 26.57 |
| Best dispatching rule (FDD/MWKR) | 16.24 | 13.97 | 13.84 | 9.21 | 18.35 | 17.43 |

† Not seen in training. Medium: 30 % late jobs and 3 breakdowns (2 for 6×6, 5 for 15×15 and 20×15).
Heavy: 50 % late jobs, 10 breakdowns (training used at most 6). 100 test instances per column, 30 for
15×15 and 20×15. At those two sizes the optimum was proven for only 19/30 and 4/30 instances (10 s
limit), so the best known schedule is used and true gaps may be larger, by about 3 and 7 points at most on average.
‡ Also self-improved, starting from the imitation policy.

![Gaps per scenario](figures/online_gaps.png)

### What the results show

Paired differences over test instances (seeds averaged first), gap points, 95 % CI:

* **Learned policies clearly beat dispatching rules** in every scenario, including unseen sizes.
* **RL without a solver comes close to imitating the solver.** Acting greedily it is worse on 10×10 (medium: 0.8 ± 0.5)
  and within noise at 6×6, 15×15 and 20×15. With search, imitation is ahead on 10×10 and 6×6 (about 0.7 ± 0.3)
  and RL is ahead on 20×15 (0.6 ± 0.5).
* **Planning at decision time is the largest improvement** (10×10 medium: 2.6 ± 0.4), and it needs a trained
  policy: the same search with an untrained network is worse than the best rule at every size except 6×6.
* **The graph matters more as shops grow.** With search, GNN and MLP are equal on 10×10 medium (0.1 ± 0.3), but the
  GNN is 0.9 ± 0.5 better at 15×15 and 1.3 ± 0.4 at 20×15.
* **Self-improvement training did not help measurably on the test set.** Compared with plain PPO, all six differences
  are within noise (10×10 medium: 0.0 ± 0.2). PPO fine-tuning of the imitation policy gave no gain either.
* **Up to 20×15, CP-SAT re-planning is better than every learned policy**, with about 0.06 s per re-plan at 10×10
  and 3.8 s at 20×15. The learned policy is useful only for larger shops with tight time limits.

**Ablation of the graph** (imitation, no search, 10×10 medium): full 7.24, without job links 7.87, without machine
links 8.20, without any links 8.45. All three are worse than the full model (by 0.6 ± 0.5, 1.0 ± 0.5 and 1.2 ± 0.5).

**Caveats.** The large-shop test has only 10–15 instances per size; its CP-SAT runs used 4 threads on one laptop,
and a faster machine would shift the crossover. Times per re-plan come from that laptop (seed 0); seeds 1–4 were
trained and scored on Kaggle GPUs, seed 0 on the laptop CPU. The large-shop search result uses one seed.
Gaps in the large-shop figure are relative to a simple lower bound and overstate the distance to the optimum.
The confidence intervals cover variation between test instances; the ± in the table covers variation between seeds.

**Letting machines wait matters.** A first version used non-delay dispatching, where a free machine must start
any waiting job. GNN + PPO (no self-improvement, seed 0) then reached a validation makespan of 998.7, against 965.9 once machines could be
reserved for a job about to arrive.

![Example schedules](figures/online_gantt.png)

## Earlier study: offline 6×6 scheduling (disruptions known in advance)

100 held-out random instances (test seed 2024). CP-SAT proved all 100 optimal (10 s limit),
so the gap is to the **true optimum**. Mean makespan; lower is better. Times are on a laptop CPU.

| Method | Makespan | Gap to optimal | Time / instance |
|---|---:|---:|---:|
| CP-SAT (exact) | 502.3 | 0.00 % | 0.03 s |
| BC + PPO fine-tune, best-of-32 sampling | 519.8 | 3.47 % | 0.16 s |
| GNN + PPO, best-of-32 sampling | 524.4 | 4.35 % | 0.16 s |
| MLP + PPO (no GNN), best-of-32 sampling | 531.1 | 5.68 % | 0.20 s |
| Random dispatching, best-of-32 (control) | 547.6 | 9.01 % | not timed |
| **BC + PPO fine-tune, greedy** | **556.2** | **10.66 %** | < 0.01 s |
| GNN behaviour cloning (no RL), greedy | 559.8 | 11.35 % | < 0.01 s |
| **GNN + PPO, greedy** | **562.0** | **11.85 %** | < 0.01 s |
| Best dispatching rule (FDD/MWKR) | 567.9 | 12.94 % | < 0.01 s |
| MLP + PPO (no GNN), greedy | 575.1 | 14.42 % | < 0.01 s |
| FIFO / MOPNR / MWKR | 579.9 / 584.3 / 593.7 | 15.4 / 16.2 / 18.1 % | < 0.01 s |
| Random dispatching | 660.2 | 31.49 % | < 0.01 s |

**How to read this.** One training seed per method, so differences between training runs are not
captured yet. Paired over the 100 test instances (95 % CI, greedy decoding, gap points):

* GNN + PPO beats MLP + PPO by 2.6 ± 1.3, so message passing helps in this run.
* BC + PPO beats the best rule by 2.3 ± 1.7. GNN + PPO alone does **not** clearly beat it (1.1 ± 1.5).
* BC + PPO vs BC (0.7 ± 1.8) and vs GNN + PPO (1.2 ± 1.7) are within noise.
* At 6×6, CP-SAT is both optimal and faster than best-of-32 sampling, so the learned policy has no
  practical advantage at this size.

**Disruptions unseen in training** (3 breakdowns, 30 % late jobs; gap to the CP-SAT optimum):

| Method | Greedy / single pass | Best-of-32 |
|---|---:|---:|
| BC + PPO | 8.78 % | 3.08 % |
| FDD/MWKR | 9.63 % | – |
| GNN + PPO | 10.80 % | 4.69 % |
| GNN behaviour cloning | 11.46 % | 2.95 % |
| MLP + PPO | 14.41 % | 5.49 % |
| Random dispatching | 21.92 % | 6.01 % |

All breakdowns and release times are known before scheduling starts in this study.

On ft06 (optimum 55) the greedy GNN policies reach 60 (BC, BC + PPO) and 68 (PPO), against 62 for FDD/MWKR.

![Gantt chart on ft06](figures/gantt_ft06.png)
![Learning curves](figures/curves_6x6_prelim.png)

*BC + PPO starts from the behaviour-cloning checkpoint, whose CP-SAT expert data (400 instances)
and supervised training are not counted on the x-axis.*
<!-- RESULTS:END -->

## Online problem formulation (main study)

| Element | Definition |
|---|---|
| **Information** | At time *t* the policy sees only jobs that have arrived and breakdowns that have started (repair time known on failure). A test checks that worlds differing only in the future give identical observations. |
| **Graph** | Residual problem: unfinished operations of arrived jobs + machine nodes. Links: job predecessor, job successor, operation ↔ machine. |
| **Features** | 12 per operation (remaining work, earliest start, waiting time, criticality, state of its machine, …), 7 per machine (availability, failure, load, queue, reservation). The MLP baseline gets the same operation and machine features. |
| **Action** | When a machine is free and a job is waiting, pick the job it processes next. A job still running elsewhere may be picked if it arrives before any candidate could finish (Giffler–Thompson conflict set); the machine is then reserved. |
| **Breakdowns** | The running operation pauses and resumes after the repair. |
| **Reward** | Decrease of a makespan lower bound computed from known information; sums to `(LB_0 − makespan) / scale`. |
| **Simplifications** | Repair times are known at failure, reservations are not cancelled, processing times are exact, instances are synthetic. |

## Offline problem formulation (6×6 study)

| Element | Definition |
|---|---|
| **Instance** | `n` jobs × `m` machines. Each job visits every machine once in a fixed order; `proc[j,k]` and `mach[j,k]` give the time and machine of its k-th operation. Optional release times (late jobs) and machine breakdown windows. |
| **Graph** | Nodes = operations (`n·m`). Conjunctive edges link consecutive operations of a job (static). Disjunctive edges link consecutive *scheduled* operations on each machine, so the graph is **dynamic**: it changes every step. Undirected, with self loops. |
| **Node features** | makespan lower bound `LB / scale`, scheduled flag, `proc / max_proc`, is-candidate flag, load already committed on the operation's machine. |
| **Action** | choose a job → its next unscheduled operation is scheduled. |
| **Transition** | *Left-shift insertion*: the operation starts at the earliest time that respects its job predecessor and release time and fits into an idle gap of its machine (between operations or around breakdowns). |
| **Feasibility** | Finished jobs are masked out (logit = −∞), so precedence, machine capacity, release times and breakdowns can never be violated; `validate_schedule` checks every produced schedule. |
| **Reward** | `r_t = (max LB_{t-1} − max LB_t) / scale` (Zhang et al., 2020). With γ = 1 the return equals `(LB_0 − makespan) / scale`, i.e. minimising makespan, with dense feedback. |
| **Episode** | exactly `n·m` steps; ends when all operations are scheduled. |
| **Environment type** | synthetic simulator (random Taillard-style instances, U[1,99] times) plus loaders for public benchmark files. |

## Methods (offline study)

| Method | GNN | RL | Where |
|---|:-:|:-:|---|
| Dispatching rules: SPT, LPT, MWKR, MOPNR, FIFO, EST, FDD/MWKR, random | – | – | `jssp/baselines.py` |
| OR-Tools CP-SAT (exact, time-limited) — reference for the optimality gap | – | – | `jssp/baselines.py` |
| **GNN + PPO (proposed)** — GIN encoder, masked actor-critic | ✓ | ✓ | `jssp/models.py`, `jssp/ppo.py` |
| MLP + PPO — same agent, message passing removed | – | ✓ | `--encoder mlp` |
| GNN behaviour cloning of CP-SAT schedules | ✓ | – | `jssp/imitation.py` |
| BC + PPO — PPO fine-tuning from the behaviour-cloning checkpoint | ✓ | ✓ | `train.py --init` |
| Ablation: GAT encoder instead of GIN (implemented, not trained yet) | ✓ | ✓ | `--encoder gat` |

Every method schedules through the same environment (same left-shift insertion), so differences
come only from *which* operation is dispatched next.

## Repository layout

```
jssp/
  instance.py     instances: random generator, benchmark loader, disruptions, ft06
  env.py          disjunctive-graph environment, feasibility validator, Gymnasium wrapper
  baselines.py    dispatching rules + CP-SAT solver
  models.py       GIN / GAT / MLP actor-critic with action masking
  ppo.py          PPO training loop and policy rollout (greedy / best-of-K sampling)
  imitation.py    behaviour-cloning baseline
  online.py       online simulator, rules, CP-SAT re-planning, hindsight optimum, validator
  online_rl.py    heterogeneous GNN policy, policy-guided search, PPO / imitation / self-improvement training
configs/          hyperparameters (YAML)
scripts/          plots (learning curves, Gantt charts), benchmark download
tests/            feasibility, reward, masking and solver tests
train.py          train a PPO agent
train_bc.py       train the behaviour-cloning baseline
evaluate.py       compare offline methods; writes per-instance CSV and summary tables
train_online.py   train one online policy
evaluate_online.py  compare online methods on six scenarios
evaluate_large.py   30×20 and 50×20 shops against time-limited CP-SAT
```

## Installation

Python 3.10+ (developed with 3.12, CPU-only PyTorch).

```bash
pip install -r requirements.txt
python -m pytest -q tests
```

## Reproducing the experiments

**Online study** (about 2.5 h of training per seed on a 4-core laptop CPU; the evaluations take several hours
because of the solver runs):

```bash
python scripts/run_online_experiments.py --seeds 0 1 2 3 4
python evaluate_online.py --models "runs/on-*_10x10_s*/best.pt" --search "runs/on-*exit-*_10x10_s*/best.pt"
python evaluate_large.py --models runs/on-{ppoexit-hetero,bcexit-hetero,ppo-hetero,bc-hetero,ppo-mlp,bc-mlp}_10x10_s{0,1,2,3,4}/best.pt
python scripts/summarize_seeds.py   # mean ± std over seeds and paired differences
python scripts/plot_online.py
```

Seeds can also be trained on Kaggle GPUs: `scripts/kaggle/build_kernels.py` builds the notebooks and
`scripts/kaggle/merge_output.py` merges their results.

**Offline 6×6 study:**

```bash
# 1. train the proposed model and the no-GNN baseline over 5 seeds
for s in 0 1 2 3 4; do
  python train.py --config configs/gin_6x6.yaml --seed $s
  python train.py --config configs/gin_6x6.yaml --seed $s --encoder mlp
  python train_bc.py --n_jobs 6 --n_machines 6 --seed $s
  python train.py --config configs/gin_6x6.yaml --seed $s --init runs/bc-gin_6x6_s$s/best.pt \
      --lr 0.0001 --ent_coef 0.005 --iters 600 --out runs/bcppo-gin_6x6_s$s
done

# 2. evaluate on 100 held-out instances (test seed 2024, unseen in training/validation)
python evaluate.py --n_jobs 6 --n_machines 6 --samples 32 \
    --models "runs/gin_6x6_s*/best.pt" "runs/mlp_6x6_s*/best.pt" "runs/bc-gin_6x6_s*/best.pt" \
             "runs/bcppo-gin_6x6_s*/best.pt"

# 3. robustness: machine breakdowns + late job arrivals the model never saw in training
python evaluate.py --n_jobs 6 --n_machines 6 --breakdowns 3 --late_frac 0.3 --samples 32 \
    --models "runs/*_6x6_s*/best.pt"

# 4. figures
python scripts/plot_curves.py runs/gin_6x6_s* runs/mlp_6x6_s* --out figures/curves_6x6.png
python scripts/plot_gantt.py --model runs/gin_6x6_s0/best.pt --out figures/gantt_ft06.png
```

**Data splits.** Training instances are drawn on the fly from an RNG seeded by the run seed;
validation uses a fixed set (seed 12345) for checkpoint selection; the test set
(seed 2024) is used only by `evaluate.py`.

**Public benchmarks.** `python scripts/download_benchmarks.py --all-taillard` fetches the
Taillard instances from [JSPLIB](https://github.com/tamy0612/JSPLIB) into `data/raw/`
(not committed); then `python evaluate.py --instances data/raw/ta0*.txt --models ...`.

## References

* Giffler, B., & Thompson, G. L. (1960). *Algorithms for solving production-scheduling problems.* Operations Research, 8(4).
* Zhang, C., Song, W., Cao, Z., Zhang, J., Tan, P. S., & Xu, C. (2020). *Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning.* NeurIPS.
* Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms.* arXiv:1707.06347.
* Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). *How Powerful are Graph Neural Networks?* ICLR.
* Veličković, P., et al. (2018). *Graph Attention Networks.* ICLR.
* Taillard, E. (1993). *Benchmarks for basic scheduling problems.* European Journal of Operational Research, 64(2).
* Fisher, H., & Thompson, G. L. (1963). *Probabilistic learning combinations of local job-shop scheduling rules.* Industrial Scheduling.

## Attribution

All code in this repository was written for this project (with AI assistance from Claude).
It uses PyTorch, Gymnasium, OR-Tools, NumPy, pandas and matplotlib. The problem formulation
(disjunctive-graph state, LB-based reward) follows Zhang et al. (2020); the implementation is independent.
