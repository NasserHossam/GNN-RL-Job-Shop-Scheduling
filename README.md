# Graph Reinforcement Learning for (Dynamic) Job-Shop Scheduling

Graph neural network policies that run a job shop **online**: machines break down and jobs
arrive late, and the scheduler finds out only when it happens. Policies are trained by
reinforcement learning (PPO) or by imitating an optimiser, and compared with dispatching
rules, learned policies without a GNN, and an exact solver (OR-Tools CP-SAT) that re-plans at
every disruption.

**Headline:** on 50×20 shops, five times the number of jobs seen in training, the RL-trained GNN beats CP-SAT limited to 1 s per
re-plan by 4.3 ± 0.9 % (mean of five training seeds, 95 % CI over 10 instances). On small shops, or with more time, CP-SAT is better.
On the public Taillard benchmarks the same policies, without retraining, beat the best dispatching rule on all 80 instances.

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

### Public benchmark: Taillard (ta01–ta80)

The policies trained on random 10×10 shops, run on the 80 Taillard instances with no retraining. These are
static (no breakdowns or late jobs). Gap to the best known makespan in
[JSPLIB](https://github.com/tamy0612/JSPLIB) (%, lower is better); learned methods are means over five seeds.
JSPLIB lists no value for ta71–ta80 (100×20), so those use a simple lower bound, which can only overstate
the gap. Search here samples 8 plans. CP-SAT gets 10 s per instance on 4 threads.

| Method | 15×15 | 20×15 | 20×20 | 30×15 | 30×20 | 50×15 | 50×20 | 100×20 | All 80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CP-SAT, 10 s | 0.7 | 3.2 | 4.0 | 6.1 | 9.7 | 7.5 | 9.8 | 6.7 | 6.0 |
| GNN, RL + search | 10.8 | 12.6 | 11.5 | 13.6 | 15.6 | 8.6 | 9.4 | 3.3 | 10.7 |
| GNN, imitation + search | 11.1 | 12.9 | 14.3 | 13.5 | 16.9 | 7.8 | 9.7 | 3.6 | 11.2 |
| GNN, imitation | 13.5 | 14.0 | 15.3 | 14.4 | 17.4 | 7.5 | 10.2 | 4.2 | 12.1 |
| GNN, RL | 13.4 | 14.8 | 13.8 | 16.3 | 18.3 | 10.1 | 11.2 | 4.5 | 12.8 |
| GNN, PPO only | 13.8 | 15.7 | 14.1 | 16.8 | 17.9 | 10.6 | 11.0 | 4.5 | 13.1 |
| MLP, imitation | 13.7 | 15.7 | 15.7 | 18.6 | 20.5 | 12.2 | 15.8 | 8.6 | 15.1 |
| MLP, RL | 15.2 | 17.8 | 17.7 | 19.6 | 22.2 | 13.9 | 16.5 | 9.6 | 16.6 |
| FDD/MWKR | 21.4 | 24.4 | 21.7 | 26.0 | 28.6 | 18.1 | 20.8 | 10.6 | 21.4 |
| MWKR | 24.4 | 26.5 | 24.6 | 28.6 | 30.5 | 20.8 | 21.9 | 10.7 | 23.5 |

* The GNN beats the best rule on all 80 instances (RL, single pass: 8.6 ± 0.7 gap points, 95 % CI).
* The graph matters much more here than on the project's own test sets: GNN over MLP is 3.8 ± 0.4 points
  for RL and 3.0 ± 0.6 for imitation, and larger on the larger shops.
* CP-SAT is far better on small instances. From 50×20 up the searched policies match or beat its 10 s
  result; on 100×20 even a single pass does, taking about 6 s on a laptop CPU (i5-13420H) (search: about 40 s, so it is
  not a like-for-like time budget).
* Self-improvement made no measurable difference (RL against PPO only: 0.25 ± 0.27 points).

Reproduce with `python scripts/download_benchmarks.py --all-taillard` then `python evaluate_taillard.py`.

### Recovery after a single breakdown

100 new 10×10 shops, each run with and without one breakdown (random machine, start in the first half of
the makespan lower bound, repair 20–100 time units, mean 56). *Delay* is how much later the shop finishes;
*absorbed* is the share of shops that finish no later at all; *recovery* is the time after the repair until
the shop has completed as many operations as it would have without the breakdown. Learned methods are
means over five seeds. Reproduce with `python evaluate_recovery.py`.

| Method | Makespan, no breakdown | Makespan, breakdown | Delay | Absorbed | Recovery |
|---|---:|---:|---:|---:|---:|
| CP-SAT re-planning | 812 | 826 | 14.4 | 36 % | 77.7 |
| Imitation + search (GNN) | 853 | 860 | 6.4 | 46 % | 64.9 |
| RL + search (GNN) | 860 | 869 | 9.1 | 45 % | 59.4 |
| Imitation, greedy (GNN) | 883 | 892 | 8.7 | 60 % | 55.5 |
| RL, greedy (GNN) | 893 | 901 | 8.2 | 61 % | 54.1 |
| RL, greedy (MLP) | 897 | 904 | 7.4 | 61 % | 53.4 |
| FDD/MWKR | 943 | 947 | 4.0 | 74 % | 64.8 |
| MWKR | 982 | 983 | 0.4 | 78 % | 55.2 |

A small delay does not mean a good schedule. The dispatching rules lose the least to a breakdown because
their schedules are long and have idle time that soaks it up. CP-SAT re-planning loses the most, because its
schedules are tight, but it still finishes first with the breakdown. The graph gives no visible recovery
advantage over the MLP.

## Earlier study: offline 6×6 scheduling (disruptions known in advance)

100 held-out random instances (test seed 2024). CP-SAT proved all 100 optimal (10 s limit),
so the gap is to the **true optimum**. Mean makespan; lower is better. Times are on a laptop CPU.

Learned methods are means over **five training seeds** (± is the standard deviation across seeds).

| Method | Makespan | Gap to optimal | Time / instance |
|---|---:|---:|---:|
| CP-SAT (exact) | 502.3 | 0.00 % | 0.03 s |
| BC + PPO fine-tune, best-of-32 sampling | 519.8 ± 1.2 | 3.43 ± 0.22 % | 0.17 s |
| GNN behaviour cloning, best-of-32 | 523.1 ± 1.1 | 4.06 ± 0.22 % | 0.17 s |
| GNN + PPO, best-of-32 | 527.5 ± 2.3 | 4.98 ± 0.45 % | 0.17 s |
| MLP + PPO (no GNN), best-of-32 | 528.7 ± 1.7 | 5.16 ± 0.36 % | 0.16 s |
| Random dispatching, best-of-32 (control) | 547.6 | 9.01 % | not timed |
| **BC + PPO fine-tune, greedy** | **557.2 ± 4.3** | **10.90 ± 0.87 %** | 0.01 s |
| GNN behaviour cloning, greedy | 566.5 ± 5.2 | 12.68 ± 1.02 % | 0.01 s |
| Best dispatching rule (FDD/MWKR) | 567.9 | 12.94 % | < 0.01 s |
| **GNN + PPO, greedy** | **569.5 ± 5.2** | **13.37 ± 1.06 %** | 0.01 s |
| MLP + PPO (no GNN), greedy | 578.9 ± 3.9 | 15.17 ± 0.71 % | < 0.01 s |
| FIFO / MOPNR / MWKR | 579.9 / 584.3 / 593.7 | 15.4 / 16.2 / 18.1 % | < 0.01 s |
| Random dispatching | 660.2 | 31.49 % | < 0.01 s |

**How to read this.** Differences below are in gap points, greedy decoding unless stated.

* BC + PPO beats the best rule by 2.0 points, in all five seeds.
* GNN + PPO alone does **not** beat the best rule (0.4 points worse; better in 2 of 5 seeds).
* GNN + PPO beats MLP + PPO by 1.8 points, in all five seeds, so message passing helps greedy decisions.
  With best-of-32 sampling the two are about equal (0.2 points).
* The PPO fine-tune improves on behaviour cloning by 1.8 points, in all five seeds.
* At 6×6, CP-SAT is both optimal and faster than best-of-32 sampling, so the learned policy has no
  practical advantage at this size.

**Disruptions unseen in training** (3 breakdowns, 30 % late jobs; gap to the CP-SAT optimum):

| Method | Greedy / single pass | Best-of-32 |
|---|---:|---:|
| BC + PPO | 9.38 ± 0.60 % | 3.10 ± 0.37 % |
| FDD/MWKR | 9.63 % | – |
| GNN + PPO | 10.25 ± 0.68 % | 4.34 ± 0.21 % |
| GNN behaviour cloning | 12.18 ± 0.70 % | 3.24 ± 0.29 % |
| MLP + PPO | 14.70 ± 0.64 % | 5.56 ± 0.78 % |
| Random dispatching | 21.92 % | 6.01 % |

All breakdowns and release times are known before scheduling starts in this study.

On ft06 (optimum 55) the greedy GNN policies reach 60 (BC, BC + PPO) and 68 (PPO), against 62 for FDD/MWKR.

![Gantt chart on ft06](figures/gantt_ft06.png)
![Learning curves](figures/curves_6x6.png)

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
evaluate_taillard.py   run the online policies on the Taillard instances
evaluate_recovery.py   measure recovery after a single breakdown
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
python evaluate.py --n_jobs 6 --n_machines 6 --samples 32 --out results/offline_6x6 \
    --models "runs/gin_6x6_s*/best.pt" "runs/mlp_6x6_s*/best.pt" "runs/bc-gin_6x6_s*/best.pt" \
             "runs/bcppo-gin_6x6_s*/best.pt"

# 3. robustness: machine breakdowns + late job arrivals the model never saw in training
python evaluate.py --n_jobs 6 --n_machines 6 --breakdowns 3 --late_frac 0.3 --samples 32 \
    --models "runs/*_6x6_s*/best.pt" --out results/offline_6x6

# 4. figures
python scripts/plot_curves.py runs/gin_6x6_s* runs/mlp_6x6_s* --out figures/curves_6x6.png
python scripts/plot_gantt.py --model runs/gin_6x6_s0/best.pt --out figures/gantt_ft06.png
```

**Data splits.** Training instances are drawn on the fly from an RNG seeded by the run seed;
validation uses a fixed set (seed 12345) for checkpoint selection; the test set
(seed 2024) is used only by `evaluate.py`.

**Public benchmarks.** `python scripts/download_benchmarks.py --all-taillard` fetches the
Taillard instances from [JSPLIB](https://github.com/tamy0612/JSPLIB) into `data/raw/`
(not committed); then `python evaluate_taillard.py`.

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
