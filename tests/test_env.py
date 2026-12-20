import numpy as np
import pytest
import torch

from jssp import FT06, FT06_OPT, JSSPEnv, add_disruptions, generate, validate_schedule
from jssp.baselines import RULES, solve_rule
from jssp.env import N_FEATURES
from jssp.models import ActorCritic
from jssp.ppo import run_policy


def random_rollout(inst, seed=0):
    env = JSSPEnv(inst)
    rng = np.random.default_rng(seed)
    ret = 0.0
    while not env.done:
        assert env.mask.any()
        ret += env.step(int(rng.choice(np.flatnonzero(env.mask))))[1]
    return env, ret


@pytest.mark.parametrize("seed", range(20))
def test_random_schedules_are_feasible(seed):
    rng = np.random.default_rng(seed)
    inst = generate(int(rng.integers(2, 9)), int(rng.integers(2, 9)), rng)
    if seed % 2:
        inst = add_disruptions(inst, rng, n_breakdowns=3, frac_late_jobs=0.3)
    env, ret = random_rollout(inst, seed)
    mk = validate_schedule(inst, env.start)
    assert mk == env.makespan()
    if not inst.is_dynamic:
        # telescoping reward: return == (initial LB - makespan) / scale
        lb0 = (inst.release[:, None] + np.cumsum(inst.proc, axis=1)).max()
        assert ret == pytest.approx((lb0 - mk) / env.scale)


def test_infeasible_action_rejected():
    env = JSSPEnv(FT06)
    for _ in range(FT06.n_machines):
        env.step(0)
    assert not env.mask[0]
    with pytest.raises(ValueError):
        env.step(0)


def test_disjunctive_edges_form_machine_chains():
    env, _ = random_rollout(FT06, 3)
    deg_disj = env.adj.sum(1) - env._adj0.sum(1)
    # each machine chain of 6 ops has 5 edges -> total degree 2*5*6 machines
    assert deg_disj.sum() == 2 * 5 * FT06.n_machines


@pytest.mark.parametrize("rule", RULES)
def test_rules_feasible(rule):
    mk, start = solve_rule(FT06, rule)
    assert validate_schedule(FT06, start) == mk >= FT06_OPT


def test_cpsat_ft06_optimum():
    pytest.importorskip("ortools")
    from jssp.baselines import solve_cpsat
    res = solve_cpsat(FT06, time_limit=30)
    assert res["optimal"] and res["makespan"] == FT06_OPT
    assert validate_schedule(FT06, res["start"]) == FT06_OPT


@pytest.mark.parametrize("encoder", ["gin", "gat", "mlp"])
def test_policy_masks_and_rolls_out(encoder):
    torch.manual_seed(0)
    model = ActorCritic(N_FEATURES, 16, 2, encoder)
    rng = np.random.default_rng(0)
    insts = [generate(4, 3, rng) for _ in range(3)]
    for greedy in (True, False):
        res = run_policy(model, insts, greedy=greedy, n_samples=4)
        for inst, mk, st in zip(insts, res["makespan"], res["start"]):
            assert validate_schedule(inst, st) == mk
