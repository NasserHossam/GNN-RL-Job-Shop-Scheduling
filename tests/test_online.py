import numpy as np
import pytest

from jssp import FT06, FT06_OPT, JSSPInstance, add_disruptions, generate
from jssp.online import (ONLINE_RULES, OnlineBatchEnv, online_rule, solve_clairvoyant,
                         solve_replan, validate_online)


def disrupted(seed, B=6, n=6, m=5):
    rng = np.random.default_rng(seed)
    return [add_disruptions(generate(n, m, rng), rng, n_breakdowns=4, frac_late_jobs=0.4)
            for _ in range(B)]


@pytest.mark.parametrize("lookahead", [True, False])
@pytest.mark.parametrize("seed", range(15))
def test_executed_schedule_matches_independent_validator(seed, lookahead):
    insts = disrupted(seed)
    env = OnlineBatchEnv(insts, lookahead)
    rng = np.random.default_rng(seed)
    lb0, total = env._lb.copy(), 0
    while not env.done:
        total = total + env.step(np.where(env.mask, rng.random(env.mask.shape), -1).argmax(1))
    for b, inst in enumerate(insts):
        assert validate_online(inst, env.start[b]) == env.makespan()[b]
    np.testing.assert_allclose(total, (lb0 - env.makespan()) / env.scale)  # reward telescopes


def test_batching_does_not_change_results():
    insts = disrupted(1)
    batched = online_rule(insts, "MWKR")[0]
    assert batched.tolist() == [online_rule([i], "MWKR")[0][0] for i in insts]


def test_no_future_information_in_observations():
    """Worlds that differ only after time T must look identical up to time T."""
    T = 150
    for seed in range(10):
        rng = np.random.default_rng(seed)
        base = generate(6, 5, rng)
        rel = np.array([0, 0, 0, 0, 20, T + 1])
        proc2, mach2 = base.proc.copy(), base.mach.copy()
        proc2[5], mach2[5] = rng.integers(1, 99, 5), rng.permutation(5)
        w = [(0, 30, 60)]
        a = OnlineBatchEnv([JSSPInstance(base.proc, base.mach, release=rel, downtime=w)])
        b = OnlineBatchEnv([JSSPInstance(proc2, mach2, release=rel + [0, 0, 0, 0, 0, 70],
                                         downtime=w + [(1, T + 5, T + 90), (2, T + 1, T + 40)])])
        compared = 0
        while a.t[0] <= T and b.t[0] <= T:
            oa, ob = a.observe(), b.observe()
            for key in ("x", "xm", "active", "cand", "mask"):
                np.testing.assert_array_equal(oa[key], ob[key], err_msg=key)
            act = oa["mask"][0].nonzero()[0]
            act = [int(rng.choice(act))]
            a.step(act), b.step(act)
            compared += 1
        assert compared > 5


def test_running_operation_is_paused_by_breakdown():
    inst = JSSPInstance([[10, 5]], [[0, 1]], downtime=[(0, 4, 9), (1, 17, 20)])
    env = OnlineBatchEnv([inst])
    env.step([0])                     # op 0 runs 0-4, pauses, resumes 9-15
    assert env.t[0] == 15
    env.step([0])                     # op 1 runs 15-17, pauses, resumes 20-23
    assert env.makespan()[0] == 23 == validate_online(inst, env.start[0])


def test_cpsat_references():
    pytest.importorskip("ortools")
    assert solve_clairvoyant(FT06)["makespan"] == FT06_OPT == solve_replan(FT06)["makespan"]
    for inst in disrupted(3, B=4):
        best = solve_clairvoyant(inst)
        assert best["optimal"] and best["makespan"] == best["bound"]
        assert best["makespan"] <= solve_replan(inst)["makespan"]
        for rule in ONLINE_RULES:
            assert best["makespan"] <= online_rule([inst], rule)[0][0]


@pytest.mark.parametrize("encoder", ["hetero", "nojob", "nomach", "mlp"])
def test_policy_rolls_out_and_ignores_hidden_nodes(encoder):
    import torch
    from jssp.online_rl import OnlinePolicy, run_online, to_torch
    torch.manual_seed(0)
    model = OnlinePolicy(16, 2, encoder).eval()
    insts = disrupted(0)
    mk, start = run_online(model, insts)
    assert [validate_online(i, s) for i, s in zip(insts, start)] == mk.tolist()
    # routing of jobs that have not arrived is in the tensor but must not matter
    env = OnlineBatchEnv(insts)
    o = to_torch(env.observe())
    hidden = ~o["active"]
    assert hidden.any()
    o2 = dict(o, mach=torch.where(hidden, 0, o["mach"]),
              x=torch.where(hidden[..., None], 9.0, o["x"]))
    for a, b in zip(model(o), model(o2)):
        torch.testing.assert_close(a, b)


def test_machine_can_wait_for_an_urgent_job():
    # job 0 reaches machine 1 at t=2 with a long tail; job 1 is ready at t=0 (length 10)
    inst = JSSPInstance([[2, 5, 50], [10, 1, 1]], [[0, 1, 2], [1, 0, 2]])
    env = OnlineBatchEnv([inst])
    env.step([0])                                   # job 0 starts on machine 0
    assert env.mask[0].tolist() == [True, True]     # job 0 may reserve machine 1
    env.step([0])
    while not env.done:
        env.step([int(env.mask[0].argmax())])
    assert env.start[0, 0, 1] == 2 and env.start[0, 1, 0] == 7
    assert env.makespan()[0] == 58 == validate_online(inst, env.start[0])
    nd = OnlineBatchEnv([inst], lookahead=False)
    nd.step([0])
    assert nd.mask[0].tolist() == [False, True]     # non-delay dispatching cannot wait


def test_known_world_has_no_future_and_same_present():
    insts = disrupted(2)
    env = OnlineBatchEnv(insts)
    rng = np.random.default_rng(0)
    for _ in range(12):
        env.step(np.where(env.mask, rng.random(env.mask.shape), -1).argmax(1))
        world = env.known_world(np.arange(env.B))
        a, b = env.observe(), world.observe()
        for key in ("x", "xm", "active", "mask"):
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        assert np.isinf(world.w_start[~env.revealed]).all()
        hidden = ~env.arrived
        assert (world.proc[hidden] == 0).all() and (world.next_k[hidden] == env.m).all()


def test_search_is_feasible_and_never_worse_without_disruptions():
    import torch
    from jssp.online_rl import OnlinePolicy, run_online, run_search
    torch.manual_seed(0)
    model = OnlinePolicy(16, 2).eval()
    insts = disrupted(4)
    mk, start, _, act = run_search(model, insts, 8, max_batch=20, record=True)
    assert [validate_online(i, s) for i, s in zip(insts, start)] == mk.tolist()
    assert len(act) > 0
    rng = np.random.default_rng(1)
    static = [generate(6, 5, rng) for _ in range(6)]
    assert (run_search(model, static, 8)[0] <= run_online(model, static)[0]).all()
    # one plan (the greedy one) per revelation is the same as acting greedily
    np.testing.assert_array_equal(run_search(model, insts, 1)[0], run_online(model, insts)[0])
