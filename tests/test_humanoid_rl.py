"""Humanoid reinforcement learning: residual stepping policy, PPO maths and the evaluation harness."""

import numpy as np
import pytest

from breakpoint.humanoid import Conditions, recover
from breakpoint.humanoid_rl import ACT_DIM, OBS_DIM, RLConfig, StepPolicy, actor_loss_and_grads, evaluate, paired_job_odds, train


def test_zero_residual_is_exactly_the_analytic_controller():
    zero = lambda obs: np.zeros(2)
    for imp, deg, c in [(40, -90, Conditions()), (60, 180, Conditions(latency_s=0.1)), (50, 45, Conditions(payload_kg=15))]:
        a, b = recover(imp, deg, cond=c), recover(imp, deg, cond=c, stepper=zero)
        assert (a.recovered, a.steps, a.reason, a.time_s) == (b.recovered, b.steps, b.reason, b.time_s)


def test_physical_limits_clip_whatever_the_policy_asks():
    """A residual of 10 m must still be clipped to leg reach: the policy cannot command an impossible step."""
    huge = lambda obs: np.array([10.0, 10.0])
    r = recover(40, 0, stepper=huge, record=True)
    assert r.footsteps
    prev = np.zeros(2)  # each step is measured from the foot it leaves (the first from the stance centre)
    for _, x, y, _ in r.footsteps:
        d = np.array([x, y]) - prev
        assert abs(d[1]) <= 0.40 + 1e-4 and np.linalg.norm(d) <= 0.55 + 1e-4
        prev = np.array([x, y])


def test_actor_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    pol = StepPolicy(seed=2, hidden=8)
    cfg = RLConfig(ent_coef=0.01)
    on = rng.standard_normal((12, OBS_DIM))
    act = rng.standard_normal((12, ACT_DIM)) * 0.5
    mu = pol.actor(on)
    old_lp = -0.5 * np.sum(((act - mu) / np.exp(pol.log_std)) ** 2 + 2 * pol.log_std + np.log(2 * np.pi), axis=1) + 0.05
    adv = rng.standard_normal(12)
    _, g, g_std = actor_loss_and_grads(pol, on, act, old_lp, adv, cfg)
    eps = 1e-6
    for pi, (p, gp) in enumerate(zip(pol.actor.params(), g)):
        idx = tuple(rng.integers(s) for s in p.shape)
        old = p[idx]
        p[idx] = old + eps
        lp_ = actor_loss_and_grads(pol, on, act, old_lp, adv, cfg)[0]
        p[idx] = old - eps
        lm_ = actor_loss_and_grads(pol, on, act, old_lp, adv, cfg)[0]
        p[idx] = old
        assert gp[idx] == pytest.approx((lp_ - lm_) / (2 * eps), rel=1e-4, abs=1e-7), pi
    old = pol.log_std[0]
    pol.log_std[0] = old + eps
    lp_ = actor_loss_and_grads(pol, on, act, old_lp, adv, cfg)[0]
    pol.log_std[0] = old - eps
    lm_ = actor_loss_and_grads(pol, on, act, old_lp, adv, cfg)[0]
    pol.log_std[0] = old
    assert g_std[0] == pytest.approx((lp_ - lm_) / (2 * eps), rel=1e-4, abs=1e-7)


def test_training_runs_saves_and_loads(tmp_path):
    pol, hist = train(RLConfig(iterations=2, episodes_per_iter=24, seed=3), log=lambda *_: None)
    assert len(hist) == 2 and all(0.0 <= h["success"] <= 1.0 for h in hist)
    pol.save(tmp_path / "p.npz")
    back = StepPolicy.load(tmp_path / "p.npz")
    obs = np.linspace(-1, 1, OBS_DIM)
    assert np.allclose(pol.mean(obs), back.mean(obs)) and np.allclose(pol.log_std, back.log_std)


def test_paired_evaluation_of_a_zero_policy_changes_nothing():
    zero = lambda obs: np.zeros(2)
    r = paired_job_odds(zero, trials=10)
    assert r["fixed"] == r["broken"] == 0 and r["p_value"] == 1.0
    ev = evaluate(StepPolicy(seed=0), trials=5, attack=False)
    assert set(ev["envelope"]) == {"analytic", "learned"}


def test_observation_attack_stays_within_budget_and_zero_budget_changes_nothing():
    from breakpoint.humanoid_rl import adversarial_stepper, noisy_stepper, observation_attack

    pol = StepPolicy(seed=4)
    obs = np.array([0.02, -0.01, 0.3, -0.2, 0.15, -0.05, 0.0, 1.0, 0.2, -0.1])
    clean = pol.deterministic()(obs)
    assert np.allclose(adversarial_stepper(pol, 0.0)(obs), clean) and np.allclose(noisy_stepper(pol, 0.0)(obs), clean)
    for f in (adversarial_stepper(pol, 0.05), noisy_stepper(pol, 0.05)):
        assert np.all(np.abs(f(obs)) <= 0.15 + 1e-12)  # still a bounded residual
    r = observation_attack(pol, eps_list=(0.0, 0.05), directions=("front",), iters=4)
    assert set(r["rows"][0]) == {"eps", "adversarial", "random"} and r["rows"][0]["adversarial"]["front"] > 0


def test_scratch_policy_sets_the_whole_footstep_and_never_sees_the_analytic_one():
    pol = StepPolicy(seed=6, mode="scratch")
    obs = np.array([0.0, 0.0, 0.3, -0.4, 0.2, -0.3, 0.0, 1.0, 0.25, -0.35])
    other = obs.copy()
    other[8:10] = [-0.4, 0.1]  # a different analytic step must not change what the policy wants
    want = 0.55 * np.clip(pol.mean(obs), -1, 1)
    assert np.allclose(pol.mean(obs), pol.mean(other))
    assert np.allclose(obs[8:10] + pol.deterministic()(obs), want)  # recover() adds the residual to the analytic step
    assert np.allclose(other[8:10] + pol.deterministic()(other), want)


def test_curriculum_scales_each_direction_on_its_own():
    from breakpoint.humanoid_rl import DIR_BINS, Curriculum

    env = {k: 50.0 for k in ("front", "front-left", "left", "rear-left", "rear", "rear-right", "right", "front-right")}
    cur = Curriculum(env, np.random.default_rng(0), start=0.5, floor=0.2)
    easy, hard = -180.0 + 0.5 * 360 / DIR_BINS, -180.0 + 4.5 * 360 / DIR_BINS  # bins 0 and 4
    for _ in range(60):
        cur.update(easy, True)
        cur.update(hard, False)
    assert cur.scales[0] > 0.5 > cur.scales[4] >= 0.2
    assert cur.dir_fail[4] > cur.dir_fail[0]  # the adversary now prefers the hard direction


def test_hip_mode_policy_trains_and_is_audited_against_the_analytic_hip():
    pol, hist = train(RLConfig(iterations=1, episodes_per_iter=16, seed=5, mode="hip"), log=lambda *_: None)
    assert pol.mode == "hip" and len(hist) == 1
    ev = evaluate(pol, trials=4, attack=False)
    assert set(ev["envelope"]) == {"analytic", "learned", "no_hip"}
    assert ev["envelope"]["analytic"]["left"] > ev["envelope"]["no_hip"]["left"]


def test_training_episodes_never_log_decisions_from_the_slip_explaining_rerun():
    # a slip on a low-grip floor used to rerun the shove with the same (sampling, logging) stepper
    from breakpoint.humanoid import Conditions, Humanoid, recover

    calls = []
    for imp in (60.0, 80.0, 100.0):
        calls.clear()
        r = recover(imp, 90.0, Humanoid(), Conditions(friction=0.3), stepper=lambda o: calls.append(1) or [0.0, 0.0],
                    explain_slip=False)
        assert len(calls) <= Humanoid().max_steps and r.time_s > 0


def test_hip_swing_respects_the_friction_cone():
    # the shifted pivot carries the ground force, so it may not need more friction than the floor has
    import inspect
    from dataclasses import replace

    import breakpoint.humanoid as hm

    src = inspect.getsource(hm.recover).replace("def recover(", "def recover_logged(").replace(
        "        # integrate LIP (semi-implicit Euler)\n",
        "        LOG.append(float(np.linalg.norm(x - p)) / max_offset)\n        # integrate LIP (semi-implicit Euler)\n")
    ns = dict(vars(hm))
    ns["LOG"] = log = []
    exec(src, ns)  # noqa: S102 -- instrument our own recover() source to log the applied pivot
    rob = replace(hm.Humanoid(), hip_torque=120.0)
    for imp, deg in ((41.0, 90.0), (60.0, 0.0), (74.0, 180.0)):
        log.clear()
        if ns["recover_logged"](imp, deg, rob, hm.Conditions(friction=0.3)).recovered:
            assert max(log) <= 1 + 1e-9


def test_shield_hands_large_corrections_back_to_the_analytic_step():
    from breakpoint.humanoid_rl import shielded

    log = []
    f = shielded(lambda o: np.array([0.3, 0.0]), tol=0.1, log=log)
    g = shielded(lambda o: np.array([0.05, -0.02]), tol=0.1, log=log)
    obs = np.zeros(10)
    assert np.array_equal(f(obs), np.zeros(2)) and np.allclose(g(obs), [0.05, -0.02]) and log == [False, True]


def test_shield_report_on_a_zero_policy_matches_the_analytic_controller():
    from breakpoint.humanoid import DIRECTIONS, breaking_point
    from breakpoint.humanoid_rl import StepPolicy, shield_report

    pol = StepPolicy(seed=0)  # residual mode, ~zero output: always within tolerance
    for layer in pol.actor.W:
        layer[:] = 0.0
    r = shield_report(pol, trials=3)
    assert r["authority"] == 1.0 and r["jobs"]["fixed"] == r["jobs"]["broken"] == 0
    assert abs(r["envelope"]["front"] - breaking_point(DIRECTIONS["front"])) < 1.0


def test_ood_sweep_marks_the_training_range_and_a_zero_policy_tracks_the_analytic_controller():
    from breakpoint.humanoid_rl import StepPolicy, ood_sweep

    pol = StepPolicy(seed=0)
    for layer in pol.actor.W:
        layer[:] = 0.0
    r = ood_sweep(pol, directions=("front",), iters=6, axes={"payload_kg": (0.0, 40.0)})
    rows = r["payload_kg"]
    assert [x["in_training_range"] for x in rows] == [True, False]
    for x in rows:
        assert x["learned"]["front"] == x["analytic"]["front"] == x["shielded"]["front"]


def test_saved_evaluation_records_how_the_policy_was_trained(tmp_path):
    import json

    from breakpoint.humanoid_rl import save_eval

    save_eval({}, [{"round": 0, "samples": 10}], tmp_path / "a.json")
    save_eval({}, [{"iteration": 1, "shove_scale": 0.5}], tmp_path / "b.json")
    assert json.loads((tmp_path / "a.json").read_text())["method"] == "imitation"
    assert json.loads((tmp_path / "b.json").read_text())["method"] == "rl"


def test_footstep_basin_is_small_but_nonempty():
    from breakpoint.humanoid_rl import footstep_basin

    b = footstep_basin("front", 0.4, grid=21)
    assert 0 < b["saving"] < 0.1 * b["footsteps"]


def test_fine_tuning_can_keep_the_input_normalisation_fixed():
    from breakpoint.humanoid_rl import RLConfig, StepPolicy, train

    pol = StepPolicy(seed=0, mode="scratch")
    pol.obs_norm.update(np.random.default_rng(0).standard_normal((30, 10)))
    mean, count = pol.obs_norm.mean.copy(), pol.obs_norm.count
    train(RLConfig(iterations=1, episodes_per_iter=4, mode="scratch", freeze_obs_norm=True), policy=pol, log=lambda *_: None)
    assert pol.obs_norm.count == count and np.array_equal(pol.obs_norm.mean, mean)


def test_estimate_errors_hit_every_controller_alike_when_the_policy_adds_nothing():
    from breakpoint.humanoid import DIRECTIONS, breaking_point
    from breakpoint.humanoid_rl import StepPolicy, estimate_attack

    pol = StepPolicy(seed=0)
    for layer in pol.actor.W:
        layer[:] = 0.0
    r = estimate_attack(pol, fractions=(0.1,), noise=(0.02,), directions=("front",), draws=2)
    for row in [*r["rows"], r["clean"]]:
        assert row["analytic"] == row["learned"] == row["shielded"]
    # first fall on the grid: just above the bisected breaking point when nothing is corrupted
    assert 0 < r["clean"]["analytic"]["front"] - breaking_point(DIRECTIONS["front"]) <= 4
    assert r["rows"][0]["analytic"]["front"] <= r["clean"]["analytic"]["front"]  # underestimating costs


def test_first_fall_finds_a_hole_bisection_would_skip():
    from breakpoint.humanoid_rl import first_fall

    survives = lambda j: not (30 <= j < 40)
    assert first_fall(survives, grid=range(2, 202, 4)) == 30
    # and a zero error is no error
    assert recover(50, 180, estimate_error=lambda d: np.zeros(2)).steps == recover(50, 180).steps


def test_hole_scan_finds_none_for_the_analytic_controller_and_reports_intervals():
    from breakpoint.humanoid_rl import hole_scan

    h = hole_scan(None, directions=("left",), step=2.0, hi=60.0)
    assert h["left"]["holes"] == [] and 40 <= h["left"]["largest_survived"] <= 46
    # a stepper that sabotages mid-size shoves only: the scan must report the gap
    def bad(o):
        speed = float(np.hypot(o[2], o[3]))
        return np.zeros(2) if not 0.54 < speed < 0.57 else -o[8:10]  # only the 40 N·s shove: step in place
    hb = hole_scan(bad, directions=("left",), step=2.0, hi=60.0)
    assert hb["left"]["holes"] == [[40.0, 40.0]] and hb["left"]["largest_survived"] >= 42, hb
