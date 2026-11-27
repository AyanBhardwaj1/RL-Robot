import numpy as np

from breakpoint.humanoid import Humanoid
from breakpoint.humanoid_rl import MAX_STEP_ABS, reach_clip
from breakpoint.imitation import _shoves, collect, fit, train


def test_expert_labels_are_the_analytic_footstep():
    rng = np.random.default_rng(0)
    xs, ys = collect(None, _shoves(rng, 10, Humanoid()), Humanoid())
    assert len(xs) == len(ys) > 0

    # the label is the step the expert actually takes (length- then lateral-clipped), not a per-axis clip
    assert np.allclose(ys, [reach_clip(x[8:10]) / MAX_STEP_ABS for x in xs])


def test_cloned_policy_reproduces_the_expert_step():
    pol, hist = train(episodes=40, dagger_rounds=1, seed=1, log=lambda *_: None)
    assert [h["round"] for h in hist] == [0, 1] and hist[1]["samples"] > hist[0]["samples"]
    assert hist[-1]["mse"] < 0.02
    xs, _ = collect(None, _shoves(np.random.default_rng(9), 10, Humanoid()), Humanoid())
    act = pol.deterministic()
    taken = np.array([reach_clip(x[8:10] + act(x)) for x in xs])  # recover() adds it to the analytic step, then clips

    expert = np.array([reach_clip(x[8:10]) for x in xs])  # the step the expert takes after the reach limits
    assert np.median(np.linalg.norm(taken - expert, axis=1)) < 0.05  # within 5 cm of the expert


def test_fit_lowers_the_error():
    from breakpoint.humanoid_rl import StepPolicy

    xs, ys = collect(None, _shoves(np.random.default_rng(2), 15, Humanoid()), Humanoid())
    pol = StepPolicy(seed=0, mode="scratch")
    before = np.mean((pol.actor(pol.obs_norm(np.array([pol.features(x) for x in xs]))) - ys) ** 2)
    assert fit(pol, xs, ys, epochs=50) < before


def test_adversarial_copies_stay_within_budget_and_only_touch_attackable_inputs():
    from breakpoint.humanoid_rl import ATTACKABLE, StepPolicy
    from breakpoint.imitation import perturbed

    xs, _ = collect(None, _shoves(np.random.default_rng(3), 6, Humanoid()), Humanoid())
    out = perturbed(StepPolicy(seed=0, mode="scratch"), xs, 0.02, np.random.default_rng(0))
    assert out.shape == (2 * len(xs), xs.shape[1])
    d = out - np.concatenate([xs, xs])
    assert np.all(np.abs(d) <= 0.02 + 1e-12)
    mask = np.ones(xs.shape[1], bool)
    mask[ATTACKABLE] = False
    assert np.all(d[:, mask] == 0)


def test_focus_shoves_target_heavy_loads_front_and_rear():
    from breakpoint.imitation import _focus_shoves

    sh = _focus_shoves(np.random.default_rng(0), 6, Humanoid())
    assert all(15.0 <= c.payload_kg <= 30.0 for _, _, c in sh)
    assert all(min(abs(d - 180.0), abs(d)) <= 10.0 + 1e-9 for _, d, _ in sh)
    assert all(i > 0 for i, _, _ in sh)


def test_hole_shoves_land_in_and_around_the_holes():
    from breakpoint.humanoid import DIRECTIONS
    from breakpoint.imitation import _hole_shoves

    sh = _hole_shoves(np.random.default_rng(0), 20, {"rear": [[30.5, 36.0]]})
    assert all(28.5 <= i <= 38.0 for i, _, _ in sh)
    assert all(abs(d - DIRECTIONS["rear"]) <= 5 for _, d, _ in sh)


def test_keep_best_prefers_the_converged_round_over_a_regressing_one():
    from breakpoint.imitation import keep_best

    e = "runs/humanoid/extra/"
    rounds = [e + f"{n}/evaluation.json" for n in ("imitate_s2", "imitate_s2_holes_payload", "imitate_s2_holes_payload_r2",
                                                    "imitate_s2_accumulated", "imitate_s2_accumulated_r4",
                                                    "imitate_s2_accumulated_r5_adv2")]
    assert keep_best(rounds).endswith("imitate_s2_accumulated_r4/evaluation.json")
