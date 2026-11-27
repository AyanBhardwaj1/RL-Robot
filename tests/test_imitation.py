import numpy as np

from breakpoint.humanoid import Humanoid
from breakpoint.humanoid_rl import MAX_STEP_ABS
from breakpoint.imitation import _shoves, collect, fit, train


def test_expert_labels_are_the_analytic_footstep():
    rng = np.random.default_rng(0)
    xs, ys = collect(None, _shoves(rng, 10, Humanoid()), Humanoid())
    assert len(xs) == len(ys) > 0
    assert np.allclose(ys, np.clip(xs[:, 8:10] / MAX_STEP_ABS, -1, 1))


def test_cloned_policy_reproduces_the_expert_step():
    pol, hist = train(episodes=40, dagger_rounds=1, seed=1, log=lambda *_: None)
    assert [h["round"] for h in hist] == [0, 1] and hist[1]["samples"] > hist[0]["samples"]
    assert hist[-1]["mse"] < 0.02
    xs, _ = collect(None, _shoves(np.random.default_rng(9), 10, Humanoid()), Humanoid())
    act = pol.deterministic()
    taken = np.array([x[8:10] + act(x) for x in xs])  # recover() adds the policy's output to the analytic step
    expert = np.clip(xs[:, 8:10], -MAX_STEP_ABS, MAX_STEP_ABS)  # labels saturate where the analytic step is out of reach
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
