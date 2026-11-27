"""Learning to step from demonstrations: behaviour cloning and DAgger from the capture-point controller.

PPO with a sparse survive-or-fall reward learns stepping from scratch only slowly (see humanoid_rl.py and
docs/research). Most current robot-learning systems start from demonstrations instead, then fine-tune.
Here the analytic capture-point controller is the expert:

* **Behaviour cloning.** Record (observation, expert footstep) pairs from simulated recoveries across the
  job profiles and every shove direction, and fit the same actor network by least squares. The actor never
  sees the expert's footstep as an input ("scratch" mode masks it); it must map body state to a step.
* **DAgger** (Ross, Gordon and Bagnell, AISTATS 2011). A cloned policy drifts into states the expert never
  visited, where it has no data. DAgger lets the learned policy act, labels the states it reaches with what
  the expert would have done there, and retrains on everything. Here relabelling is free: every observation
  already carries the analytic footstep for the state the policy is in.

* **Adversarial training** (optional, ``adv_eps``; Madry et al., ICLR 2018). A cloned stepper can be knocked
  over by a 2 cm observation error chosen to shorten its step. With ``adv_eps`` set, every DAgger round also
  adds the states the policy reached with their attackable inputs perturbed (a fast-gradient-sign attack on
  the current policy, plus random sign noise), still labelled with the expert's step from the true state, so
  the policy learns to step correctly from inputs it cannot fully trust.

* **Audit-driven data** (optional, ``focus``): a share of every DAgger round's shoves is aimed at a weak spot
  the audit found (a heavy load with near-limit front and rear shoves), the imitation-learning version of
  Breakpoint's hunt-then-harden loop. With ``holes`` (from ``humanoid_rl.hole_scan``) the aimed shoves go to
  the shove sizes and directions where an earlier policy fell below its own envelope instead.

The result is audited exactly like the RL policies: envelopes and paired job odds against the expert.
"""

from __future__ import annotations

import numpy as np

from .humanoid import DIRECTIONS, JOBS, Conditions, Humanoid, breaking_point, recover
from .humanoid_rl import ATTACKABLE, MAX_STEP_ABS, StepPolicy, fgsm_observation, reach_clip
from .nn import Adam


def _shoves(rng: np.random.Generator, n: int, robot: Humanoid) -> list[tuple[float, float, Conditions]]:
    """Job-profile conditions with shoves spread over every direction, from easy to past the expert's limit."""
    env = {k: breaking_point(d, robot, iters=8) for k, d in DIRECTIONS.items()}
    names = list(JOBS)
    out = []
    for _ in range(n):
        cond, _, _ = JOBS[names[int(rng.integers(len(names)))]].sample(rng)
        cond = Conditions(payload_kg=cond.payload_kg, friction=cond.friction, latency_s=cond.latency_s,
                          actuator_strength=cond.actuator_strength, floor_slope_deg=cond.floor_slope_deg)
        k = names_dir = list(DIRECTIONS)[int(rng.integers(len(DIRECTIONS)))]
        deg = DIRECTIONS[names_dir] + rng.uniform(-22.5, 22.5)
        out.append((float(env[k] * rng.uniform(0.4, 1.2)), float(deg), cond))
    return out


def _focus_shoves(rng: np.random.Generator, n: int, robot: Humanoid, payload=(15.0, 30.0),
                  directions=("front", "rear")) -> list[tuple[float, float, Conditions]]:
    """Shoves aimed at a weak spot an audit found: a heavy load and near-limit shoves front and rear."""
    out = []
    for _ in range(n):
        k = directions[int(rng.integers(len(directions)))]
        cond = Conditions(payload_kg=float(rng.uniform(*payload)))
        limit = breaking_point(DIRECTIONS[k], robot, cond, iters=8)
        out.append((float(limit * rng.uniform(0.6, 1.05)), float(DIRECTIONS[k] + rng.uniform(-10, 10)), cond))
    return out


def _hole_shoves(rng: np.random.Generator, n: int, holes: dict) -> list[tuple[float, float, Conditions]]:
    """Shoves aimed at the holes a hole scan found ({direction: [[lo, hi], ...]}), 2 N·s either side, no load."""
    spots = [(d, lo, hi) for d, iv in holes.items() for lo, hi in iv]
    out = []
    for _ in range(n):
        d, lo, hi = spots[int(rng.integers(len(spots)))]
        out.append((float(rng.uniform(max(0.5, lo - 2.0), hi + 2.0)), float(DIRECTIONS[d] + rng.uniform(-5, 5)), Conditions()))
    return out


def collect(policy: StepPolicy | None, shoves, robot: Humanoid) -> tuple[np.ndarray, np.ndarray]:
    """States visited and the expert's footstep there. With a policy, the policy acts (DAgger); else the expert."""
    xs, ys = [], []

    def stepper(obs: np.ndarray) -> np.ndarray:
        xs.append(obs.copy())
        ys.append(reach_clip(obs[8:10], robot) / MAX_STEP_ABS)  # the step the expert actually takes, in actor units
        return np.zeros(2) if policy is None else policy.deterministic()(obs)

    for imp, deg, cond in shoves:
        recover(imp, deg, robot, cond, stepper=stepper, explain_slip=False)  # no rerun: it would log twice
    return np.array(xs), np.array(ys)


def fit(policy: StepPolicy, xs: np.ndarray, ys: np.ndarray, epochs: int = 200, lr: float = 3e-3, seed: int = 0) -> float:
    """Least-squares regression of the actor's output onto the expert's step; returns the final mean squared error."""
    feats = np.array([policy.features(x) for x in xs])
    policy.obs_norm.update(feats)
    xn = policy.obs_norm(feats)
    opt = Adam(policy.actor.params(), lr=lr)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(xn)), max(1, len(xn) // 256)):
            out, acts = policy.actor.forward(xn[idx])
            opt.step(policy.actor.backward(acts, 2 * (out - ys[idx]) / len(idx)))
    return float(np.mean((policy.actor(xn) - ys) ** 2))


def perturbed(policy: StepPolicy, xs: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    """Copies of the states with attackable inputs moved by ±eps: one adversarial (FGSM on the policy), one random."""
    adv = np.array([fgsm_observation(policy, x, eps) for x in xs])
    rnd = xs.copy()
    rnd[:, ATTACKABLE] += eps * rng.choice([-1.0, 1.0], size=rnd[:, ATTACKABLE].shape)
    return np.concatenate([adv, rnd])


def train(episodes: int = 600, dagger_rounds: int = 3, seed: int = 0, robot: Humanoid = Humanoid(), log=print,
          hidden: int = 64, adv_eps: float = 0.0, focus: float = 0.0, holes: dict | None = None,
          focus_mix: bool = False) -> tuple:
    rng = np.random.default_rng(seed)
    policy = StepPolicy(seed=seed, hidden=hidden, mode="scratch")
    xs, ys = collect(None, _shoves(rng, episodes, robot), robot)
    history = [{"round": 0, "samples": len(xs), "mse": fit(policy, xs, ys, seed=seed)}]
    log(f"  behaviour cloning: {len(xs)} expert states, mse {history[-1]['mse']:.4f}")
    for r in range(1, dagger_rounds + 1):
        n_focus = int(episodes // 2 * focus)  # audit-driven: part of each round aimed at the weak spot
        if holes and focus_mix:  # both weak spots: half at the holes, half at heavy loads
            aim = _hole_shoves(rng, n_focus // 2, holes) + _focus_shoves(rng, n_focus - n_focus // 2, robot)
        else:
            aim = _hole_shoves(rng, n_focus, holes) if holes else _focus_shoves(rng, n_focus, robot)
        shoves = _shoves(rng, episodes // 2 - n_focus, robot) + aim
        nx, ny = collect(policy, shoves, robot)  # the policy acts; the expert labels
        xs, ys = np.concatenate([xs, nx]), np.concatenate([ys, ny])
        if adv_eps > 0:  # the same states seen through an attacker's or a bad sensor's eyes, same expert labels
            xs, ys = np.concatenate([xs, perturbed(policy, nx, adv_eps, rng)]), np.concatenate([ys, ny, ny])
        policy = StepPolicy(seed=seed + r, hidden=hidden, mode="scratch")  # refit from scratch on the aggregated data
        history.append({"round": r, "samples": len(xs), "mse": fit(policy, xs, ys, seed=seed + r)})
        log(f"  DAgger round {r}: {len(nx)} new states visited by the policy, {len(xs)} total, mse {history[-1]['mse']:.4f}")
    return policy, history


def audit_score(ev: dict) -> tuple:
    """Rank an audited stepper (humanoid_rl.evaluate output) for a keep-the-best rule; smaller is better.

    In order: number of holes (certain failures), then job shifts lost minus saved but only when the paired
    sign test is significant (p < 0.05; a difference of one or two shifts is noise), then the shortfall against
    the analytic controller in the clean first fall and under the 10% estimate error, summed over directions.
    A new round of audit-driven training replaces the kept policy only if it scores better, so a regressing
    round (as the fifth round in docs/research did) cannot displace a good one.
    """
    j = ev["jobs"]
    jobs = (j["broken"] - j["fixed"]) if j["p_value"] < 0.05 else 0
    holes = sum(len(h["holes"]) for h in ev.get("holes", {}).values())
    est = ev.get("estimate", {})
    short = 0.0
    if est:
        ref = est["clean"]["analytic"]
        rows = [est["clean"]["learned"]] + [r["learned"] for r in est["rows"] if r["kind"] == "underestimate" and r["size"] <= 0.1]
        short = sum(max(0.0, ref[d] - r[d]) for r in rows for d in ref)
    return (holes, jobs, round(short, 1))


def keep_best(paths) -> str:
    """The evaluation.json among `paths` with the best audit_score."""
    import json
    from pathlib import Path

    return min(paths, key=lambda p: audit_score(json.loads(Path(p).read_text())["evaluation"]))
