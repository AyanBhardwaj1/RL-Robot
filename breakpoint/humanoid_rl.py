"""Reinforcement learning for humanoid push recovery: a learned residual on capture-point stepping.

The analytic controller in ``humanoid.py`` decides where to step from the capture point. A learned policy
here adds a correction (dx, dy) to that footstep at every step decision. The design follows current
practice in learned humanoid balance:

* **Residual on an analytic controller.** Learning starts from the capture-point footstep and only learns
  the correction (Missura and Behnke 2014 found an analytic initialisation helps learned foot placement;
  Egle et al. 2024 use RL to adapt a model-based step planner). The physical limits (leg reach, lateral
  reach) still clip whatever the policy asks for, so it cannot command an impossible step.
* **Asymmetric actor-critic.** The actor sees what a robot can measure (centre-of-mass state, the
  estimated capture point, the analytic step). The critic also sees privileged simulation facts it would
  not have on hardware: payload, floor friction, control lag, actuator strength, slope and the shove
  itself (the recipe of recent sim-to-real humanoid work, e.g. arXiv:2603.08619, arXiv:2509.12858).
* **Domain randomisation from the job profiles**: every episode draws its conditions from a random job.
* **Adaptive, adversarial curriculum.** Shoves are scaled to the analytic controller's breaking point in
  that direction and the scale follows a moving average of success, so the task stays near the edge of
  what the policy can do (arXiv:2404.14405, arXiv:2510.13358). A simple adversary concentrates shoves on
  the directions the policy currently handles worst.

Training is PPO with a clipped surrogate, written in numpy on the same MLP/Adam as the quadruped lab. The
result is judged by Breakpoint itself: push envelopes and paired job odds against the analytic controller,
on the same sampled shifts, with a sign test.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .design import sign_test_p
from .humanoid import DIRECTIONS, JOBS, Conditions, Humanoid, _bisect, breaking_point, job_rng, recover, zero_step_limit
from .nn import MLP, Adam, RunningNorm, clip_grads

OBS_DIM = 10  # CoM rel. stance (2), CoM velocity (2), est. capture point rel. stance (2), steps, double support, analytic step (2)
PRIV_DIM = 8  # payload, friction, latency, strength, slope, impulse, cos/sin of the shove direction
ACT_DIM = 2
MAX_RESIDUAL = 0.15  # m: the largest correction the policy may add to the analytic footstep
MAX_STEP_ABS = 0.55  # m: in "scratch" mode the policy outputs the whole footstep, up to leg reach
LOG2PI = math.log(2 * math.pi)
DIR_BINS = 8


def privileged(cond: Conditions, impulse: float, direction_deg: float) -> np.ndarray:
    a = math.radians(direction_deg)
    return np.array([cond.payload_kg / 25.0, cond.friction, cond.latency_s * 4.0, cond.actuator_strength,
                     cond.floor_slope_deg / 5.0, impulse / 100.0, math.cos(a), math.sin(a)])


@dataclass
class StepPolicy:
    """Gaussian residual footstep policy (actor) and a privileged value function (critic)."""

    seed: int = 0
    hidden: int = 64
    mode: str = "residual"  # "residual": correct the analytic footstep; "scratch": choose the footstep with no analytic
    # help; "hip": steps stay analytic and the policy chooses the torso swing (direction and strength)
    actor: MLP = field(init=False)
    critic: MLP = field(init=False)
    log_std: np.ndarray = field(init=False)
    obs_norm: RunningNorm = field(init=False)
    crit_norm: RunningNorm = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.actor = MLP([OBS_DIM, self.hidden, self.hidden, ACT_DIM], rng, out_scale=0.01)  # starts at "no correction"
        self.critic = MLP([OBS_DIM + PRIV_DIM, self.hidden, self.hidden, 1], rng, out_scale=1.0)
        self.log_std = np.full(ACT_DIM, -0.7)
        self.obs_norm = RunningNorm(OBS_DIM)
        self.crit_norm = RunningNorm(OBS_DIM + PRIV_DIM)

    def features(self, obs: np.ndarray) -> np.ndarray:
        """What the actor sees. From scratch, it does not get the analytic footstep (obs[8:10])."""
        if self.mode == "scratch":
            obs = obs.copy()
            obs[8:10] = 0.0
        return obs

    def mean(self, obs: np.ndarray) -> np.ndarray:
        return self.actor(self.obs_norm(self.features(obs)[None]))[0]

    def residual(self, a: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """The correction handed to ``recover`` (which adds it to the analytic step)."""
        if self.mode == "scratch":  # the whole footstep: cancel the analytic one
            return MAX_STEP_ABS * np.clip(a, -1.0, 1.0) - obs[8:10]
        if self.mode == "hip":  # a torso-swing command: direction, and strength up to 1
            return np.clip(a, -1.0, 1.0)
        return MAX_RESIDUAL * np.clip(a, -1.0, 1.0)

    def deterministic(self):
        """A stepper for ``humanoid.recover``: the mean action, scaled to metres."""
        return lambda obs: self.residual(self.mean(obs), obs)

    def to_json(self) -> dict:
        """The actor alone (what a robot would run), for the browser lab: site/assets/policy.js."""
        return {"W": [w.tolist() for w in self.actor.W], "b": [b.tolist() for b in self.actor.b],
                "obs_mean": self.obs_norm.mean.tolist(), "obs_var": self.obs_norm.var.tolist(), "mode": self.mode,
                "max_residual": {"scratch": MAX_STEP_ABS, "hip": 1.0}.get(self.mode, MAX_RESIDUAL)}

    def save(self, path: str | Path) -> None:
        d = {f"actor_{k}": v for k, v in self.actor.state().items()}
        d.update({f"critic_{k}": v for k, v in self.critic.state().items()})
        d.update(log_std=self.log_std, obs_mean=self.obs_norm.mean, obs_var=self.obs_norm.var,
                 obs_count=np.array([self.obs_norm.count]), crit_mean=self.crit_norm.mean, crit_var=self.crit_norm.var,
                 crit_count=np.array([self.crit_norm.count]), hidden=np.array([self.hidden]), mode=np.array([self.mode]))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **d)

    @classmethod
    def load(cls, path: str | Path) -> StepPolicy:
        d = np.load(path)
        p = cls(hidden=int(d["hidden"][0]), mode=str(d["mode"][0]) if "mode" in d.files else "residual")
        p.actor.load({k[6:]: d[k] for k in d.files if k.startswith("actor_")})
        p.critic.load({k[7:]: d[k] for k in d.files if k.startswith("critic_")})
        p.log_std = d["log_std"]
        p.obs_norm.mean, p.obs_norm.var, p.obs_norm.count = d["obs_mean"], d["obs_var"], float(d["obs_count"][0])
        p.crit_norm.mean, p.crit_norm.var, p.crit_norm.count = d["crit_mean"], d["crit_var"], float(d["crit_count"][0])
        return p


@dataclass(frozen=True)
class RLConfig:
    iterations: int = 30
    episodes_per_iter: int = 96
    epochs: int = 6
    minibatch: int = 128
    clip: float = 0.2
    lr: float = 3e-4
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    step_cost: float = 0.05  # per step taken: prefer fewer, calmer steps
    residual_cost: float = 0.05  # per unit of normalised correction: stay near the analytic step unless it pays
    seed: int = 0
    mode: str = "residual"
    start_scale: float = 1.0  # first shove size relative to the analytic breaking point
    min_scale: float = 0.7
    hip_torque: float = 120.0  # N·m the robot gets in "hip" mode
    touchdown_cost: float = 0.0  # per metre between the landed foot and the capture point at touchdown (dense shaping)
    init_log_std: float = -0.7  # exploration noise at the start, in normalised action units (x MAX_RESIDUAL metres)
    # Keep the actor's input normalisation fixed (fine-tuning a pre-trained policy: re-fitting the statistics on
    # the new state distribution silently changes what the network sees, which alone wrecks a cloned stepper)
    freeze_obs_norm: bool = False


class Curriculum:
    """Adaptive shove size per direction (moving average of success) and an adversary over directions.

    Each of the 8 direction bins keeps its own scale (shove size relative to the analytic controller's
    breaking point in that direction): a single shared scale leaves directions the policy cannot yet handle
    at shoves it always fails, so they never produce a success to learn from. Per-bin scales keep every
    direction at the edge of the policy's current skill, and the adversary still favours the bins that fail
    most often.
    """

    def __init__(self, envelope: dict[str, float], rng: np.random.Generator, start: float = 1.0, floor: float = 0.7,
                 ankle_only: dict[str, float] | None = None):
        self.env = envelope
        # A shove the ankles absorb needs no step, so it produces no stepping decision and nothing to learn
        # from: never draw one below the ankle-only limit (or a starved direction stops learning entirely).
        self.ankle_only = ankle_only
        self.rng = rng
        self.scales = np.full(DIR_BINS, start)
        self.floor = floor
        self.ema = 0.5
        self.bin_ema = np.full(DIR_BINS, 0.5)
        self.dir_fail = np.full(DIR_BINS, 0.5)  # EMA of failure per direction bin

    @property
    def scale(self) -> float:
        return float(np.mean(self.scales))

    def sample(self) -> tuple[float, float]:
        w = np.exp(3.0 * self.dir_fail)
        w = 0.7 * w / w.sum() + 0.3 / DIR_BINS  # the adversary prefers hard directions, but keeps exploring
        b = int(self.rng.choice(DIR_BINS, p=w))
        deg = -180.0 + (b + self.rng.random()) * 360.0 / DIR_BINS
        ref = _envelope_at(self.env, deg)
        imp = ref * self.scales[b] * self.rng.uniform(0.75, 1.1)
        if self.ankle_only:
            imp = max(imp, 1.05 * _envelope_at(self.ankle_only, deg))
        return float(imp), deg

    def update(self, deg: float, success: bool) -> None:
        b = int(((deg + 180.0) % 360.0) // (360.0 / DIR_BINS))
        self.dir_fail[b] = 0.9 * self.dir_fail[b] + 0.1 * (0.0 if success else 1.0)
        self.bin_ema[b] = 0.9 * self.bin_ema[b] + 0.1 * float(success)
        self.ema = 0.95 * self.ema + 0.05 * float(success)
        if self.bin_ema[b] > 0.65:
            self.scales[b] = min(1.6, self.scales[b] * 1.03)
        elif self.bin_ema[b] < 0.45:
            self.scales[b] = max(self.floor, self.scales[b] * 0.97)


def _envelope_at(env: dict[str, float], deg: float) -> float:
    """Linear interpolation of the 8-direction envelope at an arbitrary direction."""
    pts = sorted((DIRECTIONS[k], v) for k, v in env.items())
    pts = [(pts[-1][0] - 360.0, pts[-1][1]), *pts, (pts[0][0] + 360.0, pts[0][1])]
    for (a0, v0), (a1, v1) in itertools.pairwise(pts):
        if a0 <= deg <= a1:
            return v0 + (v1 - v0) * (deg - a0) / (a1 - a0)
    return pts[1][1]


def controller(policy: StepPolicy, f, robot: Humanoid, hip_torque: float = 120.0):
    """(robot, kwargs) so that recover(..., robot, cond, **kwargs) runs policy callable f in the right slot."""
    if policy.mode == "hip":
        return (replace(robot, hip_torque=hip_torque), {"hip": f})
    return (robot, {"stepper": f})


def _episode(policy: StepPolicy, rng: np.random.Generator, cur: Curriculum, cfg: RLConfig, robot: Humanoid) -> tuple:
    job = list(JOBS.values())[int(rng.integers(len(JOBS)))]
    cond, _, _ = job.sample(rng)
    cond = Conditions(payload_kg=cond.payload_kg, friction=cond.friction, latency_s=cond.latency_s,
                      actuator_strength=cond.actuator_strength, floor_slope_deg=cond.floor_slope_deg)  # curbs: not a stepping problem
    impulse, deg = cur.sample()
    priv = privileged(cond, impulse, deg)
    obs_l, act_l, logp_l = [], [], []

    def stepper(obs: np.ndarray) -> np.ndarray:
        mu = policy.mean(obs)
        std = np.exp(policy.log_std)
        a = mu + std * rng.standard_normal(ACT_DIM)
        obs_l.append(policy.features(obs))
        act_l.append(a)
        logp_l.append(float(-0.5 * np.sum(((a - mu) / std) ** 2 + 2 * policy.log_std + LOG2PI)))
        return policy.residual(a, obs)

    misses: list[float] = []
    rob, kw = controller(policy, stepper, robot, cfg.hip_torque)
    r = recover(impulse, deg, rob, cond, on_touchdown=lambda e: misses.append(float(np.linalg.norm(e))),
                explain_slip=False, **kw)  # no slip-explaining rerun: it would call the sampling stepper again
    cur.update(deg, r.recovered)
    if not obs_l:
        return [], r.recovered
    final = (1.0 if r.recovered else -1.0) - cfg.step_cost * len(obs_l)
    # dense shaping: each step is also scored by how far the capture point ended up from the foot it placed
    step_r = [-cfg.touchdown_cost * min(misses[i], 1.0) if i < len(misses) else 0.0 for i in range(len(obs_l))]
    shaped = [-cfg.residual_cost * float(np.mean(np.clip(a, -1, 1) ** 2)) for a in act_l]
    out = []
    for i, (o, a, lp) in enumerate(zip(obs_l, act_l, logp_l)):
        ret = final + sum(shaped[i:]) + sum(step_r[i:])  # undiscounted return from this decision on (a few at most)
        out.append((o, np.concatenate([o, priv]), a, lp, ret, i == len(obs_l) - 1))
    return out, r.recovered


def actor_loss_and_grads(policy: StepPolicy, on: np.ndarray, act: np.ndarray, old_lp: np.ndarray, adv: np.ndarray,
                         cfg: RLConfig) -> tuple[float, list[np.ndarray], np.ndarray]:
    """PPO clipped-surrogate loss (with entropy bonus) and its gradients w.r.t. actor params and log_std."""
    mu, acts = policy.actor.forward(on)
    std = np.exp(policy.log_std)
    z = (act - mu) / std
    lp = -0.5 * np.sum(z ** 2 + 2 * policy.log_std + LOG2PI, axis=1)
    ratio = np.exp(lp - old_lp)
    unclipped = ratio * adv
    clipped = np.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv
    loss = -float(np.mean(np.minimum(unclipped, clipped))) - cfg.ent_coef * float(np.sum(policy.log_std))
    use = (unclipped <= clipped).astype(float)  # gradient flows where the unclipped term is the min
    dlp = -(use * ratio * adv) / len(adv)  # d(loss)/d logp
    g_mu = dlp[:, None] * z / std  # d logp / d mu = z / std
    g_logstd = np.sum(dlp[:, None] * (z ** 2 - 1), axis=0) - cfg.ent_coef  # d logp / d log_std = z^2 - 1
    return loss, policy.actor.backward(acts, g_mu), g_logstd


def train(cfg: RLConfig = RLConfig(), robot: Humanoid = Humanoid(), log=print, policy: StepPolicy | None = None) -> tuple:
    rng = np.random.default_rng(cfg.seed)
    if policy is None:
        policy = StepPolicy(seed=cfg.seed, mode=cfg.mode)
        policy.log_std[:] = cfg.init_log_std
    ref = controller(policy, None, robot, cfg.hip_torque)[0]  # shoves scale to the analytic controller on this body
    env = {k: breaking_point(DIRECTIONS[k], ref, iters=9) for k in DIRECTIONS}
    ankle = {k: zero_step_limit(DIRECTIONS[k], ref) for k in DIRECTIONS}
    cur = Curriculum(env, rng, start=cfg.start_scale, floor=cfg.min_scale, ankle_only=ankle)
    params = [*policy.actor.params(), *policy.critic.params()]
    opt = Adam(params, lr=cfg.lr)
    opt_std = Adam([policy.log_std], lr=cfg.lr)
    history = []
    t0 = time.time()
    for it in range(cfg.iterations):
        batch, succ = [], []
        for _ in range(cfg.episodes_per_iter):
            tr, ok = _episode(policy, rng, cur, cfg, robot)
            batch += tr
            succ.append(ok)
        if not batch:
            continue
        obs = np.array([b[0] for b in batch])
        cobs = np.array([b[1] for b in batch])
        act = np.array([b[2] for b in batch])
        old_lp = np.array([b[3] for b in batch])
        ret = np.array([b[4] for b in batch])
        if not cfg.freeze_obs_norm:
            policy.obs_norm.update(obs)
        policy.crit_norm.update(cobs)
        on, cn = policy.obs_norm(obs), policy.crit_norm(cobs)
        adv = ret - policy.critic(cn)[:, 0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(batch)
        for _ in range(cfg.epochs):
            for idx in np.array_split(rng.permutation(n), max(1, n // cfg.minibatch)):
                _, g_actor, g_logstd = actor_loss_and_grads(policy, on[idx], act[idx], old_lp[idx], adv[idx], cfg)
                v, cacts = policy.critic.forward(cn[idx])
                g_v = cfg.vf_coef * 2 * (v[:, 0] - ret[idx])[:, None] / len(idx)
                grads = [*g_actor, *policy.critic.backward(cacts, g_v)]
                opt.step(clip_grads(grads, cfg.max_grad_norm))
                opt_std.step([g_logstd])
                np.clip(policy.log_std, -2.5, 0.0, out=policy.log_std)  # in place: Adam holds this array
        rate = float(np.mean(succ))
        history.append({"iteration": it + 1, "success": round(rate, 3), "shove_scale": round(cur.scale, 3),
                        "decisions": n, "std": [round(float(x), 3) for x in np.exp(policy.log_std)]})
        log(f"  iter {it + 1:>3}  success {rate:5.1%}  shove scale {cur.scale:4.2f}  decisions {n:4d}  "
            f"std {np.exp(policy.log_std).round(2)}  ({time.time() - t0:.0f} s)")
    return policy, history


def envelope_with(stepper, robot: Humanoid = Humanoid(), cond: Conditions = Conditions(), iters: int = 12,
                  slot: str = "stepper") -> dict:
    return {k: _bisect(lambda j, d=d: recover(j, d, robot, cond, explain_slip=False, **{slot: stepper}).recovered, 200.0, iters)
            for k, d in DIRECTIONS.items()}


def paired_job_odds(stepper, trials: int = 150, seed: int = 0, robot: Humanoid = Humanoid(), slot: str = "stepper") -> dict:
    """Analytic vs learned on the same body and the same sampled shifts per job: fixed / broken and a sign test."""
    out, fixed_all, broken_all = {}, 0, 0
    for job, prof in JOBS.items():
        rng = job_rng(job, seed)
        base_ok, new_ok = [], []
        for _ in range(trials):
            cond, imp, ang = prof.sample(rng)
            base_ok.append(recover(imp, ang, robot, cond, explain_slip=False).recovered)
            new_ok.append(recover(imp, ang, robot, cond, explain_slip=False, **{slot: stepper}).recovered)
        b, nw = np.array(base_ok), np.array(new_ok)
        fixed, broken = int(np.sum(~b & nw)), int(np.sum(b & ~nw))
        fixed_all += fixed
        broken_all += broken
        out[job] = {"analytic_failure_rate": round(float(np.mean(~b)), 4), "learned_failure_rate": round(float(np.mean(~nw)), 4),
                    "fixed": fixed, "broken": broken}
    return {"trials_per_job": trials, "jobs": out, "fixed": fixed_all, "broken": broken_all,
            "p_value": round(sign_test_p(fixed_all, broken_all), 4)}


def evaluate(policy: StepPolicy, trials: int = 150, robot: Humanoid = Humanoid(), attack: bool = True,
             hip_torque: float = 120.0) -> dict:
    """The learned policy against the analytic controller on the same body (with the hip, in "hip" mode)."""
    f = policy.deterministic()
    rob, kw = controller(policy, f, robot, hip_torque)
    slot = next(iter(kw))
    out = {"mode": policy.mode,
           "envelope": {"analytic": {k: breaking_point(d, rob) for k, d in DIRECTIONS.items()},
                        "learned": envelope_with(f, rob, slot=slot)},
           "jobs": paired_job_odds(f, trials=trials, robot=rob, slot=slot)}
    if policy.mode == "hip":
        out["envelope"]["no_hip"] = {k: breaking_point(d, robot) for k, d in DIRECTIONS.items()}
    if policy.mode == "scratch":  # where learning started: a policy that only steps in place
        out["envelope"]["in_place"] = envelope_with(lambda obs: -obs[8:10], robot)
    if attack and policy.mode != "hip":  # the attack perturbs the footstep slot; a hip policy has none
        out["attack"] = observation_attack(policy, robot=robot)
        out["shield"] = shield_report(policy, robot=robot, trials=trials)
        out["ood"] = ood_sweep(policy, robot=robot)
        out["estimate"] = estimate_attack(policy, robot=robot)
        out["holes"] = hole_scan(policy.deterministic(), robot=robot)
    return out


def fdl(e: dict) -> str:
    """Front / diagonal / side breaking points, for the text reports."""
    return f"{e['front']:4.0f} / {e['front-left']:3.0f} / {e['left']:3.0f}"


def to_text(ev: dict) -> str:
    a, l_ = ev["envelope"]["analytic"], ev["envelope"]["learned"]
    what = {"residual": "residual stepping", "scratch": "stepping (no analytic step)", "hip": "hip strategy"}
    lines = [f"Learned {what.get(ev.get('mode', 'residual'), 'policy')} vs the analytic capture-point controller", "",
             "  push envelope (N·s)   " + "  ".join(f"{k:>11s}" for k in a),
             "  analytic              " + "  ".join(f"{v:>11.0f}" for v in a.values()),
             "  learned               " + "  ".join(f"{v:>11.0f}" for v in l_.values()), ""]
    j = ev["jobs"]
    lines.append(f"  jobs ({j['trials_per_job']} paired shifts each): fixed {j['fixed']}, broken {j['broken']}, "
                 f"sign test p = {j['p_value']}")
    for name, r in j["jobs"].items():
        lines.append(f"    {name:30s} analytic {r['analytic_failure_rate']:6.1%}  learned {r['learned_failure_rate']:6.1%}  "
                     f"(+{r['fixed']} / -{r['broken']})")
    if "attack" in ev:
        at = ev["attack"]
        lines += ["", (f"  errors in the network's inputs (front / diagonal / side N·s; the analytic controller, which reads "
                       f"the clean estimate, holds {fdl(at['analytic'])})")]
        for r in at["rows"]:
            lines.append(f"    ±{r['eps']:.2f}   random {fdl(r['random'])}   adversarial {fdl(r['adversarial'])}")
    if "shield" in ev:
        sh = ev["shield"]
        e, sj, at = sh["envelope"], sh["jobs"], sh["attack"]
        lines += ["", (f"  shielded (analytic fallback beyond {sh['tolerance_m'] * 100:.0f} cm): learned authority "
                       f"{sh['authority']:.1%} of job footsteps, envelope {fdl(e)} N·s, jobs +{sj['fixed']} / "
                       f"-{sj['broken']}, adversarial ±{at['eps']:.2f}: {fdl(at['adversarial'])}, random {fdl(at['random'])}")]
    if "ood" in ev:
        lines += ["", "  out of the training range (front / side N·s; * = outside it): analytic | learned | shielded"]
        for axis, rows in ev["ood"].items():
            for r in rows:
                cell = " | ".join(f"{r[k]['front']:4.0f} / {r[k]['left']:3.0f}" for k in ("analytic", "learned", "shielded"))
                lines.append(f"    {axis:11s} {r['value']:5.1f}{' ' if r['in_training_range'] else '*'}  {cell}")
    if "estimate" in ev:
        lines += ["", "  errors in the state estimate, first fall (front / diagonal / side N·s): analytic | learned | shielded"]
        if "clean" in ev["estimate"]:
            lines.append(f"    {'none':18s} " + " | ".join(fdl(ev["estimate"]["clean"][k]) for k in ("analytic", "learned", "shielded")))
        for r in ev["estimate"]["rows"]:
            what = f"underestimate {r['size']:.0%}" if r["kind"] == "underestimate" else f"noise ±{r['size'] * 100:.0f} cm"
            lines.append(f"    {what:18s} " + " | ".join(fdl(r[k]) for k in ("analytic", "learned", "shielded")))
    if "holes" in ev:
        lines += ["", "  holes (falls below the largest shove survived, 0.5 N·s scan):"]
        for d, h in ev["holes"].items():
            iv = ", ".join(f"{a:.1f}–{b:.1f}" for a, b in h["holes"]) or "none"
            lines.append(f"    {d:11s} survives up to {h['largest_survived']:.1f} N·s; falls at {iv}")
    return "\n".join(lines)


def save_eval(ev: dict, history: list, path: str | Path, episodes_per_iteration: int | None = None,
              other_modes: dict | None = None) -> None:
    method = "imitation" if any("round" in h for h in history) else "rl"  # imitation histories log DAgger rounds
    out = {"evaluation": ev, "training": history, "method": method}
    if episodes_per_iteration:
        out["episodes_per_iteration"] = episodes_per_iteration
    if other_modes:
        out["other_modes"] = other_modes  # summaries of the other learned controllers, for the record
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------------------------------------
# Adversarial observations. Learned legged controllers can be knocked over by small, well-chosen errors in
# what they observe, even on flat ground (Shi et al., RSS 2024, arXiv:2405.12424). Breakpoint asks the same
# question of the learned stepper: an attacker may shift each measured quantity by at most `eps` (in the
# observation's own units: metres, m/s) and does so in the direction that most shortens the step the policy
# takes (a fast-gradient-sign attack, with the gradient taken by finite differences). The analytic
# controller does not read this observation, so the comparison isolates what the learned part adds.

ATTACKABLE = slice(0, 6)  # CoM position, velocity and the estimated capture point; not counters or the analytic step


def fgsm_observation(policy: StepPolicy, obs: np.ndarray, eps: float, h: float = 1e-4) -> np.ndarray:
    """The observation, perturbed within ±eps on the attackable inputs, that most shortens the policy's step."""
    step_dir = obs[8:10] / (np.linalg.norm(obs[8:10]) + 1e-9)  # the analytic step direction

    def along(o: np.ndarray) -> float:  # how far the final step reaches along that direction
        return float((o[8:10] + policy.residual(policy.mean(o), o)) @ step_dir)

    grad = np.zeros_like(obs)
    for i in range(ATTACKABLE.start, ATTACKABLE.stop):
        e = np.zeros_like(obs)
        e[i] = h
        grad[i] = (along(obs + e) - along(obs - e)) / (2 * h)
    attacked = obs.copy()
    attacked[ATTACKABLE] -= eps * np.sign(grad[ATTACKABLE])  # shorten the step
    return attacked


def adversarial_stepper(policy: StepPolicy, eps: float, h: float = 1e-4):
    """The learned stepper, but fed observations perturbed (within ±eps) to shrink its step."""

    def stepper(obs: np.ndarray) -> np.ndarray:
        return policy.residual(policy.mean(fgsm_observation(policy, obs, eps, h)), obs)

    return stepper


def noisy_stepper(policy: StepPolicy, eps: float, seed: int = 0):
    """The same budget spent as uniform random sensor noise, for comparison."""
    rng = np.random.default_rng(seed)

    def stepper(obs: np.ndarray) -> np.ndarray:
        o = obs.copy()
        o[ATTACKABLE] += rng.uniform(-eps, eps, size=6)
        return policy.residual(policy.mean(o), obs)

    return stepper


# ---------------------------------------------------------------------------------------------------------
# Runtime assurance (the Simplex architecture: Sha, 2001; Seto et al., 1998). A learned controller is allowed
# to act only while a simple, verified monitor accepts its command; otherwise a trusted fallback takes over.
# Here the monitor compares the learned footstep with the analytic capture-point footstep (which the robot
# computes anyway, from its own state estimate) and hands control to the analytic step whenever the two
# disagree by more than `tol` metres. The learned policy keeps authority where it agrees with physics, and an
# observation attack can move the footstep by at most `tol` before the fallback takes it back.

SHIELD_TOL = 0.10  # metres between the learned and analytic footsteps


def reach_clip(step: np.ndarray, robot: Humanoid = Humanoid()) -> np.ndarray:
    """The footstep the robot can actually take (recover() applies the same leg and lateral reach limits)."""
    step = np.asarray(step, dtype=float)
    n = float(np.linalg.norm(step))
    step = step * (robot.max_step / n) if n > robot.max_step else step.copy()
    step[1] = float(np.clip(step[1], -robot.max_lateral_step, robot.max_lateral_step))
    return step


def shielded(stepper, tol: float = SHIELD_TOL, log: list | None = None, robot: Humanoid = Humanoid()):
    """Wrap a footstep-correction stepper: if the step it leads to lands more than tol from the analytic step
    (both after the reach limits), fall back to the analytic step (a zero correction)."""

    def f(obs: np.ndarray) -> np.ndarray:
        corr = np.asarray(stepper(obs), dtype=float)
        ok = float(np.linalg.norm(reach_clip(obs[8:10] + corr, robot) - reach_clip(obs[8:10], robot))) <= tol
        if log is not None:
            log.append(ok)
        return corr if ok else np.zeros(2)

    return f


def shield_report(policy: StepPolicy, robot: Humanoid = Humanoid(), trials: int = 150, tol: float = SHIELD_TOL,
                  attack_eps: float = 0.02) -> dict:
    """The learned stepper behind the shield: its envelope, how often it keeps authority, paired job odds, and
    its breaking points under the same adversarial observation error as the unshielded attack."""
    log: list[bool] = []
    f = shielded(policy.deterministic(), tol, log, robot)
    env = envelope_with(f, robot)
    log.clear()
    jobs = paired_job_odds(f, trials=trials, robot=robot)
    authority = float(np.mean(log)) if log else 0.0  # share of footsteps on job shifts the learned policy chose
    att = observation_attack(policy, eps_list=(attack_eps,), robot=robot, shield=tol)["rows"][0]
    return {"tolerance_m": tol, "envelope": env, "authority": round(authority, 3), "jobs": jobs, "attack": att}


def observation_attack(policy: StepPolicy, eps_list=(0.0, 0.02, 0.05, 0.1), directions=("front", "left", "front-left"),
                       robot: Humanoid = Humanoid(), iters: int = 10, shield: float | None = None) -> dict:
    """Breaking points under adversarial vs random observation errors of growing size (optionally shielded)."""
    rows = []
    wrap = (lambda g: shielded(g, shield, robot=robot)) if shield is not None else (lambda g: g)
    for eps in eps_list:
        adv = wrap(adversarial_stepper(policy, eps) if eps else policy.deterministic())
        rnd = wrap(noisy_stepper(policy, eps) if eps else policy.deterministic())
        rows.append({"eps": eps,
                     "adversarial": {d: _bisect(lambda j, d=d, s=adv: recover(j, DIRECTIONS[d], robot, stepper=s, explain_slip=False).recovered, 200.0, iters)
                                     for d in directions},
                     "random": {d: _bisect(lambda j, d=d, s=rnd: recover(j, DIRECTIONS[d], robot, stepper=s, explain_slip=False).recovered, 200.0, iters)
                                for d in directions}})
    analytic = {d: breaking_point(DIRECTIONS[d], robot, iters=iters) for d in directions}
    return {"analytic": analytic, "rows": rows}


# ---------------------------------------------------------------------------------------------------------
# Out-of-distribution audit. A learned controller is only trained on the conditions its domain randomisation
# covers (here the job profiles: payload 0-25 kg, friction 0.3-0.9). Physics-based controllers degrade
# gracefully past that range because their model still holds; whether a learned one does is an empirical
# question, and the one that matters when a robot is first sent to a job its training did not anticipate.

OOD_AXES = {"payload_kg": (0.0, 10.0, 20.0, 30.0, 40.0), "friction": (0.8, 0.5, 0.3, 0.2)}
TRAINED_RANGE = {"payload_kg": (0.0, 25.0), "friction": (0.3, 0.9)}


def ood_sweep(policy: StepPolicy, robot: Humanoid = Humanoid(), directions=("front", "left"), iters: int = 10,
              axes: dict = OOD_AXES, tol: float = SHIELD_TOL) -> dict:
    """Breaking points of the analytic, learned and shielded controllers as one condition leaves the trained range."""
    det = policy.deterministic()
    ctrl = {"analytic": None, "learned": det, "shielded": shielded(det, tol, robot=robot)}
    out = {}
    for axis, values in axes.items():
        rows = []
        for v in values:
            cond = Conditions(**{axis: v})
            row = {"value": v, "in_training_range": TRAINED_RANGE[axis][0] <= v <= TRAINED_RANGE[axis][1]}
            for name, f in ctrl.items():
                kw = {} if f is None else {"stepper": f}
                row[name] = {d: _bisect(lambda j, d=d, kw=kw, c=cond: recover(j, DIRECTIONS[d], robot, c, explain_slip=False,
                                                                                 **kw).recovered, 200.0, iters)
                             for d in directions}
            rows.append(row)
        out[axis] = rows
    return out


def footstep_basin(direction: str, fraction: float, robot: Humanoid = Humanoid(), grid: int = 45) -> dict:
    """How many fixed footsteps (stance-relative, on a grid over the leg's reach) recover a shove of `fraction`
    of the analytic controller's breaking point: the size of the target a learner has to find."""
    deg = DIRECTIONS[direction]
    imp = breaking_point(deg, robot) * fraction
    g = np.linspace(-robot.max_step, robot.max_step, grid)
    pts = [np.array([x, y]) for x in g for y in g if math.hypot(x, y) <= robot.max_step]
    ok = sum(recover(imp, deg, robot, stepper=lambda o, v=v: v - o[8:10], explain_slip=False).recovered for v in pts)
    return {"direction": direction, "impulse": imp, "footsteps": len(pts), "saving": int(ok), "share": ok / len(pts)}


# ---------------------------------------------------------------------------------------------------------
# Corrupt the state estimate itself (the capture point the robot believes in), which the analytic controller,
# the learned stepper's capture-point input and the shield's reference all read. Two kinds of error:
#   * "underestimate": the estimator reports the capture point a fraction k closer to the support foot than
#     it is (it underestimates how far the robot is falling); for the analytic ankle controller this is a CoP
#     gain of 1-k on the capture point, which is unstable on its own, so it measures a design choice too;
#   * "noise": uniform random error of +-eps metres on each axis, fresh every 2 ms tick, over several draws.
# Not a level playing field: the learned stepper also reads the true current centre-of-mass position and
# velocity (obs[0:4]), which this error does not touch. Under these errors surviving a shove does not imply
# surviving every smaller one, so instead of a bisected "breaking point" each cell is the smallest shove on a
# grid that topples the robot (the first fall), with an 8 s horizon; for noise, the median over draws.

EST_GRID = tuple(range(2, 202, 4))  # N·s


def first_fall(ok, grid=EST_GRID) -> float:
    """Smallest shove on the grid that is not recovered (the grid's end + 4 if every shove is)."""
    for j in grid:
        if not ok(float(j)):
            return float(j)
    return float(grid[-1] + 4)


def estimate_attack(policy: StepPolicy, fractions=(0.1, 0.2), noise=(0.02, 0.05),
                    directions=("front", "front-left", "left"), robot: Humanoid = Humanoid(),
                    tol: float = SHIELD_TOL, draws: int = 5, horizon_s: float = 8.0) -> dict:
    det = policy.deterministic()
    ctrl = {"analytic": {}, "learned": {"stepper": det}, "shielded": {"stepper": shielded(det, tol, robot=robot)}}

    def falls(make_err, kw):
        def ok(j, d):
            return recover(j, DIRECTIONS[d], robot, explain_slip=False, estimate_error=make_err(), horizon_s=horizon_s,
                           **kw).recovered
        return {d: first_fall(lambda j, d=d: ok(j, d)) for d in directions}

    rows = []
    for k in fractions:
        rows.append({"kind": "underestimate", "size": k,
                     **{name: falls(lambda k=k: (lambda dv: -k * dv), kw) for name, kw in ctrl.items()}})
    for e in noise:
        row = {"kind": "noise", "size": e, "draws": draws}
        for name, kw in ctrl.items():
            per = []
            for seed in range(draws):
                def make(e=e, seed=seed):
                    rng = np.random.default_rng(seed)
                    return lambda _dv: rng.uniform(-e, e, size=2)
                per.append(falls(make, kw))
            row[name] = {d: float(np.median([p[d] for p in per])) for d in directions}
            row[name + "_range"] = {d: [min(p[d] for p in per), max(p[d] for p in per)] for d in directions}
        rows.append(row)
    clean = {name: falls(lambda: None, kw) for name, kw in ctrl.items()}
    return {"statistic": "first fall on a 2-198 N·s grid (4 N·s steps), 8 s horizon", "clean": clean, "rows": rows}


def hole_scan(stepper, robot: Humanoid = Humanoid(), directions=("front", "front-left", "left", "rear"),
              step: float = 0.5, hi: float = 120.0) -> dict:
    """Every shove from `step` to `hi` N·s in `step` increments: the largest one survived, and the intervals
    below it where the controller falls anyway (holes a bisected envelope steps over)."""
    kw = {} if stepper is None else {"stepper": stepper}
    out = {}
    for d in directions:
        grid = np.arange(step, hi, step)
        ok = [recover(float(j), DIRECTIONS[d], robot, explain_slip=False, **kw).recovered for j in grid]
        last = max((float(g) for g, o in zip(grid, ok) if o), default=0.0)
        holes, start = [], None
        for g, o in zip(grid, ok):
            if g > last:
                break
            if not o and start is None:
                start = float(g)
            if o and start is not None:
                holes.append([start, float(g) - step])
                start = None
        out[d] = {"largest_survived": last, "holes": holes}
    return out
