"""How early can a fall be predicted? A learned fall predictor and its lead time at a fixed false-alarm rate.

The hazard log's mitigation for a biped that cannot recover is "detect early and trigger a protective
stop". Whether that works depends on lead time: how long before the fall the alarm fires, at a false-alarm
rate operators will tolerate. Learned fall predictors trade one against the other (Kalyanakrishnan and
Goswami, AAAI 2010); a recent GRU predictor reports about 410 ms of lead time below 0.1% false alarms
(SafeFall, arXiv:2511.18509).

Here the data are simulated recoveries drawn from the job profiles. Every 20 ms a predictor sees what a
robot could estimate (centre of mass and capture point relative to the support foot, their speed, steps
taken) and says "falling" or not. Two predictors are compared on held-out episodes:

* a hand-written rule: alarm when the capture point is further than ``d`` from the support foot;
* a logistic-regression predictor trained on the simulated states (labels: this episode ends in a fall).

For each alarm threshold: the false-alarm rate (share of episodes that recover but raise an alarm) and,
on falls, the share caught and the median lead time (fall time minus first alarm).

Choosing the threshold on the same episodes that report its false-alarm rate flatters it. The alarm
threshold the lab ships is instead set by split conformal prediction (Vovk et al. 2005; Angelopoulos and
Bates, arXiv:2107.07511) on a separate calibration set of recovered episodes: with ``n`` of them, the
threshold just above the ``ceil((n+1)(1-a))``-th smallest per-episode peak score guarantees a false-alarm
probability of at most ``a`` on a new episode from the same distribution, with no assumption about the
model. The held-out test set then checks the guarantee and measures what it costs in catches and lead time.
"""

from __future__ import annotations

import math

import numpy as np

from .humanoid import JOBS, G, Humanoid, effective, job_rng, recover

FEATURES = ("cp_dx", "cp_dy", "cp_dist", "com_dx", "com_dy", "cp_speed", "steps", "time")


def _features(rec, robot: Humanoid, cond) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample features (every 10 ticks = 20 ms) and their times, from a recorded recovery."""
    z, _, _ = effective(robot, cond)
    w = math.sqrt(G / z)
    rows, times = [], []
    prev_cp = None
    for (t, cx, cy), (_, px, py) in zip(rec.com, rec.capture):
        feet = [f for f in rec.footsteps if f[0] <= t + 1e-9]
        sx, sy = (feet[-1][1], feet[-1][2]) if feet else (0.0, 0.0)
        dx, dy = px - sx, py - sy
        cp = np.array([px, py])
        speed = 0.0 if prev_cp is None else float(np.linalg.norm(cp - prev_cp)) / 0.02
        prev_cp = cp
        # magnitudes, not signs: a shove from the left and from the right are the same problem
        rows.append([abs(dx), abs(dy), math.hypot(dx, dy), abs(cx - sx), abs(cy - sy), speed / w, float(len(feet)), t])
        times.append(t)
    return np.array(rows), np.array(times)


def dataset(episodes_per_job: int = 120, seed: int = 0, robot: Humanoid = Humanoid()) -> list[dict]:
    """Recorded recoveries from every job (biped), keeping only episodes with a shove."""
    out = []
    for job, prof in JOBS.items():
        rng = job_rng(job, seed + 7)
        n = 0
        while n < episodes_per_job:
            cond, imp, ang = prof.sample(rng)
            if imp <= 0 or cond.floor_step_m > robot.max_step_up:
                continue
            imp *= 1.3  # bias toward the edge so there are enough falls to learn from
            r = recover(imp, ang, robot, cond, record=True)
            if not r.com:
                continue
            x, t = _features(r, robot, cond)
            out.append({"job": job, "x": x, "t": t, "fell": not r.recovered, "fall_time": r.time_s})
            n += 1
    return out


def _standardise(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def train_logistic(episodes: list[dict], l2: float = 1e-3, iters: int = 400, lr: float = 0.5) -> dict:
    """Logistic regression on states (label = the episode falls), states after the fall excluded."""
    xs = np.concatenate([e["x"] for e in episodes])
    ys = np.concatenate([np.full(len(e["x"]), float(e["fell"])) for e in episodes])
    mean, std = xs.mean(0), xs.std(0) + 1e-9
    xn = _standardise(xs, mean, std)
    pos = max(ys.mean(), 1e-3)
    sw = np.where(ys > 0.5, 0.5 / pos, 0.5 / (1 - pos))  # balance the classes
    w, b = np.zeros(xn.shape[1]), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(xn @ w + b)))
        g = sw * (p - ys)
        w -= lr * (xn.T @ g / len(ys) + l2 * w)
        b -= lr * float(g.mean())
    return {"w": w, "b": b, "mean": mean, "std": std}


def logistic_scores(model: dict, x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(_standardise(x, model["mean"], model["std"]) @ model["w"] + model["b"])))


def tradeoff(episodes: list[dict], score_fn, thresholds) -> list[dict]:
    """False-alarm rate, catch rate and median lead time for each alarm threshold."""
    rows = []
    for th in thresholds:
        false_alarms = caught = 0
        leads = []
        n_ok = sum(not e["fell"] for e in episodes)
        n_fall = sum(e["fell"] for e in episodes)
        for e in episodes:
            s = score_fn(e["x"])
            fire = np.flatnonzero(s >= th)
            if e["fell"]:
                if fire.size:
                    caught += 1
                    leads.append(e["fall_time"] - e["t"][fire[0]])
            elif fire.size:
                false_alarms += 1
        rows.append({"threshold": float(th), "false_alarm_rate": false_alarms / max(n_ok, 1),
                     "catch_rate": caught / max(n_fall, 1),
                     "median_lead_ms": float(np.median(leads) * 1000) if leads else 0.0})
    return rows


def at_false_alarm(rows: list[dict], max_far: float) -> dict:
    """Among thresholds within the false-alarm budget, the one that catches the most falls (then the longest lead)."""
    ok = [r for r in rows if r["false_alarm_rate"] <= max_far]
    return max(ok, key=lambda r: (r["catch_rate"], r["median_lead_ms"])) if ok else {}


def conformal_threshold(calibration: list[dict], score_fn, alpha: float) -> float:
    """Split-conformal alarm threshold: P(a new recovering episode raises an alarm) <= alpha.

    The per-episode nonconformity score is the episode's peak alarm score. An alarm fires when a score
    reaches the threshold, so the threshold sits just above the k-th smallest calibration peak,
    k = ceil((n + 1)(1 - alpha)); if k > n no finite threshold carries the guarantee.
    """
    peaks = np.sort([float(np.max(score_fn(e["x"]))) for e in calibration if not e["fell"]])
    n = len(peaks)
    k = math.ceil((n + 1) * (1 - alpha))
    return math.inf if k > n else float(np.nextafter(peaks[k - 1], math.inf))


def compare(episodes_per_job: int = 120, seed: int = 0) -> dict:
    eps = dataset(episodes_per_job, seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(eps))
    a, b = len(eps) // 2, len(eps) * 3 // 4
    train_eps, cal_eps, test_eps = ([eps[i] for i in idx[:a]], [eps[i] for i in idx[a:b]], [eps[i] for i in idx[b:]])
    model = train_logistic(train_eps)
    rule = tradeoff(test_eps, lambda x: x[:, 2], np.linspace(0.05, 1.5, 59))
    learned = tradeoff(test_eps, lambda x: logistic_scores(model, x), np.linspace(0.05, 0.995, 96))
    out = {"episodes": {"train": len(train_eps), "calibration": len(cal_eps), "test": len(test_eps),
                        "calibration_recovered": sum(not e["fell"] for e in cal_eps),
                        "test_falls": sum(e["fell"] for e in test_eps)},
           "features": list(FEATURES), "weights": dict(zip(FEATURES, (float(v) for v in model["w"] / model["std"]))),
           "budgets": {}}
    # "budgets": the best threshold chosen with hindsight on the test set (an upper bound on what is achievable)
    for far in (0.01, 0.05, 0.10):
        out["budgets"][f"{far:.0%}"] = {"rule": at_false_alarm(rule, far), "learned": at_false_alarm(learned, far)}
    # "conformal": thresholds fixed on the calibration set before the test set is looked at
    scorers = {"rule": lambda x: x[:, 2], "learned": lambda x: logistic_scores(model, x)}
    out["conformal"] = {}
    for far in (0.01, 0.05, 0.10):
        row = {}
        for name, fn in scorers.items():
            th = conformal_threshold(cal_eps, fn, far)
            row[name] = tradeoff(test_eps, fn, [th])[0] if math.isfinite(th) else {}
        out["conformal"][f"{far:.0%}"] = row
    # everything the browser lab needs to run the predictor live (site/assets/humanoid-page.js)
    th = conformal_threshold(cal_eps, scorers["learned"], 0.01)
    out["model"] = {"w": model["w"].tolist(), "b": float(model["b"]), "mean": model["mean"].tolist(),
                    "std": model["std"].tolist(), "threshold": th if math.isfinite(th) else None,
                    "threshold_rule": "split conformal, false alarms <= 1%"}
    return out


def to_text(c: dict) -> str:
    e = c["episodes"]
    lines = [(f"Fall prediction · {e['train']} training, {e.get('calibration', 0)} calibration and {e['test']} held-out "
              f"episodes ({e['test_falls']} falls held out)"), "",
             f"  {'false alarms ≤':16s} {'capture-point rule':>34s}   {'learned (logistic)':>34s}"]
    for far, b in c["budgets"].items():
        def cell(r):
            return f"caught {r['catch_rate']:5.1%}, lead {r['median_lead_ms']:4.0f} ms" if r else "no threshold fits"
        lines.append(f"  {far:16s} {cell(b['rule']):>34s}   {cell(b['learned']):>34s}")
    lines.append("  (above: thresholds picked with hindsight on the test set, an optimistic bound)")
    if "conformal" in c:
        lines += ["", (f"  thresholds fixed in advance by split conformal calibration ({e['calibration_recovered']} recovered "
                       "calibration episodes); measured on the held-out test set:")]
        for far, b in c["conformal"].items():
            def cell2(r):
                return (f"FAR {r['false_alarm_rate']:4.1%}, caught {r['catch_rate']:5.1%}, {r['median_lead_ms']:4.0f} ms"
                        if r else "too few calibration episodes")
            lines.append(f"  {far:16s} {cell2(b['rule']):>34s}   {cell2(b['learned']):>34s}")
    return "\n".join(lines)
