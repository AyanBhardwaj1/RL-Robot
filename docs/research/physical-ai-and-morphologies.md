# Physical AI and robot morphologies: what Breakpoint models, and why

Short research notes behind the bodies and stresses in the humanoid lab. Every claim below is either
measured in this repository (with the command that reproduces it) or cited.

## Bodies

| Body | How it recovers from a shove | What stops it | In Breakpoint |
|---|---|---|---|
| Walking biped | Ankle torque, then capture-point stepping | Side shoves (the swing leg cannot cross the loaded one), slips, reach | `Humanoid` in `breakpoint/humanoid.py` |
| Wheeled base | Drives under its capture point | Any step taller than a threshold (2.5 cm) | `WheeledBase()` |
| Wheel-legged hybrid (four legs, a wheel at each foot) | Drives under its capture point; legs lift it onto steps | Steps over 15 cm | `WHEEL_LEGGED` |
| Quadruped (learned policy) | Whatever the PPO policy learned | Measured per axis by the breaking-point audit | `breakpoint/env.py`, MuJoCo |

The 15 cm step-up for the hybrid matches published learned stair climbing on a wheel-legged robot: an RL
policy climbed 15 cm steps blind, inferring the step from proprioception ([arXiv:2402.06143](https://arxiv.org/pdf/2402.06143)).
Balance-based controllers on 12-DoF wheel-legged robots have climbed far higher obstacles (0.36 m,
[arXiv:2109.09934](https://arxiv.org/pdf/2109.09934)), so 15 cm is a conservative, learned-controller figure.

Not modelled yet: a two-wheeled self-balancing body (it is a pendulum on wheels with no static footprint
fore and aft, and needs its own controller model).

**Mobile manipulation, first step.** A tote held further out shifts the combined centre of mass forward
(`python -m breakpoint humanoid --payload 20 --reach 0.45`, and the "Held this far out" slider). With
20 kg, moving it from 20 to 40 cm makes shoves from the front easier to survive and shoves from behind
harder (87 → 74 N·s). The model holds the body still rather than leaning back, so the slider stops at
40 cm (safe up to the 25 kg maximum), and the CLI refuses a load and reach that would put the standing
centre of mass past the foot.

## Stresses that come from the AI, not the floor

**Action chunking.** Vision-language-action models and diffusion or flow policies usually emit a chunk of
future actions and run it open-loop. That makes motion smooth, but a shove that lands mid-chunk is not
answered until the policy acts on a new observation. Real-time chunking generates the next chunk while the
current one runs and switches as soon as it is ready, which keeps the robot reactive under inference delay
([Black, Galliker and Levine, NeurIPS 2025, arXiv:2506.07339](https://arxiv.org/abs/2506.07339)).

`python -m breakpoint chunking` turns each scheme into a reaction delay and reads the cost off the push
envelope (biped, 50 ms inference). A synchronous loop observes, infers for 50 ms and runs the chunk, so a
shove at the worst moment waits a whole cycle plus inference. Read the table as *if the chunked policy
closes the balance loop itself*: real humanoid stacks usually keep a fast balance controller underneath,
which a chunk does not delay. It measures the first reaction only; afterwards the model re-plans every tick
(optimistic) and has no joint stiffness while it waits (pessimistic).

| Scheme | Wait for a shove at the worst moment | Front / side shove survived |
|---|---|---|
| No delay at all | 0 ms | 92 / 44 N·s |
| Synchronous, 100 ms chunks | 200 ms | 49 / 23 N·s |
| Synchronous, 400 ms chunks | 500 ms | 19 / 9 N·s |
| Real-time chunking | 100 ms | 67 / 32 N·s |

The wheel-legged hybrid loses far less (95 → 44 N·s from the front at 400 ms chunks), because its drive
can correct late without needing a foot placed in time. The model measures reaction delay only; it says
nothing about the smoothness at chunk boundaries that real-time chunking also fixes.

**Teleoperation lag** is the same mechanism with a human in the loop; `python -m breakpoint episodes`
tags recorded demonstrations whose lag or near-falls would teach a policy the wrong thing.

## Learning to step: reinforcement learning for the humanoid

`python -m breakpoint humanoid-rl` trains a stepping policy with PPO (numpy, the same MLP and Adam as the
quadruped lab) using the current recipe for learned humanoid balance:

- **Residual on an analytic controller.** The policy adds a correction to the capture-point footstep
  (Missura and Behnke 2014 found an analytic initialisation helps learned foot placement; Egle et al. 2024
  use RL to adapt a model-based step planner). Leg and lateral reach still clip the result, so it cannot
  command an impossible step.
- **Asymmetric actor-critic.** The actor sees what a robot can measure; the critic also sees privileged
  simulation facts (payload, friction, lag, strength, slope, the shove), as in recent sim-to-real
  humanoid work ([arXiv:2603.08619](https://arxiv.org/pdf/2603.08619), [arXiv:2509.12858](https://arxiv.org/pdf/2509.12858)).
- **Domain randomisation** from the job profiles, and an **adaptive, adversarial curriculum**: shove size
  follows a moving average of success and an adversary favours the directions the policy handles worst
  ([arXiv:2404.14405](https://arxiv.org/pdf/2404.14405.pdf), [arXiv:2510.13358](https://arxiv.org/html/2510.13358)).

**Finding: in this model the residual has nothing to win, and the audit proves it.** Two residual runs
(12,800 episodes each, different noise and learning rates) learned corrections of 1–2.5 cm that flip
none of 750 paired job shifts (0 fixed, 0 broken). The reason is physical: on a side shove every step
already lands at the 40 cm lateral-reach limit, and a fixed overshoot or earlier stepping changes nothing
(checked by hand). The limits come from reach and the three-step budget, which no footstep decision can
beat. Learned balancers in the literature beat capture-point limits by 11–20% ([Yu et al., arXiv:1809.02074](https://arxiv.org/pdf/1809.02074))
because they use whole-body effects (hip strategy, arm swing, angular momentum) that a point-mass pendulum
does not have. Adding those is the way to give a learned policy something to learn.

### Learning to step from scratch, and two curriculum lessons

With no analytic footstep to correct (`--mode scratch`), the policy must discover where to step. Starting
from a network that steps in place (25 N·s front and rear, 36–37 sideways: the ankle-only limits), the
first run (160 iterations x 128 episodes) learned to step forward after a shove from behind, 25 → 87 N·s,
95% of the analytic controller, but stayed at stepping-in-place levels in the other directions, and in the
jobs it loses 52 shifts the analytic controller saves. Two curriculum lessons came out of it:

1. **One shared shove scale starves hard directions.** The curriculum kept a single scale relative to the
   analytic breaking point in each direction; where the policy was weak, every shove failed and produced
   nothing to learn from. Fix: a scale per direction.
2. **A per-direction scale with a low floor starves them differently.** Shrunk to 0.2 x the analytic limit,
   a direction gets shoves the ankles absorb, which need no step, so there is no stepping decision and no
   data: two runs then learned nothing anywhere. Fix: never draw a shove below the ankle-only limit.

A learned stepper is also fragile in a way the analytic one is not: an adversarial observation error of
2 cm (chosen by a fast-gradient-sign attack to shorten the step) cuts its front limit from 43 to 25 N·s,
while random noise of the same size does not hurt it (Shi et al. found the same for learned quadruped
controllers, [RSS 2024, arXiv:2405.12424](https://arxiv.org/pdf/2405.12424)).

### Giving the policy something to learn: the hip strategy

Real humanoids also balance by swinging the torso: a hip torque shifts the centroidal moment pivot (where
the ground force effectively acts) by tau/(m g), beyond the foot for a moment, until the torso reaches its
angle limit and must stop. This is the linear inverted pendulum plus flywheel of the original capture-point
paper (Pratt et al., 2006). The lab now models it (off by default, so earlier results are unchanged): a
bang-bang swing, accelerate then brake, timed so the torso stops at 0.4 rad, once per recovery.

| Controller (120 N·m hips) | Front | Diagonal | Side |
|---|---|---|---|
| No hip strategy | 92 | 63 | 44 |
| Analytic rule: full torque toward the capture point | 97 | 65 | 49 |
| Learned hip policy (PPO, 12,800 episodes) | 96 | 68–69 | 48–49 |

The analytic rule adds 5–11%, in the range learned whole-body balancers report over capture-point limits.
The learned hip policy matches it and beats it on the diagonals by about 5%; in the jobs it saves 3 more
shifts and loses none, which is not significant (sign test p = 0.25). The envelope gain barely reaches the
jobs (the analytic hip fixes 1 of 750 shifts) because most job failures are shoves well past 49 N·s: an
envelope and an operational odds can disagree, which is why Breakpoint reports both.

## Predicting falls

`python -m breakpoint fall-predict` trains a logistic fall predictor on simulated recoveries from every
job (features a robot could estimate: centre of mass and capture point relative to the support foot,
capture-point speed, steps, time since the shove) and compares it with a hand-written rule (alarm when the
capture point is far from the support foot).

A threshold picked on the episodes that report its false-alarm rate flatters the predictor, so the episodes
are split three ways: 300 to train, 150 to calibrate, 150 to test (68 falls). The alarm threshold is fixed
on the calibration set by split conformal prediction ([Angelopoulos and Bates, arXiv:2107.07511](https://arxiv.org/abs/2107.07511)):
with n recovered calibration episodes, the threshold just above the ceil((n+1)(1-a))-th smallest per-episode
peak score guarantees, for any model, that a new recovering episode from the same distribution raises a
false alarm with probability at most a. Measured on the untouched test set:

| False-alarm budget | Capture-point rule | Learned |
|---|---|---|
| 1% | 1.2% false alarms, catches 84%, median lead 360 ms | 1.2% false alarms, catches 91%, median lead 526 ms |
| 5% | 4.9%, 84%, 390 ms | 3.7%, 96%, 570 ms |
| 10% | 13.4%, 96%, 512 ms | 11.0%, 96%, 610 ms |

The guarantee is on average over calibration draws, so one test set can land a little above it (1 and 11
false alarms in 82 recovered test episodes, against budgets of 1% and 10%). The lab ships the 1% threshold.

Earlier warning costs false alarms, the trade-off Kalyanakrishnan and Goswami formalised
([AAAI 2010](https://ojs.aaai.org/index.php/AAAI/article/view/18815)). For scale, a recent GRU predictor on a
real humanoid reports about 410 ms of lead time below 0.1% false alarms ([SafeFall, arXiv:2511.18509](https://arxiv.org/pdf/2511.18509));
this is a far simpler simulated problem, so the numbers compare predictors here, not robots. Half a second
is enough for a protective stop or a controlled-fall behaviour (hazard H1/H6's mitigation).

## Next

- A pendulum-on-wheels model for two-wheeled self-balancing robots.
- Arm motion during a task (a moving centre of mass), not just a static reach, and the lean-back a real
  controller uses to carry a load far out.
- Chunking with the policy's own inference-time distribution (measured, not a constant).
