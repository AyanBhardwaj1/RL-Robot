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

### Learning to step from scratch: reward alone versus imitation

With no analytic footstep to correct (`--mode scratch`), the policy must discover where to step. It starts
from a network that steps in place (25 N·s front and rear, 36–37 sideways: the ankle-only limits).

**By reward alone, PPO did not learn to step.** After 250 iterations x 128 episodes (32,000 shoves) the
from-scratch policy is still at stepping-in-place levels in every direction and loses 69 of 750 job shifts
the analytic controller saves (p < 0.001). A second run with a dense reward as well (after each touchdown, a
penalty for how far the capture point ended up from the new foot) did no better: still stepping in place,
72 shifts lost. Out of its training range it is worse than useless: with a
40 kg payload it falls with no shove at all, because the load moves the capture point outside the foot
and the policy steps the wrong way. An earlier from-scratch run that seemed to learn forward stepping
(25 → 87 N·s on shoves from behind) was trained with a bug an independent review found: when the foot
slipped, the lab re-ran the shove on a grippy floor to explain the cause, and that rerun called the
training policy again, adding decisions from a different world to the batch. With the bug fixed and the
same settings, nothing was learned. The curriculum lessons from that work still hold (a shared shove scale
starves hard directions; a per-direction scale with a floor below the ankle-only limit produces no stepping
decisions), but sparse survive-or-fall reward is simply a weak signal for where to put a foot.

**Why reward alone fails here: the target is tiny.** Taking one fixed footstep on every recovery, from a
grid over the whole 55 cm reach (1,517 candidate footsteps), only 2.7% of them save a 37 N·s shove from
the front (40% of the analytic limit), 0.9% save one at 70%, 2.0% a side shove at 90%, and 0.3% a diagonal
shove at 70% (`breakpoint.humanoid_rl.footstep_basin`). That is a target about 9 cm across. The policy explores with Gaussian noise of 27 cm at the start (14–19 cm by the end)
around wherever it currently steps, starting in place, and a fall says nothing about which way the target
lies, so the survive-or-fall signal almost never points anywhere. A dense reward on where the capture point
ends up should point the way, but in the run above it did not help either. A teacher does help: it
shows the target directly.

**By imitation, the same network matches the expert in minutes.** `--mode imitate` uses the analytic
controller as a teacher. Behaviour cloning records (state, footstep) pairs from 1,200 recoveries across the
job profiles and fits the network by least squares; it never sees the analytic step as an input, and its
label is the footstep the expert actually takes, after the leg and lateral reach limits. Then DAgger
([Ross, Gordon and Bagnell, AISTATS 2011](https://arxiv.org/abs/1011.0686)) lets the cloned policy act,
labels the states it reaches with what the expert would do there, and refits on everything (4 rounds,
6,051 labelled states). Audited on the same 750 shifts (every row has its folder under `runs/humanoid/`
and its command in `scripts/reproduce.sh`):

| Stepping policy (scratch mode) | Front | Diagonal | Side | Rear | Jobs: saved / lost vs analytic |
|---|---|---|---|---|---|
| Stepping in place (start) | 25 | 36 | 37 | 25 | – |
| PPO, reward only (32,000 episodes) | 25 | 40 | 37 | 25 | 0 / 69 |
| PPO, reward only, second seed | 25 | 36 | 37 | 25 | 0 / 72 |
| PPO, plus a dense touchdown reward | 25 | 36 | 37 | 25 | 0 / 72 |
| Behaviour cloning only | 25 | 62 | 44 | 83 | 1 / 16 (p < 0.001) |
| Behaviour cloning + DAgger (published) | 92 | 62 | 44 | 91 | 0 / 4 (p = 0.13) |
| ... then PPO fine-tuning (120 iterations) | 70 | 63 | 44 | 92 | 4 / 14 (p = 0.03) |
| Analytic capture point | 92 | 63 | 44 | 92 | – |

**DAgger matters.** Cloning alone matches the expert sideways but collapses to stepping in place for shoves
from the front: small errors take the clone to states the expert never visited, where it has no data, the
compounding-error failure DAgger was designed for.

**Reward fine-tuning hurt.** PPO from the cloned policy (fresh critic, small exploration noise, the
adversarial curriculum, input normalisation held fixed) cut the front limit from 92 to 70 N·s and lost
14 shifts while saving 4. RL fine-tuning is known to forget pre-trained skills in states it is not
currently visiting ([Wołczyk et al., ICML 2024, arXiv:2402.02868](https://arxiv.org/abs/2402.02868)). An
independent review caught that a first version of this experiment let PPO re-fit the input normalisation
on its own state distribution, which alone wrecks the cloned policy (front 25 with no gradient step at
all); with that frozen, fine-tuning still hurts, by less.

**Two bugs an independent review found in the first imitation run.** The labels clipped each axis of the
expert's step to the leg reach instead of clipping its length, as the robot does, so on long steps the
network learned a step in a slightly different direction; and the fine-tuning normalisation above. Both are
fixed and every number here is from the re-run.

**Network size, and what the in-range audit cannot see.** The same recipe with narrower hidden layers:

| Hidden units (parameters) | Front / diagonal / side / rear | Jobs: saved / lost | 40 kg payload, front (analytic 148) |
|---|---|---|---|
| 8 (178) | 92 / 63 / 44 / 91 | 0 / 6 (p = 0.03) | 87 |
| 16 (482) | 91 / 63 / 42 / 91 | 0 / 1 | 83 |
| 32 (1,474) | 91 / 62 / 44 / 90 | 0 / 6 (p = 0.03) | 108 |
| 64 (4,994, published) | 92 / 62 / 44 / 91 | 0 / 4 | 146 |

Inside the training range the four are nearly indistinguishable: even 178 parameters learn the expert's
envelope, and the job losses (1 to 6 of 750) move around more than they trend. Outside it they are not:
with a 40 kg payload (training covered 0–25 kg) the published network holds 146 of the expert's 148 N·s
from the front, and the others 83–108. These are single runs, so this is not "bigger generalises better",
but it is why the audit sweeps past the training range: policies that pass every in-distribution test can
still differ by 40% just outside it.

**Seeds.** Two more seeds of the published recipe (64 units) agree on everything the job audit measures:
envelope 91–92 / 62–63 / 44, and 0 saved / 2 lost and 1 saved / 2 lost of 750 shifts (published seed:
0 / 4; none significant). They disagree on payload. The published seed tracks the expert at every payload;
seeds 1 and 2 hold only 79–80 of the expert's 122 N·s from the front at 20 kg, inside the training range,
and seed 1 only 83 of 148 at 40 kg. The 750 sampled job shifts did not catch this, because few of them
pair a heavy load with a front shove near the limit; the payload sweep did. So "the imitation generalises"
is true of one seed, not of the recipe, and a learned controller needs a sweep over the conditions it will
meet, not only a sample of shifts.

**Closing the loop: audit-driven data.** Breakpoint's quadruped lab hunts for failures and then trains on
them; the imitation version is to aim part of each DAgger round at the weak spot the audit found
(`--focus 0.3`: 30% of the shoves come with a 15–30 kg load, front or rear, at 60–105% of the expert's
limit). Re-running seed 1 that way:

| Seed 1, front limit with a load (N·s) | 20 kg | 30 kg | 40 kg | Jobs: saved / lost |
|---|---|---|---|---|
| Expert | 122 | 136 | 148 | – |
| Plain DAgger | 79 | 87 | 83 | 0 / 2 |
| DAgger with audit-driven data | 118 | 136 | 147 | 0 / 0 |
| ... plus adversarial training (2 cm) | 121 | 135 | 148 | 1 / 13 (p = 0.002) |

The targeted data fixed the weak spot, out to 40 kg, at no cost on the jobs. The caveat is that it was
scored on the distribution it trained on (heavy loads, front and rear), so it is a fix, not a test of
generalisation. Adding adversarial training on top made it robust to the 2 cm input attack (89 / 58 / 43
N·s) but lost 13 job shifts: each fix is a trade, which is why every change has to go back through the
whole audit, not only the test that motivated it. (A first version of this table also reported that the
targeted data made the policy sensitive to estimate noise; that came from a single noise draw and does not
hold up over several, so it is withdrawn.)

### A learned stepper is fragile; a shield and adversarial training each help

An adversarial error of 2 cm in each of the network's inputs (centre of mass, velocity and the
capture-point estimate as the network sees them, chosen by a fast-gradient-sign attack to shorten the step;
Shi et al. found the same weakness in learned quadruped controllers, [RSS 2024, arXiv:2405.12424](https://arxiv.org/pdf/2405.12424))
cuts the published policy from 92 / 62 / 44 N·s (front / diagonal / side) to 25 / 54 / 37; random noise of
the same size, to 87 / 56 / 44. Only the network's copy of the inputs is corrupted: the analytic controller
keeps the clean estimate, so this measures how much the network amplifies an input error, not a fair
head-to-head. A real sensor fault would corrupt both; a rough check suggests the analytic step would then
also lose much of its diagonal and side limits.

**Runtime assurance**, the Simplex architecture (Seto et al., 1998; Sha, "Using simplicity to control
complexity", IEEE Software 2001): let the learned controller act only while a simple, trusted monitor
accepts its command. Here the monitor compares the learned footstep with the analytic capture-point
footstep (which the robot computes anyway), both after the reach limits, and falls back to the analytic
step when they differ by more than 10 cm. Behind it the published policy still chooses 97% of footsteps in
job shifts and loses no shift the analytic controller saves.

**Adversarial training** (Madry et al., ICLR 2018): DAgger again, but each round also adds the states the
policy reached with their inputs perturbed by 2 cm (one fast-gradient-sign copy, one random), labelled with
the expert's step from the true state.

| Under a 2 cm adversarial input error | Front | Diagonal | Side | Clean front / rear |
|---|---|---|---|---|
| Published policy | 25 | 54 | 37 | 92 / 91 |
| ... behind the shield | 91 | 60 | 37 | 92 / 91 |
| Adversarially trained | 32 | 60 | 44 | 82 / 49 |
| ... behind the shield | 92 | 60 | 44 | 92 / 49 |
| Analytic (clean estimate) | 92 | 63 | 44 | 92 / 92 |

The shield bounds how far an attacker can move a footstep, not what that costs: it restores the front, where
the attack shortens the step by far more than 10 cm, but not the side, where 10 cm is already enough to
lose. Adversarial training fixes the side and diagonal but pays for it on clean inputs (rear limit 91 → 49,
the familiar robustness-accuracy trade-off, which the shield does not undo: the shortened rear steps stay
within its 10 cm). Together, hardened policy plus shield, they hold the analytic limits front and side under attack
and come within 3 N·s on the diagonal (60 against 63), at the price of the clean rear limit. And the shield's guarantee assumes its own reference, the
analytic step, is computed from an estimate the attacker cannot reach.

### Corrupting the estimate itself, and what bisection hides

The attack above corrupts only the network's inputs. A real sensor or estimator fault corrupts the state
estimate the controllers read. `estimate_attack` does that inside the simulation: the estimator either
underestimates how far the robot is falling (it reports the capture point a fraction closer to the support
foot than it is) or adds fresh random noise each 2 ms tick. It is still not a level playing field: the
network also reads the true current centre-of-mass position and velocity, which neither this error nor
control latency touches (see the limitations below).

Under these errors, surviving a shove no longer implies surviving every smaller one, so a bisected
"breaking point" can land anywhere; an independent review caught a first version of this table that did
exactly that and reported the opposite of the result below. Each cell is now the **first fall**: the smallest
shove, on a 4 N·s grid up to 200, that topples the robot, with an 8 s horizon; for noise, the median of five
draws. Published policy, front / diagonal / side N·s:

| Error in the estimate | Analytic | Learned | Learned, shielded |
|---|---|---|---|
| none | 94 / 66 / 46 | 78 / 62 / 46 | 78 / 62 / 46 |
| underestimates the fall by 10% | 90 / 62 / 46 | 18 / 10 / 38 | 90 / 58 / 38 |
| underestimates the fall by 20% | 6 / 6 / 6 | 14 / 30 / 6 | 6 / 30 / 6 |
| random noise ±2 cm (median of 5) | 94 / 66 / 46 | 22 / 38 / 34 | 34 / 50 / 42 |
| random noise ±5 cm (median of 5) | 14 / 22 / 26 | 14 / 22 / 26 | 14 / 22 / 26 |

Three things follow. **The learned stepper has holes even with clean inputs**: it first falls at 78 N·s from
the front although it survives 92, which the bisected envelope (92) hides; an envelope from bisection is
only trustworthy for a controller whose success set is known to be monotonic, which a learned one is not.
A grid has the opposite blind spot: the adversarially trained stepper's first fall on the grid is 94 N·s
from the front, yet bisection found a failure at 82, inside a gap between grid points. Neither search
proves a policy safe below a number; together they bracket it.

`hole_scan` takes the brute-force route: every shove from 0.5 to 120 N·s in 0.5 N·s steps, in four
directions, clean inputs. The analytic controller has no holes. The published stepper survives up to 91 N·s
from the rear but falls between 30.5 and 36, and from the front it falls between 76.5 and 79; the
adversarially trained one has seven holes; seed 1 of the published recipe has none. Across all twelve learned
policies here that actually step, eleven have holes, from single 0.5 N·s points to wide bands (seed 2:
55–64.5 N·s from the front; the PPO-fine-tuned policy has thirteen). The two reward-only policies have none
only because they never learned to step. A robot that survives a hard shove and falls to a moderate one is
exactly what a bisected envelope, or a job audit that samples shoves sparsely, can certify by mistake.

Aiming 20% of each DAgger round at the published policy's holes (`--focus 0.2 --focus-holes`, shoves within
2 N·s of each hole) and re-training closed all of them: the new policy has no holes in any direction, its
first fall with clean inputs is 94 / 66 / 46 N·s, the same as the analytic controller, and it loses 1 job
shift of 750. It also brought back the payload weakness the published seed did not have (88 of the expert's
122 N·s from the front at 20 kg, against 121). One more trade, found because the whole audit ran again.

Aiming at both weak spots at once (`--focus 0.3 --focus-mix`: half the aimed shoves at the holes, half at
15–30 kg loads) gives the best all-round stepper of the session, still not a clean one:

| | Published | Holes targeted | Holes and loads targeted |
|---|---|---|---|
| Holes (0.5 N·s scan, 4 directions) | 2 | 0 | 0 |
| Jobs: saved / lost of 750 | 0 / 4 | 0 / 1 | 0 / 0 |
| First fall, 10% estimate underestimate, front | 18 | 26 | 90 |
| Front with 20 / 30 / 40 kg (expert 122 / 136 / 148) | 121 / 134 / 146 | 88 / 131 / 122 | 119 / 69 / 83 |

It has no holes, loses no shift, and is as robust as the analytic controller to a 10% estimate error, but
it falls short at 30 kg, a load its targeted data covered. The lab keeps the published policy; this one is
the next candidate, with its 30 kg weakness as the thing to fix. Each row is a single run.

The recipe does not reliably converge. On seed 2, aiming at that seed's own hole (55–64.5 N·s from the
front) and at heavy loads closed the hole and fixed 20 kg (118 of 122), but opened a new hole at 38–39 N·s
from the front, left 40 kg weak (83 of 148), and the policy first falls at 10 N·s on the diagonal under a
10% estimate error; jobs 1 saved / 3 lost. Targeted data fixes the failures it is aimed at and can create
new ones nearby. A second round, aimed at the new hole (and loads), closed it and opened another (a single
point at 57 N·s on the diagonal), while 30 kg fell back from 125 to 69 N·s:

| Seed 2 | Holes | Front at 20 / 30 / 40 kg | Jobs: saved / lost |
|---|---|---|---|
| Plain DAgger | front 55–64.5 | 80 / 93 / 148 | 1 / 2 |
| Round 1: its hole and heavy loads targeted | front 38–39 | 118 / 125 / 83 | 1 / 3 |
| Round 2: the new hole and heavy loads | diagonal 57 | 118 / 69 / 83 | 1 / 4 |
| Round 3: all three holes so far, accumulated, and heavy loads | front 25.5–29.5; rear 41.5–43.5, 85.5–86 | 116 / 69 / 83 | 1 / 0 |
| Round 4: all holes from rounds 0–3, accumulated, and heavy loads | none | 122 / 134 / 90 | 1 / 1 |

Rounds 1 and 2 retrain from scratch and aim only at the latest audit's holes, so earlier fixes are not
protected. Round 3 accumulates every hole found so far (as the quadruped lab's regression suite does): all
three are closed, it loses no job shift, and it matches the analytic controller under a 10% estimate error
(90 / 62 / 46 N·s), but three new holes appear and 30 kg stays weak. Round 4, accumulating the holes from
all four audits, is the first policy of the session that passes every check here at once: no holes in any
direction, a clean first fall equal to the analytic controller's (94 / 66 / 46 N·s), within 2 N·s of the
expert at 20 and 30 kg (122 of 122, 134 of 136), as robust as the analytic controller to a 10% estimate error
(94 / 62 / 46) and far more robust than the published policy to ±2 cm estimate noise (74 / 62 / 46 against
22 / 38 / 34), with 1 shift saved and 1 lost. What it does not fix: a 40 kg load, outside the training
range (90 of 148), and the 2 cm input attack (it was not adversarially trained). So the loop does converge
when failures accumulate, here in four rounds on one seed; it is the next candidate for the published
stepper, after a review and more seeds. Only a full re-audit after every round showed which mole came back up.

Adding adversarial training to that round-4 recipe (`--adv-eps 0.02`) made it the most attack-robust policy
of the session (80 / 62 / 44 N·s under the 2 cm input attack, against 25 / 36 / 37), with 0 saved / 1 lost on
jobs, but brought back three small holes (rear 25.5–28, side 41.5–42, front 84–84.5) and the 30 kg weakness
(69 of 136). A fifth round, accumulating those holes too and keeping the adversarial training, was worse on
almost everything: 12 job shifts lost (p < 0.001), three holes, a fall with a 40 kg load and no shove at all,
and the front attack limit back to 25 N·s. More rounds and more objectives are not monotone progress; round
4 (no adversarial training) remains the best candidate, and the loop needs a rule for keeping the best
policy so far, as the quadruped lab's hardening loop already has. `imitation.keep_best` is that rule: rank
audited policies by holes, then by job shifts lost only when the sign test is significant, then by the
shortfall against the analytic controller in clean first fall and under a 10% estimate error. Over seed 2's
seven rounds it keeps round 4 (no holes, no significant job loss, 4 N·s total shortfall).
**Under estimate errors the learned stepper is the fragile one**: a 10% underestimate or 2 cm of noise takes
its first fall from 78 to around 20 N·s, while the analytic controller barely moves. **Here the shield
helps**: falling back to the analytic step restores most of the 10% case (90 / 58 / 38) and some of the
noise case. A 20% underestimate is a different matter: for the analytic ankle controller it is a centre-of-
pressure gain of 0.8 on the capture point, which is unstable on its own, so every controller falls from a
6 N·s nudge; that row measures a design choice (a gain of exactly 1), not a robustness limit. Noise of
±5 cm defeats everything.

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

The analytic rule adds 4–10% (front 92 → 97, diagonal 63 → 65, side 44 → 49), in the range learned whole-body balancers report over capture-point limits.
The learned hip policy matches it and beats it on the diagonals by about 5%; in the jobs it saves 3 more
shifts and loses none, which is not significant (sign test p = 0.25). The envelope gain barely reaches the
jobs (the analytic hip fixes 1 of 750 shifts) because most job failures are shoves well past 49 N·s: an
envelope and an operational odds can disagree, which is why Breakpoint reports both.

The torso swing moves the point the ground force acts through, so friction limits it too: the lab caps the
swing so that point stays inside the friction cone. An independent review caught an earlier version that
applied the cap before the swing, which let a 120 N·m swing "save" side shoves on a 0.3-friction floor while
needing 1.34 times the available grip; the envelopes above, at friction 0.8, never came near the limit and
are unchanged (the hip policy was retrained after the fix and reproduces them). One modelling shortcut remains:
the swing's timing assumes full torque, so when friction caps the push the brake that follows is not exactly
consistent torso motion.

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

The guarantee is on average over calibration draws, so one test set can land a little above it (the learned
predictor raised 1 and 9 false alarms in 82 recovered test episodes against budgets of 1% and 10%; the rule
raised 11 at 10%). The lab ships the learned predictor's 1% threshold.

Earlier warning costs false alarms, the trade-off Kalyanakrishnan and Goswami formalised
([AAAI 2010](https://ojs.aaai.org/index.php/AAAI/article/view/18815)). For scale, a recent GRU predictor on a
real humanoid reports about 410 ms of lead time below 0.1% false alarms ([SafeFall, arXiv:2511.18509](https://arxiv.org/pdf/2511.18509));
this is a far simpler simulated problem, so the numbers compare predictors here, not robots. Half a second
is enough for a protective stop or a controlled-fall behaviour (hazard H1/H6's mitigation).

## Next

- Retrain the learned stepper on the delayed, estimated state the analytic controller sees (it now reads
  the true current centre-of-mass state), then repeat every learned-versus-analytic comparison.
- Repeat the accumulated, audit-driven DAgger loop on more seeds (it converged in four rounds on one), add
  adversarial training and loads past 25 kg to it, and publish the result after review.
- Search for holes faster than a 0.5 N·s brute-force scan (a falsification search), since neither bisection
  nor a coarse grid can certify a non-monotonic success set.
- A pendulum-on-wheels model for two-wheeled self-balancing robots.
- Arm motion during a task (a moving centre of mass), not just a static reach, and the lean-back a real
  controller uses to carry a load far out.
- Chunking with the policy's own inference-time distribution (measured, not a constant).
- A student policy with a short observation history that estimates lag and payload online (as rapid motor
  adaptation does), distilled from a teacher that is told them.
