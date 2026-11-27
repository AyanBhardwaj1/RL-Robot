# Breakpoint

**Find where your legged robot breaks before reality does.**

Breakpoint is a CPU-only robustness lab for learned legged-locomotion policies. You can describe a
real place in plain English, or upload a photo of the ground. Breakpoint compiles that into a
validated physics scenario and runs a quadruped through it in MuJoCo. It then:

1. **measures breaking points** on every stress axis,
2. **hunts for the mildest worlds that make the robot fail**,
3. **shrinks each failure** to a minimal counterexample and saves it as a regression test,
4. **retrains the policy** with PPO on those failures,
5. **estimates failure probability** under deployment profiles (warehouse, sidewalk, home,
   construction, teleop),
6. and writes a **readiness report** comparing policies before and after retraining.

**Highlights**

- A latency gate, not more training, took the best quadruped policy from 10% to 0 of 60 falls under
  teleoperation lag (readiness 84.1, up from 66.8 for its bare gait).
- A full-size humanoid lab comparing three bodies, in Python, the browser and allocation-free C++17,
  held equal by tests: side shoves are the biped's weak spot (44 vs 92 N·s from the front); a wheeled
  base survives 2.7× more from the side but fails 45% of home-care routes; a wheel-legged hybrid climbs
  what stops the wheels.
- What an AI policy's own action chunks cost: if a VLA-style policy closes the balance loop itself, 400 ms
  open-loop chunks cut the biped's front limit from 92 to 19 N·s at the worst moment; real-time chunking
  keeps 67 (`breakpoint chunking`, with sources in `docs/research/`).
- Paired design levers with a sign test: a 15% faster swing saves 25 of 750 sampled shifts and loses
  none; 25% more ankle torque saves none.
- Eleven independent code reviews, 84 findings fixed (bugs with regression tests), several of which made the
  results less flattering. They are written up below.

![playground](docs/playground.png)

## Humanoid push lab

Breakpoint's method also applies to full-size humanoids (`breakpoint/humanoid.py`, `python -m breakpoint humanoid`,
and the browser lab at `/humanoid`):

![humanoid lab](docs/humanoid.png)

- **Model.** A 72 kg humanoid balances as a linear inverted pendulum. It recovers from shoves by
  capture-point stepping, bounded by:
  - ankle torque,
  - friction (`|x − p| ≤ μz`),
  - swing time, which grows with payload,
  - leg reach and lateral reach,
  - the stance leg: while one foot swings, only the other foot carries weight,
  - sensing latency, compensated by a Smith predictor (the last measurement rolled forward with the
    centre of pressure the controller has commanded since), so latency costs exactly the time a shove
    goes unseen.

  It compensates for slopes by leaning. A tote held in front shifts and raises the combined centre of mass.
- **Biped versus wheeled base.** The wheeled model has a statically stable footprint and drives under its
  capture point. It survives about 1.5× bigger shoves from the front (137 vs 92 N·s) and 2.7× from the side
  (120 vs 44 N·s), but it cannot climb anything taller than a 2.5 cm threshold. Side shoves are the biped's
  weak spot: the leg that must step cannot cross the leg that carries the weight.
- **Wheel-legged hybrid.** Four short legs with a wheel at each foot: it drives under the capture point
  like the wheeled base, with a smaller, lighter body and a quicker drive, and its legs lift it onto
  steps up to 15 cm. It holds 95 N·s from the front and 91 from the side, and in this model it finishes
  every job except home-care routes with stairs over 15 cm. A two-wheeled self-balancing design is not
  modelled: it would need its own pendulum-on-wheels controller, not a static footprint.
- **Learning to step** (`python -m breakpoint humanoid-rl --mode imitate|scratch|residual|hip`). PPO in
  numpy with an asymmetric actor-critic (the critic also sees payload, friction, lag and the shove), job-profile
  domain randomisation and a per-direction adversarial curriculum (PPO gradient checked against finite
  differences); and imitation learning, behaviour cloning plus DAgger from the analytic controller. Every
  learned policy is audited against the analytic controller on the same 750 job shifts:
  - *Imitation* (published, live in the lab): behaviour cloning + 4 DAgger rounds (6,051 labelled states)
    matches the expert's envelope (92 / 62 / 44 N·s front / diagonal / side) and loses 4 of 750 shifts, not
    significant (p = 0.13). Cloning without DAgger stays at stepping in place for shoves from the front
    (25 N·s); PPO fine-tuning afterwards made it worse (front 92 → 70, 14 shifts lost, 4 saved).
  - *Reward alone* (from scratch): 32,000 episodes of PPO did not learn to step on two seeds (69 and 72 shifts
    lost; 72 again with a dense touchdown reward). Only 0.3–2.7% of reachable footsteps save the robot, too small a target
    for exploration noise. An earlier run that seemed to learn had a bug an independent review found.
  - *Fragility and two fixes*: a 2 cm adversarial error in the network's inputs cuts the learned stepper to
    25 / 54 / 37 N·s. A Simplex-style runtime shield (fall back to the analytic step past 10 cm) keeps the
    learned policy in charge of 97% of footsteps and restores the front (91) but not the side (37);
    adversarial training inside DAgger restores the side but costs the clean rear limit (91 → 49); both
    together hold 92 / 60 / 44 under attack. Corrupting the capture-point estimate instead, and measuring the
    first fall on a grid (bisection can skip holes; a review caught it doing so): the learned stepper first
    falls at 78 N·s from the front even with clean inputs (its bisected limit, 92, hides a hole), and at
    18 N·s if the estimator underestimates the fall by 10%, where the analytic controller holds 90; the
    shield restores 90. A brute-force scan (every 0.5 N·s) finds the holes: the published stepper survives
    91 N·s from the rear but falls between 30.5 and 36, and 11 of the 12 learned policies that step have
    such holes (only one seed is clean). Aiming DAgger data at the holes (`--focus-holes`) closed them all,
    and the re-run audit showed it reopened the 20 kg payload weakness. Targeting both (`--focus-mix`) gave
    no holes, no lost shifts and analytic-level robustness to a 10% estimate error, but a new gap at 30 kg;
    on another seed two rounds of it each closed one hole and opened another, and a third round aimed at
    every hole found so far closed them all and lost no job shift but opened three new ones. A fourth
    accumulated round converged: no holes, the expert's first fall (94 / 66 / 46 N·s), within 2 N·s of it at
    20 and 30 kg, as robust as the analytic controller to a 10% estimate error, and 1 shift saved / 1 lost.
    Only a full re-audit after every round showed which mole came back up.
  - *What the job audit misses*: three seeds of the published recipe agree on envelope and job odds, but two
    of them keep only 79–80 of the expert's 122 N·s front with a 20 kg load, inside the training range; the
    750 sampled shifts rarely pair a heavy load with a near-limit front shove, the payload sweep caught it.
    Network size behaves the same way (8 to 64 units alike in range, 83–146 of 148 N·s at 40 kg). Aiming 30%
    of each DAgger round at that weak spot (`--focus 0.3`) fixed it (79 → 118 of 122 at 20 kg, 147 of 148 at
    40 kg, scored on the loads it trained on); adding adversarial training too made it robust to the input
    attack but lost 13 job shifts. Every fix is a trade, so every change goes back through the whole audit.
    The reward-only policy falls with a 40 kg load and no shove at all.
  - *Residual* (correct the capture-point footstep): nothing to win, since every side-shove step is already
    at the 40 cm reach limit. *Hip strategy* (a torso swing shifts the centroidal moment pivot): the analytic
    rule lifts the envelope 4–10%; a learned hip policy matches it and adds about 5% on the diagonals.
- **Fall prediction** (`python -m breakpoint fall-predict`, and live in the lab). A logistic predictor on
  simulated recoveries catches 91% of held-out falls with a 526 ms median lead time, against 84% and 360 ms
  for a capture-point rule, with its alarm threshold fixed in advance by split conformal calibration so false
  alarms stay at about 1% (measured: 1.2%).
- **Reach** (`--reach`, and a slider in the lab). Holding a tote further out shifts the centre of mass
  forward: with 20 kg, from 20 to 40 cm, front shoves get easier and rear shoves harder (87 → 74 N·s).
- **Action chunking** (`python -m breakpoint chunking`). Physical-AI policies often run a chunk of actions
  open-loop, so a shove mid-chunk waits for the next one. If the chunked policy closes the balance loop
  itself (real stacks usually keep a fast balance controller underneath), 400 ms synchronous chunks with
  50 ms inference cut the biped's front limit from 92 to 19 N·s when the shove lands at the worst moment;
  real-time chunking (arXiv:2506.07339) keeps it at 67. This measures the delay to the first reaction only. Notes and sources: `docs/research/physical-ai-and-morphologies.md`.
- **Odds by job** (150 sampled shifts each):

  | Job | Biped | Wheeled | Wheel-legged |
  |---|---|---|---|
  | Line-side kitting | 2.0% (hard side shoves) | 0% | 0% |
  | Tote handling | 6.0% (hard side shoves) | 0% | 0% |
  | Trailer unloading | 17.3% (heavy cases, ramps) | 24.7% (blocked) | 0% |
  | Home care | 0% | 45.3% | 9.3% (stairs over 15 cm) |
  | Teleoperated data collection | 7.3% (shoves under lag) | 0% | 0% |

  Each job draws from its own random stream; with 150 shifts a rate is good to a few points, so the
  95% upper bounds in `runs/humanoid/baseline.json` are the numbers to plan with.

- **Browser parity.** The browser version is a line-for-line JavaScript port, and `tests/test_humanoid_js.py`
  runs it under Node to check it against Python.
- **A bug the map caught.** The capturability map (every shove velocity, coloured by steps needed) showed an
  island at 150 ms of latency: harder shoves were recoverable while softer ones were not. The cause was the
  latency model. Before the delay elapsed, the controller was handed the first *post*-push sample, so it saw
  big shoves instantly. A real controller sees the robot still standing for those first milliseconds. After
  the fix, the region shrinks steadily outward again, and the job odds became less flattering to the biped
  (trailer unloading 0% → 8%). Bisection had missed the bug because it only finds the inner boundary.
- **What an independent review caught.** A second review of the humanoid code found that the swinging foot
  could still hold weight (side shoves looked about 2× easier than they are), that the ankles reacted to
  shoves with no latency at all, and that Python rounded latency differently from the JavaScript and C++
  ports. All three ports were fixed together, each finding has a regression test, and the ports now agree
  on time-to-rest as well as outcome. The job odds above are the honest, less flattering result.
- **A learning result withdrawn.** A review of the learning code found that the slip-explaining rerun
  (below) called the training policy a second time, so PPO batches held decisions from a different world:
  in 300 episodes, 160 had more than the 3 decisions one run allows. With that fixed, the from-scratch PPO
  policy that had seemed to learn forward stepping no longer learns at all, so the claim was withdrawn and
  imitation learning replaced it. The same review found the hip swing could exceed the friction cone on
  slippery floors; it is now capped in all three ports.
- **A confound in a result that survived.** A further review found that "PPO fine-tuning made the cloned
  stepper worse" was mostly PPO re-fitting the network's input normalisation on its own states (that alone,
  with no gradient step, cut the front limit to 25 N·s), and that the imitation labels clipped each axis of
  the expert's step instead of its length. With both fixed and everything re-run, fine-tuning still hurts
  (front 92 → 70), by less; the shield claims now report the diagonal and side, where it helps less.
- **Blaming the right cause.** A falling robot's foot always slips in the end, so "slipped" used to be the
  most common failure. The controller now respects the friction cone (it pulls the centre of pressure
  toward the centre of mass, as a balance QP would), and a failure counts as a slip only if the same shove
  is recovered on a floor with ample grip. In trailer unloading all 18 "slips" turned out to be falls that ample grip would not have saved.
- **Design levers** (`python -m breakpoint design`). Each spec change is re-run on the same 750 sampled shifts
  as the baseline, so every shift either flips or not:

  | Change | Shifts fixed / broken | Sign test p |
  |---|---|---|
  | Faster swing + side-step reach | 33 / 0 | < 0.001 |
  | Swing 15% faster | 25 / 0 | < 0.001 |
  | Side-step reach +10 cm | 14 / 0 | < 0.001 |
  | 20 ms less control latency | 11 / 0 | 0.001 |
  | Foot 4 cm longer | 7 / 0 | 0.016 |
  | Stance 3 cm wider | 7 / 4 | 0.55 |
  | Sole grip +15% | 0 / 0 | 1 |
  | Ankle torque +25% | 0 / 0 | 1 |

  The two largest wins interact. Side-step reach alone saves only shifts the faster swing already saves
  (all 14 of them), yet together they save 33: 8 more than the faster swing alone, shifts that neither
  change saves by itself.

  Ankle torque is a control that cannot move: in every job, even at the weakest sampled strength, the
  foot edge limits the centre of pressure before the ankle does. Grip buys nothing because none of the
  failures were really slips. A wider stance cuts both ways, because the loaded foot sits further out
  during the swing.

![capturability map](docs/capturability.png)

## Policy compression with a robustness check

`python -m breakpoint quantize --policy runs/v2field/policy_v2field.npz --gated` compresses the best policy to
FP16 and per-channel INT8, measures action error, then re-audits it:

| Precision | Weights | Mean action error | Readiness | Teleop failures |
|---|---|---|---|---|
| FP32 | 32.3 KB | 0 | 84.1 | 0% |
| FP16 | 16.4 KB | 0.0001 | 84.8 | 0% |
| INT8 | 9.1 KB | 0.002 | 84.1 | 0% |

INT8 is 3.6× smaller at no measured robustness cost. The FP16 row also shows the score's noise floor: a
10⁻⁴ change in actions moved bisection edges by about 0.7 points.

`/roles` maps every specialization a humanoid team hires for to the code and results here.

## Product site

`web/` is the deployable site: a landing page, the hosted quadruped lab (`/app`), the humanoid lab
(`/humanoid`: shove one of three bodies, legs vs wheels by job, live design-lever toggles, the
capturability map, what an AI policy's action chunks cost, the teleop episode filter, a sticky section
index, and a shareable link for every scenario; result tables link straight to the scenario they measure), a roles page mapping each team to
the code (`/roles`), docs, readiness reports, and a Python serverless API that runs the same simulator.
A test keeps the committed `web/` build in sync with `site/`. It is built from `site/` by
`python scripts/build_site.py`. Preview it locally with `python scripts/serve_site.py`
(http://127.0.0.1:3000).

To deploy on Vercel, either:

- **Git:** import this repository in Vercel and set **Root Directory** to `web` (framework:
  Other), or
- **CLI:** run `vercel deploy web --prod`.

Set `SITE_URL=https://<your-domain>` when building so the sitemap and preview-image URLs are
absolute.

## Why

A locomotion policy that looks fine in a demo usually fails somewhere specific: a side shove
during the wrong gait phase, a 60 ms Wi-Fi hiccup, a front-heavy backpack on wet tile. Breakpoint
turns "it looked fine" into numbers you can gate a release on. For example:

- "survives shoves from the left up to 5.6 N·s at the worst gait phase"
- "climbs 20° carrying 8 kg"
- "0 falls in 60 sampled warehouse worlds, so the failure rate is ≤ 4.9% at 95% confidence"
- "fails 35% of teleop worlds, because of control latency"

It does this with no GPU and no PyTorch. The PPO learner is about 150 lines of numpy with
hand-written backprop, and that backprop is checked against finite differences in the tests.

## What's inside

| Module | What it does |
|---|---|
| `scenario.py` | One frozen, validated schema for every world. Every input is clamped to physical bounds: LLM output, HTTP bodies, files and search proposals. It also scores severity and finds the dominant stressor. |
| `world.py` | A procedural 12-DoF quadruped in MJCF, plus heightfield terrain (flat, rough, slope, stairs) and a payload. |
| `env.py` | A 50 Hz policy over 200 Hz physics. The policy outputs a residual on top of a trotting CPG, and PD torques are clipped by motor strength. Also handles action latency, observation noise and timed torso pushes. |
| `nn.py`, `ppo.py` | A numpy MLP, Adam optimizer and clipped-surrogate PPO with GAE and running observation normalisation. The scenario sampler mixes about 50% nominal randomisation, 30% replayed failures and 20% widened ranges. |
| `compiler.py` | Turns language or an image into a Scenario. A rule parser works offline. An optional OpenAI-compatible LLM (Llama API, vLLM, Ollama…) fills a bounded JSON schema and never writes simulator code. Any LLM error falls back to the rules. Photos go through explainable surface cues (texture, glare, colour, banding) or a vision LLM. |
| `probe.py` | Breaking-point bisection on 17 axes: 8 push directions, friction, payload, motor weakness, latency, sensor noise, uphill, downhill, stairs and roughness. Every push is tested at 4 gait phases, and a push margin is only as good as its worst phase. |
| `hunt.py` | Cross-entropy search for the score `margin + λ·severity`, so it finds *cheap* failures. A MAP-Elites atlas keeps the mildest failure per (stressor × severity band) cell. `shrink()` bisects each failure toward nominal, like property-based testing. |
| `redteam.py` | Compound-stress tests (pairs of the weakest axes at 50%/75% of their breaking points), a 2-D failure-boundary heatmap, and an LLM red team that proposes realistic multi-stressor situations from the measured weak spots. Offline, deterministic templates are used instead. |
| `profiles.py` | Deployment profiles (warehouse, sidewalk, home, construction, teleop) as distributions over conditions. `deploy` estimates the failure probability under each, with a 95% bound and the dominant causes. |
| `report.py` | Readiness score (0–100), a grade (FIELD-READY / SUPERVISED / LAB-ONLY / NOT READY), a push-recovery polar plot, breaking-point bars, the failure atlas, and the search budget. Failure-rate bounds use the exact binomial (rule of three) or Wilson. Self-contained HTML. |
| `policy.py` | Policy specs: `cpg`, `*.npz` (residual PPO), `gated:<spec>` (latency-adaptive fallback to the gait), `py:module:factory` (bring your own). |
| `explain.py` | Evidence-based failure explanations, e.g. "Fell 0.7 s after a 12.0 N·s shove from the right: it tipped over with slippery ground (μ=0.20) and a 3.0 kg payload." Every clause is computed from the scenario and outcome. |
| `gym_env.py` | Gymnasium adapter for external RL libraries. |
| `humanoid.py` | Humanoid push recovery: linear inverted pendulum, capture-point stepping, wheeled-base model, job odds. Ported to `site/assets/humanoid.js` and `cpp/capture_point.hpp` with parity tests. |
| `humanoid_rl.py` | Learned stepping: PPO (asymmetric actor-critic, adversarial curriculum), and the audit every learned stepper goes through: paired job odds, input attack, runtime shield, estimate errors, out-of-range sweep, hole scan. Shield and policy ported to `site/assets/policy.js` and `cpp/shield.hpp` / `cpp/policy.hpp`. |
| `imitation.py` | Behaviour cloning + DAgger from the capture-point controller, with optional adversarial training and audit-driven (payload or hole-targeted) data. |
| `fall_predict.py` | Learned fall predictor with a split-conformal alarm threshold; runs live in the lab. |
| `fleet.py` | Fits a site's deployment profile from per-shift telemetry (JSON Lines) with robust quantiles, then re-runs humanoid odds. |
| `design.py` | Design levers: re-runs every job on the same sampled shifts with one spec improved (swing time, reach, torque, latency, grip…) and reports shifts fixed vs broken with a sign test. |
| `episodes.py` | Teleop demonstration filter: replays each recorded contact through the humanoid model at the latency measured at that moment and tags the episode clean, lag (a stall or a blind link), near-fall (25% harder would fall) or fall. |
| `hazards.py` | Hazard log with measured frequencies, 95% bounds, a risk matrix, mitigations and verify commands. |
| `quantize.py` | FP16 and INT8 policy compression, profiled and re-audited for robustness. |
| `cli.py` | 20 commands: `compile`, `run`, `train`, `audit`, `harden`, `regress`, `deploy`, `redteam`, `leaderboard`, `serve`, `certify`, `quantize`, and for the humanoid lab `humanoid`, `hazards`, `design`, `fleet`, `episodes`, `chunking`, `humanoid-rl` and `fall-predict`. `certify` writes a traceable readiness certificate (policy SHA-256, toolchain versions, git commit, scorecard, margins, deployment risk, search budget) and exits non-zero below `--min-score`. |
| `server.py`, `static/` | FastAPI and a three.js playground. You can compile a scenario, watch the replay, or use **Shove mode**, where you push the robot live over a WebSocket and score how much impulse it absorbs before it falls. A **ghost** mode replays a second policy as a translucent overlay in the same world. |

## Quick start

```bash
pip install -e '.[dev]'
python -m breakpoint compile "icy loading dock, carrying 3kg, shoved hard from the left at 3s"
python -m breakpoint run --text "stairs with 7 cm steps"              # exit code 1 if it fails
python -m breakpoint train --steps 240000 --out runs/policy_v1.npz     # ~5 min on 1 CPU core
python -m breakpoint audit --policy runs/policy_v1.npz --baseline     # report: runs/audit/report.html
python -m breakpoint harden --policy runs/policy_v1.npz --out runs/hardened
python -m breakpoint regress --policy runs/hardened/policy_hardened.npz --suite runs/hardened/suite  # CI gate
python -m breakpoint deploy --policy runs/hardened/policy_hardened.npz --profile warehouse --max-fail 0.10
python -m breakpoint redteam --policy runs/hardened/policy_hardened.npz   # compound + red-team attacks
python -m breakpoint leaderboard cpg runs/policy_v1.npz runs/hardened/policy_hardened.npz
python -m breakpoint certify --policy gated:runs/v2field/policy_v2field.npz --min-score 80   # release gate
python -m breakpoint humanoid --latency-ms 150     # humanoid: biped vs wheeled envelopes and job odds
python -m breakpoint design                        # which spec change buys the most robustness (paired)
python -m breakpoint hazards                       # hazard log with measured frequencies
python -m breakpoint episodes --demo 200           # tag teleop demonstrations: clean, lag, near-fall, fall
python -m breakpoint chunking                      # what open-loop action chunks cost in push recovery
python -m breakpoint humanoid-rl --mode imitate    # learn stepping by imitation (cloning + DAgger), then audit it
python -m breakpoint fall-predict                  # how early a fall can be predicted, at a fixed false-alarm rate
python -m breakpoint fleet --demo "tote handling"  # fit a site profile from shift telemetry, re-run odds
python -m breakpoint quantize --policy runs/v2field/policy_v2field.npz --gated   # INT8 with a robustness check
cmake -S cpp -B build-cpp && cmake --build build-cpp && ./build-cpp/breakpoint_cp bench 2   # C++ controller
python -m breakpoint serve                                            # http://127.0.0.1:8000
pytest -q
```

To use an LLM for scenario compilation (optional):

```bash
export BREAKPOINT_LLM_BASE_URL=https://api.llama.com/compat/v1   # any OpenAI-compatible endpoint
export BREAKPOINT_LLM_API_KEY=...
export BREAKPOINT_LLM_MODEL=<model id>
```

## Headline: best policy so far

**`gated:runs/v2field/policy_v2field.npz` scores 84.1 (SUPERVISED).** The CPG gait alone scores
66.8 in the same audit (`runs/leaderboard3/`). It keeps the learned policy's margins: uphill 20°
and payload 8 kg (both the top of the tested range), stairs 9.4 cm, and shoves from the left /
right of 5.6 / 6.9 N·s at the worst gait phase. It also gets the bare gait's full 120 ms latency
tolerance. Across the five deployment profiles it is best or tied-best everywhere, at 0% failures
in warehouse, home and teleop.

How it was built, in three steps:

1. **v2.** PPO trained from scratch with the corrected learner (bootstrapping on time-limit
   truncation, 16 terrain variants, deterministic best-checkpoint selection) for 420k steps, about
   4 minutes on one CPU core.
2. **v2field.** One deployment-aware hardening round toward the sidewalk and construction profiles.
3. **Latency gate.** The deployment check showed every learned policy failing under control
   latency, while the open-loop CPG (which never reads observations) was immune. A
   latency-specific PPO round did not help: the best-checkpoint guard kept the original. An
   engineering fix did: `gated:` fades the residual out as *measured* link latency rises from 40 ms
   to 80 ms, falling back to the latency-immune gait.

| Policy | Readiness | Margin | Uphill | Payload | Stairs | Latency | Shove from L / R | Compound pairs | Red team fails |
|---|---|---|---|---|---|---|---|---|---|
| CPG gait alone | 66.8 | 0.50 | 9.1° | 3.3 kg | 5.6 cm | 120 ms | 4.4 / 4.4 N·s | 1 | 2–3/5 |
| v1 + hardening round 1 | 77.2 | 0.56 | 16.3° | 6.3 kg | 7.0 cm | 40 ms | 8.8 / 6.3 N·s | 1 | 2/5 |
| v2 (fixed PPO, no hardening) | 73.5 | 0.54 | 9.7° | 8.0 kg | 7.5 cm | 40 ms | 4.4 / 5.0 N·s | 1 | 5/5 |
| v2 + deployment-aware hardening | 82.6 | 0.61 | 20° | 8.0 kg | 9.4 cm | 60 ms | 5.6 / 6.9 N·s | 0 | 2/5 |
| **…+ latency gate** | **84.1** | **0.65** | **20°** | **8.0 kg** | **9.4 cm** | **120 ms** | **5.6 / 6.9 N·s** | 1 | **2/5** |

(Rows 1 and 4–5 are from `runs/leaderboard3/`, rows 2–3 from `runs/leaderboard2/`. Each run
uses identical code, seeds and search budget. Red-team counts for the CPG vary between runs
because the attacks are proposed from each run's own measured weak spots.)

![report](docs/report.png)

The final leaderboard (`runs/final/report.html`) re-audits CPG, v2, v2field and gated v2field in
one run. It confirms the scores above (66.8 / 73.5 / 82.6 / 84.1) and adds a deployment-risk
table, with 30 worlds per profile:

![deployment risk](docs/report_deploy.png)

### Deployment check: "if we ship it there, how often does it fall?"

`python -m breakpoint deploy --policy <p> --trials 60` samples 60 independent worlds from each
deployment profile (a distribution over terrain, friction, payload, latency, noise and pushes).
Every world gets its own seed. The command reports the failure rate with a 95% upper bound and
the dominant causes. It exits non-zero if the bound exceeds `--max-fail`, so it can gate a release.

| Profile | CPG gait | v1 + hardening | v2 | v2field | **gated v2field** |
|---|---|---|---|---|---|
| warehouse | 6.7% (UB 14.0%) | 6.7% | 1.7% | 0.0% | **0.0% (UB 4.9%)** |
| home | 6.7% (UB 14.0%) | 18.3% | 1.7% | 0.0% | **0.0% (UB 4.9%)** |
| sidewalk | 6.7% (UB 14.0%) | 8.3% | 8.3% | 10.0% | **5.0% (UB 11.9%)** |
| construction | 31.7% (UB 42.1%) | 18.3% | 15.0% | 13.3% | **13.3% (UB 22.1%)** |
| teleop (40–100 ms) | **0.0% (UB 4.9%)** | 35.0% | 28.3% | 10.0% | **0.0% (UB 4.9%)** |

What the lab found:

- **Margins and deployment risk disagree, and both matter.** v1 + hardening has strong push
  margins but fails 18% of *home* worlds, all from low friction. The leaderboard's
  single-axis friction margin (0.23) hinted at this; the deployment check measures the cost.
- **Latency is the learned policies' blind spot, and training didn't fix it.** Under teleop
  latency every residual policy fails 10–35% of worlds, all latency-dominated, while the open-loop
  CPG fails 0%. A latency-focused PPO round (`runs/v3lat`) didn't improve the selection score, so
  the guard kept the original. Gating the residual on measured link latency did fix it.
- **v1 looked fine in training but wasn't.** It walked under stochastic training noise but stalled
  when run deterministically, scoring below the bare gait it was built on. That motivated the
  deterministic best-checkpoint selection now built into `train` and `harden`.
- **More hardening isn't always better.** v1's second round (`runs/hardened2`) fixed only 2 of its
  11 counterexamples, and its red-team failures rose from 2 to 5 (76.6 vs 77.2 in
  `runs/leaderboard/`). Its own before/after report showed a small gain; the leaderboard's fresh
  search did not.
- **Compound fragility is real.** Pairs of stressors that each pass alone, at 50–75% of their own
  breaking points, fail together, for example *stairs + payload*. Single-axis reports miss these.
- **The failure boundary has a counter-intuitive pocket.** At friction 0.05 a robot can survive a
  side shove that topples it on concrete, because it slides instead of tripping. On that ice it
  also can't make forward progress at all.

![compound stress](docs/report_compound.png)

### Conventions

Push directions are named by the side the shove comes **from**, in the robot's frame. The robot
faces +x, and its left is +y. `direction_deg` is the force direction: 0 pushes it forward (from the
rear), +90 pushes it toward its left (from its right). An independent review caught an early
version that had left and right mirrored; the committed results were migrated and a physical
regression test now pins the convention.

## Bring your own policy / library

- **Audit any controller.** `--policy py:package.module:factory` loads `factory()`, which returns
  an `obs -> action` callable or a `Policy`. That covers an SB3 model, an ONNX session or a
  hand-written controller. `examples/my_controller.py` is a lateral-balance reflex. Auditing it
  shows the intuition is only partly right. Compared with the bare gait, it raises the margin for
  shoves from the right (4.4 → 5.0 N·s) and from the rear-left (3.1 → 3.8). It lowers the margin for
  shoves from the left (4.4 → 3.8) and from the rear-right (6.3 → 3.8), and drops payload from
  3.3 kg to 2.3 kg.
- **Train with any RL library.** `breakpoint.gym_env.BreakpointEnv` is a Gymnasium env (it passes
  `check_env`). It reports `terminated` for falls and `truncated` for time limits, and can take a
  `ScenarioSampler` for domain randomisation.

## The hardening loop

```
policy ──► probe (17 axes) ──► hunt (CEM + MAP-Elites atlas) ──► shrink ──► suite/*.json
   ▲                                                                           │
   └──────── PPO fine-tune (30% failure replay) ◄───────────────────────────────┘
                     │
                     └──► re-audit ──► report.html (before vs after) + regress (CI)
```

Each shrunk counterexample is a JSON file with a scenario and seed. `breakpoint regress` replays
the suite on 3 seeds and exits non-zero if any case fails, so a robot's failure history becomes
a unit-test suite.

## Honest limitations

- The robot is a generic 6 kg quadruped, not a calibrated model of any commercial platform. Its
  margins show *relative* robustness, not certified hardware limits.
- CPU training budgets are small (minutes, not billions of steps). A briefly trained residual
  policy can be **worse** than the bare CPG on some axes. The report is designed to catch that, and
  it does.
- Static search cannot prove the absence of failures. The report always states the search budget.
- The image heuristic is a cheap, explainable prior, not 3D reconstruction. A vision LLM improves it.
- The humanoid lab is a reduced model (a linear inverted pendulum with a constant CoM height, no angular
  momentum, no swing-leg dynamics). It compares designs; it does not replace whole-body simulation.
  The biped compensates latency with a Smith predictor; the wheeled base acts on the raw delayed
  measurement, which is conservative for the wheels. Its tip-over threshold is a heuristic.
- The learned stepper reads the true current centre-of-mass position and velocity, while the analytic
  controller reads the latency-delayed (Smith-predicted) capture-point estimate, and the imitation labels
  come from the true state. Every learned-versus-analytic comparison here, especially with latency or a
  corrupted estimate, gives the network that advantage; removing it means retraining on delayed inputs.
- Push envelopes come from bisection, which assumes that surviving a shove means surviving every smaller
  one. That holds for the analytic controller in clean conditions but not for a learned stepper (the
  published one first falls at 78 N·s from the front yet survives 92) or under estimate errors; the
  estimate-error audit therefore reports the first fall on a grid, which in turn can miss a hole narrower
  than its 4 N·s spacing. No finite search proves a learned policy safe below a number.
- The humanoid learning results are small-budget CPU runs (mostly single seeds; three seeds for the
  published recipe; 32,000 episodes of PPO; a few thousand labelled states for imitation). "PPO did not learn to step" means with these settings and this
  budget, not that it cannot. The imitation teacher is the analytic controller in the same simulator, so
  the learned stepper can at best match it; on a robot the teacher would be teleoperation or a slower
  optimisation-based controller, with their own errors.

See `reports/Legged robot robustness platform.md` for the research behind these design choices
(the notes it draws on are in `research_notes/`). `scripts/reproduce.sh` re-runs every committed
result.
