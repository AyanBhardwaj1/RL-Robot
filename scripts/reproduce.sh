#!/usr/bin/env bash
# Reproduces every committed result in runs/ (CPU only, ~40 min on 4 cores).
# Each step is independent; comment out what you don't need.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. v1 lineage. NOTE: the committed v1 was trained before the learner fixes (truncation
#    bootstrap, terrain variety, best-checkpoint selection), so a re-run gives a stronger v1.
python -m breakpoint train   --steps 240000 --out runs/policy_v1.npz --seed 0
python -m breakpoint harden  --policy runs/policy_v1.npz --out runs/hardened  --steps 100000 --hunt-gens 4
python -m breakpoint harden  --policy runs/hardened/policy_hardened.npz --out runs/hardened2 --steps 200000 --hunt-gens 5 --seed 7

# 2. v2: fixed learner + deterministic model selection, then deployment-aware hardening
python -m breakpoint train   --steps 420000 --out runs/v2/policy_v2.npz --seed 11
python -m breakpoint harden  --policy runs/v2/policy_v2.npz --out runs/v2field --steps 240000 --hunt-gens 4 \
                             --profile sidewalk,construction --seed 21

# 2b. latency-focused PPO round (did not beat the original; the selection guard keeps it)
python -m breakpoint harden  --policy runs/v2field/policy_v2field.npz --out runs/v3lat --steps 240000 --hunt-gens 4 \
                             --profile sidewalk,teleop --seed 33

# 3. side-by-side audits and deployment checks
python -m breakpoint leaderboard cpg runs/hardened/policy_hardened.npz runs/v2/policy_v2.npz \
                             runs/v2field/policy_v2field.npz --out runs/leaderboard2
python -m breakpoint leaderboard cpg runs/v2field/policy_v2field.npz gated:runs/v2field/policy_v2field.npz \
                             --out runs/leaderboard3
for p in cpg runs/hardened/policy_hardened.npz runs/v2/policy_v2.npz runs/v2field/policy_v2field.npz \
         gated:runs/v2field/policy_v2field.npz; do
  python -m breakpoint deploy --policy "$p" --trials 60 || true   # non-zero = over the failure budget
done

# 4. regression gate on the shrunk counterexamples
python -m breakpoint regress --policy runs/v2field/policy_v2field.npz --suite runs/v2field/suite || true

# 4b. policy compression judged by breaking points
python -m breakpoint quantize --policy runs/v2field/policy_v2field.npz --gated --out runs/quantize

# 5. humanoid lab: envelopes and job odds, hazard log, design levers, fleet fit, teleop episode filter
python -m breakpoint humanoid --trials 150 --out runs/humanoid/baseline.json
python -m breakpoint hazards  --out runs/humanoid/hazards.md
python -m breakpoint design   --trials 150 --out runs/humanoid/levers.json
python -m breakpoint fleet    --log runs/fleet/tote-handling.jsonl --out runs/fleet/tote-handling.json
python -m breakpoint episodes --demo 200 --write-demo runs/episodes/teleop-demo.jsonl --out runs/episodes/teleop-demo.json
python -m breakpoint chunking --out runs/humanoid/chunking.json

# 6. humanoid learning. Published stepper: imitation of the analytic controller (behaviour cloning + 4 DAgger
#    rounds). For comparison: the same policy after PPO fine-tuning, stepping learned from scratch by PPO,
#    and the hip strategy learned by PPO. Then the C++ export of the published stepper, and fall prediction.
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --out runs/humanoid/rl
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --finetune 120 --out runs/humanoid/rl_imitate
python -m breakpoint humanoid-rl --mode scratch --iterations 250 --seed 5 --out runs/humanoid/rl_scratch
python -m breakpoint humanoid-rl --mode hip --iterations 100 --seed 3 --out runs/humanoid/rl_hip
# supporting runs behind the research notes (not shown on the site): cloning without DAgger, network size,
# adversarial training inside DAgger, and reward-only PPO with a dense touchdown reward
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 0 --out runs/humanoid/extra/clone_only
for h in 8 16 32; do
  python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --hidden $h --out runs/humanoid/extra/imitate_h$h
done
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --adv-eps 0.02 --out runs/humanoid/extra/imitate_adv2
python -m breakpoint humanoid-rl --mode scratch --iterations 250 --seed 5 --touchdown-cost 1.0 --out runs/humanoid/extra/scratch_dense
# seed variation: the published imitation recipe on two more seeds, reward-only PPO on one more
for s in 1 2; do
  python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --seed $s --out runs/humanoid/extra/imitate_s$s
done
python -m breakpoint humanoid-rl --mode scratch --iterations 250 --seed 6 --out runs/humanoid/extra/scratch_s6
# audit-driven data: seed 1 again, with 30% of each DAgger round aimed at the heavy-load weak spot its audit found
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --seed 1 --focus 0.3 --out runs/humanoid/extra/imitate_s1_focus
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --seed 1 --focus 0.3 --adv-eps 0.02 --out runs/humanoid/extra/imitate_s1_focus_adv2
# hole-targeted data: aim 20% of each DAgger round at the holes the published policy's hole scan found
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --focus 0.2 --focus-holes runs/humanoid/rl/evaluation.json --out runs/humanoid/extra/imitate_holes
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --focus 0.3 --focus-holes runs/humanoid/rl/evaluation.json --focus-mix --out runs/humanoid/extra/imitate_holes_payload
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --seed 2 --focus 0.3 --focus-holes runs/humanoid/extra/imitate_s2/evaluation.json --focus-mix --out runs/humanoid/extra/imitate_s2_holes_payload
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --seed 2 --focus 0.3 --focus-holes runs/humanoid/extra/imitate_s2_holes_payload/evaluation.json --focus-mix --out runs/humanoid/extra/imitate_s2_holes_payload_r2
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --seed 2 --focus 0.3 --focus-holes runs/humanoid/extra/imitate_s2/evaluation.json runs/humanoid/extra/imitate_s2_holes_payload/evaluation.json runs/humanoid/extra/imitate_s2_holes_payload_r2/evaluation.json --focus-mix --out runs/humanoid/extra/imitate_s2_accumulated
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --seed 2 --focus 0.3 --focus-holes runs/humanoid/extra/imitate_s2/evaluation.json runs/humanoid/extra/imitate_s2_holes_payload/evaluation.json runs/humanoid/extra/imitate_s2_holes_payload_r2/evaluation.json runs/humanoid/extra/imitate_s2_accumulated/evaluation.json --focus-mix --out runs/humanoid/extra/imitate_s2_accumulated_r4
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --seed 2 --focus 0.3 --focus-holes runs/humanoid/extra/imitate_s2/evaluation.json runs/humanoid/extra/imitate_s2_holes_payload/evaluation.json runs/humanoid/extra/imitate_s2_holes_payload_r2/evaluation.json runs/humanoid/extra/imitate_s2_accumulated/evaluation.json --focus-mix --adv-eps 0.02 --out runs/humanoid/extra/imitate_s2_accumulated_r4_adv2
python -m breakpoint humanoid-rl --mode imitate --episodes 150 --dagger 4 --seed 2 --focus 0.3 --focus-holes runs/humanoid/extra/imitate_s2/evaluation.json runs/humanoid/extra/imitate_s2_holes_payload/evaluation.json runs/humanoid/extra/imitate_s2_holes_payload_r2/evaluation.json runs/humanoid/extra/imitate_s2_accumulated/evaluation.json runs/humanoid/extra/imitate_s2_accumulated_r4_adv2/evaluation.json --focus-mix --adv-eps 0.02 --out runs/humanoid/extra/imitate_s2_accumulated_r5_adv2
python scripts/export_policy.py runs/humanoid/rl/stepper.npz runs/humanoid/rl/stepper.txt
python -m breakpoint fall-predict --out runs/humanoid/fall_predict.json
