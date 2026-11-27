// shield.hpp: runtime assurance for the learned stepper (the Simplex architecture), as allocation-free C++17.
//
// The learned footstep is used only while it lands within `tol` metres of the analytic capture-point
// footstep, both after the leg and lateral reach limits; otherwise the analytic step is taken (a zero
// correction). Mirrors breakpoint/humanoid_rl.py shielded()/reach_clip() and site/assets/policy.js;
// tests/test_cpp.py checks all three agree. The monitor is a few multiplies: it costs nothing next to the
// network, and unlike the network it can be reviewed line by line.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "policy.hpp"

namespace breakpoint {

struct ReachLimits {
  double max_step = 0.55;          // humanoid.py Humanoid.max_step
  double max_lateral_step = 0.40;  // humanoid.py Humanoid.max_lateral_step
};

inline std::array<double, 2> reach_clip(double x, double y, const ReachLimits& r) {
  const double n = std::hypot(x, y);
  if (n > r.max_step) { x *= r.max_step / n; y *= r.max_step / n; }
  return {x, std::clamp(y, -r.max_lateral_step, r.max_lateral_step)};
}

struct ShieldedStep {
  std::array<double, 2> correction;  // what recover() adds to the analytic step
  bool learned;                      // true if the learned policy kept authority
};

inline ShieldedStep shielded_forward(const StepPolicyNet& net, const std::array<double, StepPolicyNet::kObs>& obs,
                                     double tol = 0.10, const ReachLimits& r = {}) {
  const auto c = net.forward(obs);
  const auto a = reach_clip(obs[8] + c[0], obs[9] + c[1], r);
  const auto e = reach_clip(obs[8], obs[9], r);
  const bool ok = std::hypot(a[0] - e[0], a[1] - e[1]) <= tol;
  return {ok ? c : std::array<double, 2>{0.0, 0.0}, ok};
}

}  // namespace breakpoint
