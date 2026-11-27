// policy.hpp: the learned stepping policy's actor (breakpoint/humanoid_rl.py) as allocation-free C++17.
//
// Weights come from a plain-text export (scripts/export_policy.py): a header line
//   mode max_residual n_layers
// then the observation mean and variance (10 numbers each), then for every layer
//   n_in n_out, followed by n_in*n_out weights (row-major, W[i][j]) and n_out biases.
// forward() normalises the observation, runs tanh hidden layers and a linear output, and returns the
// footstep correction exactly as StepPolicy.deterministic() does in Python (tests/test_cpp.py checks it).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace breakpoint {

class StepPolicyNet {
 public:
  static constexpr int kObs = 10;
  static constexpr int kMaxWidth = 256;

  explicit StepPolicyNet(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    int layers = 0;
    f >> mode_ >> max_out_ >> layers;
    if (mode_ != "residual" && mode_ != "scratch")  // a hip policy commands the torso, not the footstep
      throw std::runtime_error("unsupported policy mode " + mode_ + " in " + path);
    for (double& v : mean_) f >> v;
    for (double& v : sd_) { f >> v; v = std::sqrt(v + 1e-8); }
    for (int l = 0; l < layers; ++l) {
      int n_in = 0, n_out = 0;
      f >> n_in >> n_out;
      if (n_in > kMaxWidth || n_out > kMaxWidth) throw std::runtime_error("layer too wide");
      W_.emplace_back(static_cast<std::size_t>(n_in) * n_out);
      b_.emplace_back(n_out);
      for (double& w : W_.back()) f >> w;
      for (double& b : b_.back()) f >> b;
      dims_.push_back({n_in, n_out});
    }
    if (!f) throw std::runtime_error("truncated policy file " + path);
  }

  // The correction recover() adds to the analytic footstep. No allocation: fixed stack buffers.
  std::array<double, 2> forward(const std::array<double, kObs>& obs) const {
    std::array<double, kMaxWidth> a{}, nxt{};
    const bool scratch = mode_ == "scratch";
    for (int i = 0; i < kObs; ++i) {
      const double o = (scratch && (i == 8 || i == 9)) ? 0.0 : obs[i];  // scratch never sees the analytic step
      a[i] = std::clamp((o - mean_[i]) / sd_[i], -5.0, 5.0);
    }
    for (std::size_t l = 0; l < W_.size(); ++l) {
      const auto [n_in, n_out] = dims_[l];
      for (int j = 0; j < n_out; ++j) {
        double s = b_[l][j];
        for (int i = 0; i < n_in; ++i) s += a[i] * W_[l][static_cast<std::size_t>(i) * n_out + j];
        nxt[j] = l + 1 < W_.size() ? std::tanh(s) : s;
      }
      std::copy(nxt.begin(), nxt.begin() + n_out, a.begin());
    }
    std::array<double, 2> out{max_out_ * std::clamp(a[0], -1.0, 1.0), max_out_ * std::clamp(a[1], -1.0, 1.0)};
    if (scratch) { out[0] -= obs[8]; out[1] -= obs[9]; }  // the whole footstep: cancel the analytic one
    return out;
  }

  const std::string& mode() const { return mode_; }

 private:
  std::string mode_;
  double max_out_ = 0.15;
  std::array<double, kObs> mean_{}, sd_{};
  std::vector<std::vector<double>> W_, b_;
  std::vector<std::pair<int, int>> dims_;
};

}  // namespace breakpoint
