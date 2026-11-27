// A learned residual stepping policy in the browser: the actor network trained by breakpoint/humanoid_rl.py,
// exported to JSON by scripts/build_site.py. Forward pass only: normalise, tanh hidden layers, linear output,
// then the residual is MAX_RESIDUAL * clip(mean, -1, 1), exactly as StepPolicy.deterministic() in Python.
(function (root) {
  "use strict";
  function makeStepper(w) {
    const W = w.W, b = w.b, mean = w.obs_mean, sd = w.obs_var.map((v) => Math.sqrt(v + 1e-8)), maxR = w.max_residual;
    const scratch = w.mode === "scratch"; // the policy picks the whole footstep and never sees the analytic one
    return function stepper(obs) {
      const seen = scratch ? obs.map((o, i) => (i === 8 || i === 9 ? 0 : o)) : obs;
      let h = seen.map((o, i) => Math.max(-5, Math.min(5, (o - mean[i]) / sd[i])));
      for (let l = 0; l < W.length; l++) {
        const out = new Array(b[l].length).fill(0);
        for (let j = 0; j < out.length; j++) {
          let s = b[l][j];
          for (let i = 0; i < h.length; i++) s += h[i] * W[l][i][j];
          out[j] = l < W.length - 1 ? Math.tanh(s) : s;
        }
        h = out;
      }
      const out = h.map((a) => maxR * Math.max(-1, Math.min(1, a)));
      return scratch ? [out[0] - obs[8], out[1] - obs[9]] : out; // recover() adds this to the analytic step
    };
  }
  const api = { makeStepper };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.BreakpointPolicy = api;
})(typeof window !== "undefined" ? window : globalThis);
