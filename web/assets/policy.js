// A learned stepping policy in the browser: the actor network trained by breakpoint/humanoid_rl.py (or by
// imitation, breakpoint/imitation.py), exported to JSON by scripts/build_site.py. Forward pass only: normalise,
// tanh hidden layers, linear output, then the correction recover() adds to the analytic footstep, exactly as
// StepPolicy.deterministic() in Python. Also the lab's two stress tools for it, ported from humanoid_rl.py:
// a fast-gradient-sign observation attack (adversarialStepper) and the Simplex-style runtime shield (shielded).
(function (root) {
  "use strict";
  const ATTACKABLE = [0, 1, 2, 3, 4, 5]; // CoM position, velocity and the estimated capture point

  function makeStepper(w) {
    const W = w.W, b = w.b, mean = w.obs_mean, sd = w.obs_var.map((v) => Math.sqrt(v + 1e-8)), maxR = w.max_residual;
    const scratch = w.mode === "scratch"; // the policy picks the whole footstep and never sees the analytic one
    // correction for the step the policy chooses from `seen`, applied relative to the analytic step in `obs`
    function act(seen, obs) {
      const inp = scratch ? seen.map((o, i) => (i === 8 || i === 9 ? 0 : o)) : seen;
      let h = inp.map((o, i) => Math.max(-5, Math.min(5, (o - mean[i]) / sd[i])));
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
    }
    const stepper = (obs) => act(obs, obs);
    stepper.act = act;
    return stepper;
  }

  // humanoid_rl.fgsm_observation: move each attackable input by ±eps to shorten the step most
  function adversarialStepper(stepper, eps, hstep = 1e-4) {
    return function (obs) {
      const n = Math.hypot(obs[8], obs[9]) + 1e-9, dx = obs[8] / n, dy = obs[9] / n;
      const along = (o) => { const c = stepper.act(o, o); return (o[8] + c[0]) * dx + (o[9] + c[1]) * dy; };
      const attacked = obs.slice();
      for (const i of ATTACKABLE) {
        const up = obs.slice(), dn = obs.slice();
        up[i] += hstep; dn[i] -= hstep;
        const g = (along(up) - along(dn)) / (2 * hstep);
        attacked[i] -= eps * Math.sign(g);
      }
      return stepper.act(attacked, obs);
    };
  }

  // humanoid_rl.reach_clip / shielded: fall back to the analytic step (zero correction) when the step the
  // learned correction leads to lands more than tol from the analytic one, both after the reach limits
  function reachClip(x, y, robot) {
    const n = Math.hypot(x, y);
    if (n > robot.max_step) { x *= robot.max_step / n; y *= robot.max_step / n; }
    return [x, Math.max(-robot.max_lateral_step, Math.min(robot.max_lateral_step, y))];
  }
  function shielded(stepper, robot, tol = 0.10, log = null) {
    return function (obs) {
      const c = stepper(obs);
      const a = reachClip(obs[8] + c[0], obs[9] + c[1], robot), e = reachClip(obs[8], obs[9], robot);
      const ok = Math.hypot(a[0] - e[0], a[1] - e[1]) <= tol;
      if (log) log.push(ok);
      return ok ? c : [0, 0];
    };
  }

  const api = { makeStepper, adversarialStepper, shielded, reachClip };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.BreakpointPolicy = api;
})(typeof window !== "undefined" ? window : globalThis);
