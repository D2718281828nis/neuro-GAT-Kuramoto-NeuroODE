/* Tiny numerical engine for the Neural ODE site: dense nets with manual
   backprop, fixed-step ODE solvers with exact backprop through every stage,
   an adaptive solver for analytic fields, and Adam. No dependencies; runs in
   the browser (window.NE) and in Node (module.exports) for gradient checks. */
(function (root) {
  "use strict";

  function rng(seed) {
    let s = (seed * 2654435761) >>> 0 || 1;
    return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
  }
  function gauss(r) { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }

  /* Dense network: sizes [in, h1, ..., out]; hidden activation tanh or relu;
     linear output. Parameters live in one Float64Array so Adam is one loop. */
  class Net {
    constructor(sizes, opts = {}) {
      this.sizes = sizes; this.act = opts.act || "tanh"; this.off = []; let n = 0;
      for (let l = 0; l < sizes.length - 1; l++) { this.off.push(n); n += sizes[l] * sizes[l + 1] + sizes[l + 1]; }
      this.n = n; this.p = new Float64Array(n); this.g = new Float64Array(n);
      this.m = new Float64Array(n); this.v = new Float64Array(n); this.t = 0;
      const r = rng(opts.seed || 1), scale = opts.scale == null ? 1 : opts.scale;
      for (let l = 0; l < sizes.length - 1; l++) {
        const a = sizes[l], b = sizes[l + 1], o = this.off[l], std = scale * Math.sqrt(1 / a);
        for (let k = 0; k < a * b; k++) this.p[o + k] = gauss(r) * std;
        for (let k = 0; k < b; k++) this.p[o + a * b + k] = opts.biasScale ? gauss(r) * opts.biasScale : 0;
      }
      if (opts.zeroLast) { const l = sizes.length - 2, o = this.off[l]; for (let k = 0; k < sizes[l] * sizes[l + 1]; k++) this.p[o + k] *= opts.zeroLast; }
    }
    /* Returns the list of layer outputs; the last entry is the network output. */
    forward(x) {
      const L = this.sizes.length - 1, hs = [x], P = this.p, relu = this.act === "relu";
      let h = x;
      for (let l = 0; l < L; l++) {
        const a = this.sizes[l], b = this.sizes[l + 1], o = this.off[l], bo = o + a * b, z = new Float64Array(b), last = l === L - 1;
        for (let j = 0; j < b; j++) {
          let s = P[bo + j]; const r = o + j * a;
          for (let i = 0; i < a; i++) s += P[r + i] * h[i];
          z[j] = last ? s : relu ? (s > 0 ? s : 0) : Math.tanh(s);
        }
        hs.push(z); h = z;
      }
      return hs;
    }
    out(x) { const hs = this.forward(x); return hs[hs.length - 1]; }
    /* Vector-Jacobian product: accumulates dL/dθ into this.g, returns dL/dx. */
    backward(hs, gy) {
      const L = this.sizes.length - 1, P = this.p, G = this.g, relu = this.act === "relu";
      let g = Float64Array.from(gy);
      for (let l = L - 1; l >= 0; l--) {
        const a = this.sizes[l], b = this.sizes[l + 1], o = this.off[l], bo = o + a * b, hin = hs[l], hout = hs[l + 1];
        if (l < L - 1) for (let j = 0; j < b; j++) g[j] *= relu ? (hout[j] > 0 ? 1 : 0) : 1 - hout[j] * hout[j];
        const gin = new Float64Array(a);
        for (let j = 0; j < b; j++) {
          const gj = g[j]; if (gj === 0) continue;
          G[bo + j] += gj; const r = o + j * a;
          for (let i = 0; i < a; i++) { G[r + i] += gj * hin[i]; gin[i] += P[r + i] * gj; }
        }
        g = gin;
      }
      return g;
    }
    zero() { this.g.fill(0); }
    adam(lr, clip = 5) {
      const n = this.n, G = this.g; let norm = 0;
      for (let i = 0; i < n; i++) norm += G[i] * G[i];
      norm = Math.sqrt(norm); const c = norm > clip ? clip / norm : 1;
      this.t++; const b1 = 0.9, b2 = 0.999, f1 = 1 - b1 ** this.t, f2 = 1 - b2 ** this.t;
      for (let i = 0; i < n; i++) {
        const g = G[i] * c;
        this.m[i] = b1 * this.m[i] + (1 - b1) * g; this.v[i] = b2 * this.v[i] + (1 - b2) * g * g;
        this.p[i] -= lr * (this.m[i] / f1) / (Math.sqrt(this.v[i] / f2) + 1e-8); G[i] = 0;
      }
      return norm;
    }
  }

  const axpy = (y, a, x) => { const r = new Float64Array(y.length); for (let i = 0; i < y.length; i++) r[i] = y[i] + a * x[i]; return r; };
  const addTo = (y, a, x) => { for (let i = 0; i < y.length; i++) y[i] += a * x[i]; };
  const EVALS = { euler: 1, midpoint: 2, rk4: 4 };

  /* Fixed-step integration of dz/dt = net(z) over the step list dts, keeping
     every stage cache so the backward pass is exact (discretize-then-optimize). */
  function odeForward(net, z0, dts, method) {
    let z = Float64Array.from(z0); const states = [z], recs = [];
    const f = (y) => { const c = net.forward(y); return [c, c[c.length - 1]]; };
    for (const dt of dts) {
      if (method === "euler") {
        const [c1, k1] = f(z); recs.push([c1]); z = axpy(z, dt, k1);
      } else if (method === "midpoint") {
        const [c1, k1] = f(z), [c2, k2] = f(axpy(z, dt / 2, k1)); recs.push([c1, c2]); z = axpy(z, dt, k2);
      } else {
        const [c1, k1] = f(z), [c2, k2] = f(axpy(z, dt / 2, k1)), [c3, k3] = f(axpy(z, dt / 2, k2)), [c4, k4] = f(axpy(z, dt, k3));
        recs.push([c1, c2, c3, c4]);
        const n = new Float64Array(z.length);
        for (let i = 0; i < z.length; i++) n[i] = z[i] + dt * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6;
        z = n;
      }
      states.push(z);
    }
    return { states, recs };
  }

  /* Reverse pass. gStates maps state index -> dL/dz at that state (sparse, so a
     loss on several observation times works). Returns dL/dz0; param grads go to net.g. */
  function odeBackward(net, fwd, dts, method, gStates) {
    const d = fwd.states[0].length; let a = new Float64Array(d);
    const add = (k) => { if (gStates[k]) addTo(a, 1, gStates[k]); };
    for (let k = dts.length; k >= 1; k--) {
      add(k); const dt = dts[k - 1], c = fwd.recs[k - 1];
      if (method === "euler") {
        const g = net.backward(c[0], axpy(new Float64Array(d), dt, a)); a = axpy(a, 1, g);
      } else if (method === "midpoint") {
        const g2 = net.backward(c[1], axpy(new Float64Array(d), dt, a)); const az = axpy(a, 1, g2);
        const g1 = net.backward(c[0], axpy(new Float64Array(d), dt / 2, g2)); addTo(az, 1, g1); a = az;
      } else {
        const gk1 = axpy(new Float64Array(d), dt / 6, a), gk2 = axpy(new Float64Array(d), dt / 3, a), gk3 = axpy(new Float64Array(d), dt / 3, a), gk4 = axpy(new Float64Array(d), dt / 6, a);
        const az = Float64Array.from(a);
        let g = net.backward(c[3], gk4); addTo(az, 1, g); addTo(gk3, dt, g);
        g = net.backward(c[2], gk3); addTo(az, 1, g); addTo(gk2, dt / 2, g);
        g = net.backward(c[1], gk2); addTo(az, 1, g); addTo(gk1, dt / 2, g);
        g = net.backward(c[0], gk1); addTo(az, 1, g); a = az;
      }
    }
    add(0); return a;
  }

  /* Analytic-field solvers for the playground: f(t,z) -> [dx,dy]. Returns the
     accepted points, the number of field evaluations, and rejected steps. */
  function solve(f, z0, T, h, method, tol) {
    const pts = [[0, z0[0], z0[1]]]; let nfe = 0, rejected = 0;
    const F = (t, z) => { nfe++; return f(t, z); };
    const sgn = T < 0 ? -1 : 1, span = Math.abs(T);
    if (method === "adaptive") {
      let t = 0, z = z0.slice(), dt = Math.min(0.1, span), k1 = F(0, z);
      while (t < span - 1e-12 && pts.length < 4000) {
        dt = Math.min(dt, span - t); const s = sgn * dt;
        const k2 = F(sgn * (t + dt / 2), [z[0] + s * k1[0] / 2, z[1] + s * k1[1] / 2]);
        const k3 = F(sgn * (t + 3 * dt / 4), [z[0] + 3 * s * k2[0] / 4, z[1] + 3 * s * k2[1] / 4]);
        const zn = [z[0] + s * (2 * k1[0] + 3 * k2[0] + 4 * k3[0]) / 9, z[1] + s * (2 * k1[1] + 3 * k2[1] + 4 * k3[1]) / 9];
        const k4 = F(sgn * (t + dt), zn);
        const e0 = s * (-5 * k1[0] / 72 + k2[0] / 12 + k3[0] / 9 - k4[0] / 8), e1 = s * (-5 * k1[1] / 72 + k2[1] / 12 + k3[1] / 9 - k4[1] / 8);
        const err = Math.hypot(e0, e1) / (1 + Math.hypot(z[0], z[1]));
        if (err <= tol || dt < 1e-6) { t += dt; z = zn; k1 = k4; pts.push([sgn * t, z[0], z[1]]); }
        else rejected++;
        dt *= Math.min(4, Math.max(0.2, 0.9 * Math.pow(tol / Math.max(err, 1e-16), 1 / 3)));
      }
      return { pts, nfe, rejected };
    }
    const n = Math.max(1, Math.ceil(span / h - 1e-9)), dt = sgn * span / n; let z = z0.slice();
    for (let k = 0; k < n; k++) {
      const t = k * dt; let zn;
      if (method === "euler") { const a = F(t, z); zn = [z[0] + dt * a[0], z[1] + dt * a[1]]; }
      else if (method === "midpoint") { const a = F(t, z), b = F(t + dt / 2, [z[0] + dt * a[0] / 2, z[1] + dt * a[1] / 2]); zn = [z[0] + dt * b[0], z[1] + dt * b[1]]; }
      else {
        const a = F(t, z), b = F(t + dt / 2, [z[0] + dt * a[0] / 2, z[1] + dt * a[1] / 2]), c = F(t + dt / 2, [z[0] + dt * b[0] / 2, z[1] + dt * b[1] / 2]), e = F(t + dt, [z[0] + dt * c[0], z[1] + dt * c[1]]);
        zn = [z[0] + dt * (a[0] + 2 * b[0] + 2 * c[0] + e[0]) / 6, z[1] + dt * (a[1] + 2 * b[1] + 2 * c[1] + e[1]) / 6];
      }
      z = zn; if (!isFinite(z[0]) || !isFinite(z[1]) || Math.abs(z[0]) > 1e6) break;
      pts.push([t + dt, z[0], z[1]]);
    }
    return { pts, nfe, rejected };
  }

  const sigmoid = (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));
  const api = { rng, gauss, Net, odeForward, odeBackward, solve, sigmoid, EVALS };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.NE = api;
})(typeof self !== "undefined" ? self : this);
