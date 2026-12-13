/* Interactive demos for the Neural ODE explorer. Depends on engine.js (window.NE). */
{
  const $ = (id) => document.getElementById(id);
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const NE = window.NE;
  const tr = window.tr || ((x) => x), L2 = window.L2 || ((en) => en);

  /* ---------- theme colours (canvas needs resolved values) ---------- */
  const COL = {};
  const KEYS = ["bg", "sea", "sea2", "ink", "ink2", "rule", "brown", "route", "mlp", "node", "c0", "c1", "panel", "s1", "s2", "s3"];
  const readCol = () => { const s = getComputedStyle(document.documentElement); for (const k of KEYS) COL[k] = s.getPropertyValue("--" + k).trim(); };
  readCol();
  const redraws = new Set();
  const themeChanged = () => { readCol(); redraws.forEach((f) => f()); };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", themeChanged);
  new MutationObserver(themeChanged).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  window.addEventListener("langchange", themeChanged);

  const hexRgb = (h) => { const n = parseInt(h.replace("#", ""), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
  const rgba = (h, a) => { const [r, g, b] = hexRgb(h); return `rgba(${r},${g},${b},${a})`; };
  const mix = (h1, h2, t) => { const a = hexRgb(h1), b = hexRgb(h2); return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",")})`; };
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (v, d = 3) => { if (v == null || !isFinite(v)) return "–"; const a = Math.abs(v); return a !== 0 && (a < 1e-3 || a >= 1e4) ? v.toExponential(1) : (+v.toFixed(d)).toString(); };

  /* ---------- visibility + one animation loop ---------- */
  const visible = new Map();
  const io = new IntersectionObserver((es) => es.forEach((e) => visible.set(e.target, e.isIntersecting)), { rootMargin: "100px" });
  const ticks = [];
  const onFrame = (el, fn) => { io.observe(el); ticks.push([el, fn]); };
  let last = performance.now();
  const loop = (now) => { const dt = Math.min(0.05, (now - last) / 1000); last = now; for (const [el, fn] of ticks) if (visible.get(el)) fn(dt, now); requestAnimationFrame(loop); };
  requestAnimationFrame(loop);

  /* ---------- canvas + world view helpers ---------- */
  function canvas(cv, draw) {
    const st = { cv, ctx: cv.getContext("2d"), w: 0, h: 0 };
    st.fit = () => {
      const r = cv.getBoundingClientRect(), d = devicePixelRatio || 1, w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
      if (w !== st.w || h !== st.h) { st.w = w; st.h = h; cv.width = w * d; cv.height = h * d; st.ctx.setTransform(d, 0, 0, d, 0, 0); return true; }
      return false;
    };
    let first = true;
    const ro = new ResizeObserver(() => { if (st.fit() || first) { first = false; draw(); } }); ro.observe(cv);
    redraws.add(draw); st.fit();
    return st;
  }
  const view = (x0, x1, y0, y1) => ({ x0, x1, y0, y1 });
  const X = (st, v, x) => ((x - v.x0) / (v.x1 - v.x0)) * st.w;
  const Y = (st, v, y) => (1 - (y - v.y0) / (v.y1 - v.y0)) * st.h;
  const toWorld = (st, v, ev) => { const r = st.cv.getBoundingClientRect(); return [v.x0 + ((ev.clientX - r.left) / r.width) * (v.x1 - v.x0), v.y1 - ((ev.clientY - r.top) / r.height) * (v.y1 - v.y0)]; };
  const fitSquare = (st, half) => { const a = st.w / st.h; return a >= 1 ? view(-half * a, half * a, -half, half) : view(-half, half, -half / a, half / a); };

  function bg(st, c = COL.sea) { st.ctx.fillStyle = c; st.ctx.fillRect(0, 0, st.w, st.h); }
  function axesCross(st, v) {
    const c = st.ctx; c.strokeStyle = rgba(COL.ink, 0.18); c.lineWidth = 1; c.beginPath();
    c.moveTo(X(st, v, 0), 0); c.lineTo(X(st, v, 0), st.h); c.moveTo(0, Y(st, v, 0)); c.lineTo(st.w, Y(st, v, 0)); c.stroke();
  }
  function arrows(st, v, f, n = 17, color = COL.brown, alpha = 0.7) {
    const c = st.ctx, cell = (v.x1 - v.x0) / n, vals = []; let mx = 1e-9;
    for (let i = 0; i < n; i++) for (let j = 0; j < Math.round((n * (v.y1 - v.y0)) / (v.x1 - v.x0)); j++) {
      const x = v.x0 + (i + 0.5) * cell, y = v.y0 + (j + 0.5) * cell, d = f(0, [x, y]); const m = Math.hypot(d[0], d[1]);
      if (isFinite(m)) { vals.push([x, y, d, m]); mx = Math.max(mx, m); }
    }
    c.strokeStyle = rgba(color, alpha); c.fillStyle = rgba(color, alpha); c.lineWidth = 1.3;
    const px = (cell / (v.x1 - v.x0)) * st.w;
    for (const [x, y, d, m] of vals) {
      const L = px * 0.8 * Math.pow(m / mx, 0.5), ux = d[0] / m, uy = d[1] / m;
      const x0 = X(st, v, x) - (ux * L) / 2, y0 = Y(st, v, y) + (uy * L) / 2, x1 = x0 + ux * L, y1 = y0 - uy * L;
      c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke();
      const hx = Math.min(5, L * 0.35); c.beginPath(); c.moveTo(x1, y1);
      c.lineTo(x1 - ux * hx - uy * hx * 0.5, y1 + uy * hx - ux * hx * 0.5); c.lineTo(x1 - ux * hx + uy * hx * 0.5, y1 + uy * hx + ux * hx * 0.5); c.closePath(); c.fill();
    }
  }
  function path(st, v, pts, color, width = 2.5, dash = null, alpha = 1) {
    const c = st.ctx; if (!pts.length) return; c.save(); c.strokeStyle = rgba(color, alpha); c.lineWidth = width; c.lineJoin = "round"; c.lineCap = "round"; if (dash) c.setLineDash(dash);
    c.beginPath(); pts.forEach((p, i) => (i ? c.lineTo(X(st, v, p[0]), Y(st, v, p[1])) : c.moveTo(X(st, v, p[0]), Y(st, v, p[1])))); c.stroke(); c.restore();
  }
  function dot(st, v, p, color, r = 4, ring = true) {
    const c = st.ctx, x = X(st, v, p[0]), y = Y(st, v, p[1]);
    if (ring) { c.fillStyle = COL.bg; c.beginPath(); c.arc(x, y, r + 2, 0, 7); c.fill(); }
    c.fillStyle = color; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill();
  }
  function cross(st, v, p, color, r = 6) {
    const c = st.ctx, x = X(st, v, p[0]), y = Y(st, v, p[1]); c.lineCap = "round";
    c.strokeStyle = COL.bg; c.lineWidth = 6; c.beginPath(); c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x + r, y - r); c.lineTo(x - r, y + r); c.stroke();
    c.strokeStyle = color; c.lineWidth = 2.5; c.stroke();
  }
  function label(st, text, x, y, color = COL.ink, align = "left") {
    text = tr(text);
    const c = st.ctx; c.font = "600 13px Overpass, system-ui, sans-serif"; c.textAlign = align; c.textBaseline = "middle";
    c.lineWidth = 4; c.strokeStyle = COL.bg; c.strokeText(text, x, y); c.fillStyle = color; c.fillText(text, x, y);
  }

  /* Particles advected by a field: a live picture of the flow. */
  function particles(n) {
    const P = [];
    const spawn = (v, p) => { p.x = v.x0 + Math.random() * (v.x1 - v.x0); p.y = v.y0 + Math.random() * (v.y1 - v.y0); p.age = 0; p.max = 60 + Math.random() * 120; p.tr = []; };
    return {
      step(v, f, speed = 1) {
        while (P.length < n) { const p = {}; spawn(v, p); p.age = Math.random() * p.max; P.push(p); }
        const lim = (v.x1 - v.x0) * 0.008;
        for (const p of P) {
          const d = f(0, [p.x, p.y]); let dx = d[0] * 0.016 * speed, dy = d[1] * 0.016 * speed; const m = Math.hypot(dx, dy);
          if (!isFinite(m)) { spawn(v, p); continue; }
          if (m > lim) { dx *= lim / m; dy *= lim / m; }
          p.tr.push([p.x, p.y]); if (p.tr.length > 7) p.tr.shift();
          p.x += dx; p.y += dy; p.age++;
          if (p.age > p.max || p.x < v.x0 || p.x > v.x1 || p.y < v.y0 || p.y > v.y1) spawn(v, p);
        }
      },
      draw(st, v, color) {
        const c = st.ctx; c.strokeStyle = rgba(color, 0.4); c.lineWidth = 1.4; c.lineCap = "round"; c.beginPath();
        for (const p of P) { if (p.tr.length < 2) continue; c.moveTo(X(st, v, p.tr[0][0]), Y(st, v, p.tr[0][1])); c.lineTo(X(st, v, p.x), Y(st, v, p.y)); }
        c.stroke();
      },
      reset() { P.length = 0; },
    };
  }

  /* ---------- range / select binding ---------- */
  function bind(id, show, cb, ev = "input") {
    const el = $(id), out = $(id + "O");
    const upd = () => { if (out) out.textContent = show ? show(+el.value) : el.value; };
    el.addEventListener(ev, () => { upd(); cb && cb(); }); upd();
    return () => +el.value;
  }
  const on = (id, cb, ev) => $(id).addEventListener(ev || ($(id).type === "checkbox" || $(id).tagName === "SELECT" ? "change" : "input"), cb);
  const val = (id) => $(id).value, chk = (id) => $(id).checked;

  /* ---------- SVG line chart with crosshair tooltip and end labels ---------- */
  function lineChart(el, o) {
    el.innerHTML = '<div class="lg"></div><svg role="img"></svg><div class="tip"></div>';
    const svg = el.querySelector("svg"), tip = el.querySelector(".tip"), lg = el.querySelector(".lg");
    svg.setAttribute("aria-label", tr(o.title || "chart"));
    let S = [];
    const tx = o.logx ? Math.log10 : (x) => x, ty = o.logy ? Math.log10 : (y) => y;
    const nice = (a, b, n = 5) => {
      const span = b - a || 1, s0 = span / n, mag = 10 ** Math.floor(Math.log10(s0)), e = s0 / mag, st = (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1) * mag, out = [];
      for (let v = Math.ceil(a / st) * st; v <= b + st * 1e-9; v += st) out.push(+v.toPrecision(12)); return out;
    };
    function draw() {
      const W = svg.clientWidth, H = svg.clientHeight; if (!W) return;
      lg.innerHTML = S.length > 1 ? S.map((s) => `<span><i style="background:var(--${s.c})"></i>${esc(tr(s.name))}</span>`).join("") : "";
      const m = { l: 56, r: 92, t: 10, b: 38 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
      const pts = S.flatMap((s) => s.pts.filter((p) => isFinite(tx(p[0])) && isFinite(ty(p[1]))));
      if (!pts.length) { svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" style="fill:var(--ink2);font-size:14px">${esc(tr(o.empty || "Press Train to start"))}</text>`; return; }
      let x0 = Math.min(...pts.map((p) => tx(p[0]))), x1 = Math.max(...pts.map((p) => tx(p[0]))), y0 = Math.min(...pts.map((p) => ty(p[1]))), y1 = Math.max(...pts.map((p) => ty(p[1])));
      if (o.y0 != null) y0 = Math.min(y0, o.y0); if (o.y1 != null) y1 = Math.max(y1, o.y1);
      if (x1 === x0) x1 = x0 + 1; if (y1 === y0) { y1 += 0.5; y0 -= 0.5; }
      const py = (y1 - y0) * 0.05; y0 -= py; y1 += py;
      const sx = (x) => m.l + ((tx(x) - x0) / (x1 - x0)) * pw, sy = (y) => m.t + (1 - (ty(y) - y0) / (y1 - y0)) * ph;
      const xt = o.logx ? nice(Math.floor(x0), Math.ceil(x1), 6).filter((v) => Number.isInteger(v) && v >= x0 - 1e-9 && v <= x1 + 1e-9).map((v) => 10 ** v) : nice(x0, x1, 6);
      const yt = o.logy ? nice(Math.floor(y0), Math.ceil(y1), 5).filter((v) => Number.isInteger(v) && v >= y0 && v <= y1).map((v) => 10 ** v) : nice(y0, y1, 5);
      const tl = (v, log) => (log ? (Math.abs(Math.log10(v)) >= 3 ? `1e${Math.round(Math.log10(v))}` : String(v)) : fmt(v, 2));
      let h = "";
      for (const v of yt) h += `<line x1="${m.l}" x2="${m.l + pw}" y1="${sy(v)}" y2="${sy(v)}" style="stroke:var(--rule)"/><text x="${m.l - 8}" y="${sy(v) + 4}" text-anchor="end" style="fill:var(--ink2);font-size:12px">${tl(v, o.logy)}</text>`;
      for (const v of xt) h += `<text x="${sx(v)}" y="${m.t + ph + 18}" text-anchor="middle" style="fill:var(--ink2);font-size:12px">${tl(v, o.logx)}</text>`;
      h += `<line x1="${m.l}" x2="${m.l + pw}" y1="${m.t + ph}" y2="${m.t + ph}" style="stroke:var(--ink2)"/>`;
      h += `<text x="${m.l + pw / 2}" y="${H - 4}" text-anchor="middle" style="fill:var(--ink2);font-size:12px">${esc(tr(o.xlabel))}</text>`;
      h += `<text transform="translate(12 ${m.t + ph / 2}) rotate(-90)" text-anchor="middle" style="fill:var(--ink2);font-size:12px">${esc(tr(o.ylabel))}</text>`;
      const ends = [];
      for (const s of S) {
        const q = s.pts.filter((p) => isFinite(tx(p[0])) && isFinite(ty(p[1]))); if (!q.length) continue;
        h += `<polyline fill="none" style="stroke:var(--${s.c});stroke-width:2;stroke-linejoin:round${s.dash ? ";stroke-dasharray:5 4" : ""}" points="${q.map((p) => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ")}"/>`;
        if (s.markers) for (const p of q) h += `<circle cx="${sx(p[0])}" cy="${sy(p[1])}" r="4" style="fill:var(--${s.c});stroke:var(--panel);stroke-width:2"/>`;
        const e = q[q.length - 1]; ends.push({ y: sy(e[1]), x: sx(e[0]), s });
      }
      ends.sort((a, b) => a.y - b.y); for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;
      for (const e of ends) h += `<text x="${e.x + 8}" y="${e.y + 4}" style="fill:var(--ink);font-size:12px;font-weight:600">${esc(tr(e.s.short || e.s.name))}</text>`;
      h += `<line class="xh" y1="${m.t}" y2="${m.t + ph}" style="stroke:var(--ink2);display:none"/><rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="transparent"/>`;
      svg.innerHTML = h;
      const xh = svg.querySelector(".xh"), rect = svg.querySelector("rect");
      rect.onpointermove = (ev) => {
        const r = svg.getBoundingClientRect(), mx = ev.clientX - r.left; let rows = [], best = null;
        for (const s of S) {
          let bi = -1, bd = 1e9; s.pts.forEach((p, i) => { const d = Math.abs(sx(p[0]) - mx); if (d < bd && isFinite(ty(p[1]))) { bd = d; bi = i; } });
          if (bi >= 0) { rows.push([s, s.pts[bi]]); if (!best) best = s.pts[bi]; }
        }
        if (!best) return;
        xh.setAttribute("x1", sx(best[0])); xh.setAttribute("x2", sx(best[0])); xh.style.display = "";
        tip.innerHTML = `<b>${esc(tr(o.xlabel))}: ${esc(fmt(best[0], 3))}</b><br>` + rows.map(([s, p]) => `<span style="color:var(--${s.c})">■</span> ${esc(tr(s.name))}: ${esc(fmt(p[1], 4))}`).join("<br>");
        tip.style.display = "block"; const tw = tip.offsetWidth; tip.style.left = Math.min(W - tw, Math.max(0, mx + 14)) + "px"; tip.style.top = "30px";
      };
      rect.onpointerleave = () => { xh.style.display = "none"; tip.style.display = "none"; };
    }
    new ResizeObserver(draw).observe(svg); redraws.add(draw);
    return {
      set(series) {
        S = series;
        draw();
      },
    };
  }

  /* ---------- analytic fields shared by several sections ---------- */
  const FIELDS = {
    spiral: { a: ["Rotation speed ω", 0, 3, 1.2], b: ["Damping γ", -0.3, 1, 0.25], make: (a, b) => (t, z) => [-b * z[0] - a * z[1], a * z[0] - b * z[1]], z0: [-2.2, 1.2] },
    saddle: { a: ["Stretch rate λ₁", 0, 2, 0.5], b: ["Squeeze rate λ₂", 0, 2, 1], make: (a, b) => (t, z) => [a * z[0], -b * z[1]], z0: [0.15, 2.6] },
    vdp: { a: ["Nonlinearity μ", 0, 3, 1], b: ["Speed", 0.3, 2, 1], make: (a, b) => (t, z) => [b * z[1], b * (a * (1 - z[0] * z[0]) * z[1] - z[0])], z0: [0.3, 0.2] },
    pend: { a: ["Gravity g", 0.2, 3, 1.5], b: ["Friction", 0, 1, 0.15], make: (a, b) => (t, z) => [z[1], -a * Math.sin(z[0]) - b * z[1]], z0: [-2.6, 1.8] },
    net: {
      a: ["Weight scale", 0.3, 3, 1.4], b: ["Random seed", 1, 40, 3, 1], z0: [2.4, 2.4],
      make: (a, b) => { const n = new NE.Net([2, 16, 2], { seed: Math.round(b), scale: a, biasScale: 0.4 }); return (t, z) => { const o = n.out(z); return [1.6 * o[0] - 0.3 * z[0], 1.6 * o[1] - 0.3 * z[1]]; }; },
    },
  };
  const field = (name, a, b) => { const F = FIELDS[name]; return F.make(a == null ? F.a[3] : a, b == null ? F.b[3] : b); };
  const refPath = (f, z0, T) => NE.solve(f, z0, T, Math.min(0.005, Math.abs(T) / 400), "rk4");

  /* =================== HERO =================== */
  {
    const cv = $("hero"); let v, stream = null;
    const net = new NE.Net([2, 24, 2], { seed: 23, scale: 1.7, biasScale: 0.6 });
    const f = (t, z) => { const o = net.out([z[0] / 2.2, z[1] / 2.2]); return [1.3 * o[0] - 0.05 * z[0] - 0.35 * z[1], 1.3 * o[1] - 0.05 * z[1] + 0.35 * z[0]]; };
    const P = particles(reduce ? 0 : 420);
    let routes = [];
    const st = canvas(cv, paint);
    function build() {
      const s = Math.min(st.w, st.h) / 7.5; v = view(-st.w / s / 2 - (st.w > 900 ? -1.5 : 0), st.w / s / 2 + (st.w > 900 ? 1.5 : 0), -st.h / s / 2, st.h / s / 2);
      const off = document.createElement("canvas"), d = devicePixelRatio || 1; off.width = st.w * d; off.height = st.h * d;
      const o = { cv: off, ctx: off.getContext("2d"), w: st.w, h: st.h }; o.ctx.setTransform(d, 0, 0, d, 0, 0);
      bg(o);
      const r = NE.rng(5);
      for (let k = 0; k < 140; k++) {
        const z0 = [v.x0 + r() * (v.x1 - v.x0), v.y0 + r() * (v.y1 - v.y0)];
        const fw = NE.solve(f, z0, 3.2, 0.04, "rk4").pts.map((p) => [p[1], p[2]]), bw = NE.solve(f, z0, -3.2, 0.04, "rk4").pts.map((p) => [p[1], p[2]]);
        path(o, v, bw.reverse().concat(fw), COL.brown, 1, null, 0.38);
      }
      routes = [[-3.2, -1.2], [2.6, 2.4], [0.6, -2.6], [-1.2, 2.6]].map((z0) => NE.solve(f, z0, 4.5, 0.3, "rk4").pts.map((p) => [p[1], p[2]]));
      for (const R of routes) { path(o, v, R, COL.route, 3); R.forEach((p, i) => dot(o, v, p, COL.route, i ? 3.2 : 5.5)); }
      stream = off;
    }
    function paint() {
      if (!st.w) return; build(); frame();
    }
    function frame() {
      if (!stream) return; const c = st.ctx; c.setTransform(1, 0, 0, 1, 0, 0); c.drawImage(stream, 0, 0); const d = devicePixelRatio || 1; c.setTransform(d, 0, 0, d, 0, 0);
      P.draw(st, v, COL.ink);
    }
    onFrame(cv, () => { if (reduce || !v) return; P.step(v, f, 1.4); frame(); });
  }

  /* =================== WHAT IS A NEURAL ODE: six points carried by a learned field =================== */
  {
    const cv = $("wC"), NP = 6;
    const X0 = [...Array(NP)].map((_, k) => { const a = ((15 + 60 * k) * Math.PI) / 180; return [1.6 * Math.cos(a), 1.6 * Math.sin(a)]; });
    const rot = (p, deg, s = 1) => { const a = (deg * Math.PI) / 180; return [s * (Math.cos(a) * p[0] - Math.sin(a) * p[1]), s * (Math.sin(a) * p[0] + Math.cos(a) * p[1])]; };
    const TASKS = { rotate: (p) => rot(p, 90), spiral: (p) => rot(p, 120, 0.5), stretch: (p) => [1.6 * p[0], 0.6 * p[1]], gather: (p) => [0.4 * p[0], 0.4 * p[1] + 1] };
    let net, Yt, it = 0, running = false, loss = NaN, playing = false, playT = 0;
    const N = bind("wN", (v) => v, () => { syncK(); draw(); }), T = bind("wT", (v) => v.toFixed(1), () => draw());
    const K = bind("wK", (v) => v, () => { $("wK2").value = $("wK").value; $("wK2O").textContent = $("wK").value; draw(); });
    bind("wK2", (v) => v, () => { setK(+$("wK2").value); draw(); });
    const pIdx = () => +val("wP");
    function setK(k) { for (const id of ["wK", "wK2"]) { $(id).value = k; $(id + "O").textContent = k; } }
    const method = () => val("wSolver"), dts = () => Array(N()).fill(T() / N());
    function syncK() { for (const id of ["wK", "wK2"]) $(id).max = N(); setK(Math.min(+$("wK").value, N())); }
    function trainStep() {
      const d = dts(), m = method(), n = d.length; let L = 0;
      for (let i = 0; i < NP; i++) {
        const fw = NE.odeForward(net, X0[i], d, m), z = fw.states[n], e0 = z[0] - Yt[i][0], e1 = z[1] - Yt[i][1];
        L += (e0 * e0 + e1 * e1) / NP; NE.odeBackward(net, fw, d, m, { [n]: [(2 * e0) / NP, (2 * e1) / NP] });
      }
      net.adam(0.03 / (1 + it / 300)); it++; return L;
    }
    function evalLoss() { const d = dts(); let L = 0; for (let i = 0; i < NP; i++) { const z = NE.odeForward(net, X0[i], d, method()).states[d.length]; L += ((z[0] - Yt[i][0]) ** 2 + (z[1] - Yt[i][1]) ** 2) / NP; } return L; }
    function reset(pre) { net = new NE.Net([2, 16, 2], { seed: 7, zeroLast: 0.3 }); it = 0; Yt = X0.map(TASKS[val("wTask")]); if (pre) for (let i = 0; i < 300; i++) trainStep(); draw(); }
    const vec = (v) => `(${fmt(v[0], 2)}, ${fmt(v[1], 2)})`;

    let v = null;
    const st = canvas(cv, draw);
    function draw() {
      if (!net) return;
      st.fit(); v = fitSquare(st, 2.5); bg(st); axesCross(st, v);
      const f = (t, z) => net.out(z), d = dts(), m = method(), k = Math.min(K(), d.length), h = T() / N();
      if (chk("wField")) arrows(st, v, f, 19, COL.brown, 0.45);
      const runs = X0.map((x) => NE.odeForward(net, x, d, m).states), show = chk("wAll") ? [...Array(NP).keys()] : [pIdx()], pi = pIdx();
      const c = st.ctx;
      for (const i of show) {
        const S = runs[i];
        path(st, v, [S[k], ...S.slice(k + 1)], COL.route, 2, [4, 5], 0.45); // still to come
        path(st, v, S.slice(0, k + 1), COL.route, 2.5);                       // already travelled
        for (let s = 1; s < S.length; s++) dot(st, v, S[s], COL.route, s === k ? 0 : 2.5, false);
        if (chk("wVel") && k < d.length) { // the step the solver is about to take
          const z = S[k], z1 = S[k + 1], fz = f(0, z), a = [z[0] + h * fz[0], z[1] + h * fz[1]];
          c.save(); c.strokeStyle = COL.ink; c.fillStyle = COL.ink; c.lineWidth = 2; c.lineCap = "round";
          const x0 = X(st, v, z[0]), y0 = Y(st, v, z[1]), x1 = X(st, v, a[0]), y1 = Y(st, v, a[1]), L = Math.hypot(x1 - x0, y1 - y0);
          c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke();
          if (L > 4) { const ux = (x1 - x0) / L, uy = (y1 - y0) / L, hx = Math.min(8, L * 0.4); c.beginPath(); c.moveTo(x1, y1); c.lineTo(x1 - ux * hx - uy * hx * 0.5, y1 - uy * hx + ux * hx * 0.5); c.lineTo(x1 - ux * hx + uy * hx * 0.5, y1 - uy * hx - ux * hx * 0.5); c.closePath(); c.fill(); }
          c.restore();
          if (m !== "euler") dot(st, v, z1, COL.route, 3, false);
        }
      }
      for (let i = 0; i < NP; i++) { // inputs, targets, numbers
        cross(st, v, Yt[i], COL.c1, 6);
        const p = X0[i]; dot(st, v, p, COL.c0, 5);
        const o = 1.13; label(st, String(i + 1), X(st, v, p[0] * o), Y(st, v, p[1] * o) , COL.ink, "center");
        label(st, String(i + 1), X(st, v, Yt[i][0]) + 12, Y(st, v, Yt[i][1]) - 11, COL.ink2, "center");
      }
      for (const i of show) { const z = runs[i][k]; const x = X(st, v, z[0]), y = Y(st, v, z[1]); c.strokeStyle = COL.route; c.lineWidth = 2.5; c.fillStyle = COL.bg; c.beginPath(); c.arc(x, y, 7, 0, 7); c.fill(); c.stroke(); if (i === pi) { c.strokeStyle = COL.ink; c.lineWidth = 1.5; c.beginPath(); c.arc(x, y, 12, 0, 7); c.stroke(); } }
      loss = evalLoss();
      $("wLoss").textContent = fmt(loss, 4); $("wNfe").textContent = `${N() * NE.EVALS[m]}`; $("wIt").textContent = it;
      $("wTag").textContent = `${tr("inputs 1–6 · × targets · magenta: solver paths")} · k = ${k} / ${d.length}, t = ${(k * h).toFixed(2)}`;
      inspect(runs[pi], k, h, m, pi); netSvg(runs[pi][k]); contrib(runs[pi][k]);
      $("wNetTitle").textContent = L2(`point ${pi + 1}, step k = ${k}, t = ${(k * h).toFixed(2)}`, `точка ${pi + 1}, шаг k = ${k}, t = ${(k * h).toFixed(2)}`);
    }
    function inspect(S, k, h, m, pi) {
      const n = S.length - 1, z = S[k], fz = net.out(z), rows = [];
      rows.push(`<b>z<sub>${k}</sub></b> = ${vec(z)} <span class="cap">${L2(`point ${pi + 1}, state at`, `точка ${pi + 1}, состояние в`)} t = ${(k * h).toFixed(2)}</span>`);
      if (k < n) {
        const z1 = S[k + 1], slope = [(z1[0] - z[0]) / h, (z1[1] - z[1]) / h];
        rows.push(`<b>f<sub>θ</sub>(z<sub>${k}</sub>)</b> = ${vec(fz)} <span class="cap">${L2("the network’s answer: velocity here", "ответ сети: скорость здесь")}</span>`);
        if (m === "rk4") rows.push(`<b>${L2("RK4 slope", "наклон RK4")}</b> = ${vec(slope)} <span class="cap">${L2("weighted mean of 4 network calls inside the step", "взвешенное среднее 4 вызовов сети внутри шага")}</span>`);
        rows.push(`<b>z<sub>${k + 1}</sub></b> = z<sub>${k}</sub> + ${fmt(h, 3)} · ${m === "rk4" ? L2("slope", "наклон") : `f<sub>θ</sub>(z<sub>${k}</sub>)`} = <span class="m">${vec(z1)}</span>`);
      } else {
        const y = Yt[pi], e = Math.hypot(z[0] - y[0], z[1] - y[1]);
        rows.push(`<b>${L2("output", "выход")} ŷ = z(T)</b> = <span class="m">${vec(z)}</span>`);
        rows.push(`<b>${L2("target", "цель")} y</b> = ${vec(y)} <span class="cap">${L2("distance", "расстояние")} ${fmt(e, 3)}</span>`);
      }
      $("wInspect").innerHTML = rows.map((r) => `<div>${r}</div>`).join("");
    }
    function netSvg(z) {
      const hs = net.forward(z), P = net.p, W = 520, H = 330, xs = [70, 260, 450], ny = (n, j) => 10 + ((H - 70) * (j + 0.5)) / n;
      let mx = 1e-9; for (let k = 0; k < 2 * 16 + 16 * 2; k++) mx = Math.max(mx, Math.abs(P[k < 32 ? k : 48 + (k - 32)]));
      const e = [];
      const edge = (x0, y0, x1, y1, w) => e.push(`<line x1="${x0}" y1="${y0}" x2="${x1}" y2="${y1}" stroke="${w > 0 ? COL.c0 : COL.c1}" stroke-opacity="${(0.12 + 0.75 * Math.abs(w) / mx).toFixed(2)}" stroke-width="${(0.6 + 1.6 * Math.abs(w) / mx).toFixed(2)}"/>`);
      for (let j = 0; j < 16; j++) for (let i = 0; i < 2; i++) edge(xs[0], ny(2, i), xs[1], ny(16, j), P[j * 2 + i]);
      for (let j = 0; j < 2; j++) for (let i = 0; i < 16; i++) edge(xs[1], ny(16, i), xs[2], ny(2, j), P[48 + j * 16 + i]);
      const nodes = [];
      for (let j = 0; j < 16; j++) { const a = hs[1][j]; nodes.push(`<text x="${xs[1] + 12}" y="${(ny(16, j) + 4).toFixed(1)}" class="u">${j + 1}</text>`); nodes.push(`<circle cx="${xs[1]}" cy="${ny(16, j).toFixed(1)}" r="6.5" fill="${mix(COL.bg, a > 0 ? COL.c0 : COL.c1, Math.min(1, Math.abs(a)))}" stroke="${COL.ink2}" stroke-width="0.8"><title>tanh = ${fmt(a, 2)}</title></circle>`); }
      const io = (x, j, name, val, anchor) => `<circle cx="${x}" cy="${ny(2, j)}" r="9" fill="${COL.bg}" stroke="${COL.ink}" stroke-width="1.5"/><text x="${anchor === "end" ? x - 14 : x + 14}" y="${ny(2, j) - 8}" text-anchor="${anchor}" class="t">${name}</text><text x="${anchor === "end" ? x - 14 : x + 14}" y="${ny(2, j) + 12}" text-anchor="${anchor}" class="v">${fmt(val, 2)}</text>`;
      const out = hs[2];
      const s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(L2("Network diagram of f_theta", "Схема сети f_θ"))}"><style>.t{font:700 15px Overpass,system-ui,sans-serif;fill:${COL.ink}}.v{font:14px Overpass,system-ui,sans-serif;fill:${COL.ink2}}.u{font:11px Overpass,system-ui,sans-serif;fill:${COL.ink2};paint-order:stroke;stroke:${COL.panel};stroke-width:3px}</style>${e.join("")}${nodes.join("")}
        ${io(xs[0], 0, "z₁", z[0], "end")}${io(xs[0], 1, "z₂", z[1], "end")}${io(xs[2], 0, "dz₁/dt", out[0], "start")}${io(xs[2], 1, "dz₂/dt", out[1], "start")}
        <text x="${xs[1]}" y="${H - 30}" text-anchor="middle" class="t">${esc(L2("16 tanh units, called at every step", "16 нейронов tanh, вызов на каждом шаге"))}</text>
        <text x="${xs[1]}" y="${H - 10}" text-anchor="middle" class="v">${esc(L2("blue: weight > 0 · brown: weight < 0", "синее: вес > 0 · коричневое: вес < 0"))}</text></svg>`;
      $("wNet").innerHTML = s;
    }

    function contrib(z) {
      const hs = net.forward(z), P = net.p, hid = hs[1], out = hs[2];
      for (const o of [0, 1]) {
        const terms = [...Array(16).keys()].map((j) => [j, P[48 + o * 16 + j] * hid[j]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
        const top = terms.slice(0, 5), rest = terms.slice(5).reduce((s, t) => s + t[1], 0), bias = P[80 + o];
        const rows = [...top.map(([j, val]) => [L2(`unit ${j + 1}`, `нейрон ${j + 1}`), val]), [L2("other 11", "ост. 11"), rest], [L2("bias b₂", "смещ. b₂"), bias]];
        const mx = Math.max(1e-9, ...rows.map((r) => Math.abs(r[1])));
        const sg = (x) => (x >= 0 ? "+" : "−") + fmt(Math.abs(x), 2);
        $(o ? "wC2" : "wC1").innerHTML = rows.map(([n, x]) => `<div class="crow"><span>${esc(n)}</span><div><i style="width:${((100 * Math.abs(x)) / mx).toFixed(1)}%;background:${x >= 0 ? COL.c0 : COL.c1}"></i></div><span>${sg(x)}</span></div>`).join("")
          + `<div class="crow tot"><span>= dz${o ? "₂" : "₁"}/dt</span><div></div><span>${sg(out[o])}</span></div>`;
      }
    }
    const trainBtn = () => { $("wTrain").textContent = tr(running ? "Pause" : "Train"); };
    on("wTrain", () => { running = !running; trainBtn(); }, "click");
    on("wReset", () => { running = false; trainBtn(); reset(false); }, "click");
    on("wPlay", () => { playing = true; playT = 0; setK(0); draw(); }, "click");
    on("wP", () => draw());
    on("wTask", () => reset(true)); on("wSolver", () => draw());
    for (const id of ["wField", "wVel", "wAll"]) on(id, () => draw());
    on("wCopy", () => {
      const b = $("wCopy");
      navigator.clipboard.writeText($("wCode").textContent).then(() => { b.textContent = tr("Copied"); setTimeout(() => { b.textContent = tr("Copy"); }, 1500); }).catch(() => { const r = document.createRange(); r.selectNodeContents($("wCode")); const s = getSelection(); s.removeAllRanges(); s.addRange(r); });
    }, "click");
    onFrame(cv, (dt) => {
      let dirty = false;
      if (running) { for (let i = 0; i < 3; i++) trainStep(); dirty = true; }
      if (playing) { playT += dt; if (playT > (reduce ? 0 : 0.55)) { playT = 0; const k = $("wK"); if (+k.value < N()) setK(+k.value + 1); else playing = false; dirty = true; } }
      if (dirty) draw();
    });
    window.addEventListener("langchange", () => { trainBtn(); $("wCopy").textContent = tr("Copy"); });
    trainBtn(); syncK(); reset(true);
  }

  /* =================== CLASSIC ODE vs NEURAL ODE: same solver, different right-hand side =================== */
  {
    const TT = 4, NTR = 20, dTr = Array(NTR).fill(TT / NTR);
    const EQ = {
      decay: { f: (z, a) => -a * z, ex: (t, z0, a) => z0 * Math.exp(-a * t), z: [-2, 2], z0: 1.8, a: 0.8, y: [-2.2, 2.2], txt: (a) => `−${fmt(a, 2)}·z` },
      logistic: { f: (z, a) => a * z * (1 - z), ex: (t, z0, a) => 1 / (1 + (1 / z0 - 1) * Math.exp(-a * t)), z: [0.02, 1.6], z0: 0.1, a: 1.5, y: [-0.1, 1.7], txt: (a) => `${fmt(a, 2)}·z·(1 − z)` },
      sine: { f: (z, a) => a * Math.sin(z), ex: (t, z0, a) => 2 * Math.atan(Math.tan(z0 / 2) * Math.exp(a * t)), z: [0.1, 3], z0: 0.3, a: 1, y: [-0.1, 3.4], txt: (a) => `${fmt(a, 2)}·sin z` },
    };
    let net, it = 0, running = false, data = null;
    const tt = { net: null, it: 0, losses: [], ph: 2, u: 1, run: false, play: "", applied: false, c: null }; // the student of the teacher/student figure
    const eq = () => EQ[val("oEq")], A = bind("oA", (v) => v.toFixed(1), () => { collect(); draw(); }), Z0 = bind("oZ0", (v) => v.toFixed(2), () => draw());
    const N = bind("oN", (v) => v, () => { $("oK").max = N(); if (+$("oK").value > N()) $("oK").value = N(); $("oKO").textContent = $("oK").value; draw(); });
    const K = bind("oK", (v) => v, () => draw());
    const m = () => val("oSolver"), h = () => TT / N();
    function collect() { // observations of the true process from the current start
      const e = eq(), z0 = Z0(), a = A();
      data = { z0, obs: [...Array(NTR + 1).keys()].filter((i) => i % 2 === 0).map((i) => [i, e.ex((i * TT) / NTR, z0, a)]) };
      const zs = data.obs.map((o) => o[1]); data.lo = Math.min(...zs); data.hi = Math.max(...zs);
      net = new NE.Net([1, 16, 1], { seed: 5, zeroLast: 0.3 }); it = 0; for (let i = 0; i < 400; i++) trainStep();
      tReset();
    }
    function trainStep() {
      const fw = NE.odeForward(net, [data.z0], dTr, "rk4"), gs = {}, n = data.obs.length;
      for (const [i, y] of data.obs) gs[i] = [(2 * (fw.states[i][0] - y)) / n];
      NE.odeBackward(net, fw, dTr, "rk4", gs); net.adam(0.02 / (1 + it / 400)); it++;
    }
    const fC = (z) => eq().f(z, A()), fN = (z) => net.out([z])[0];
    function solveWith(f, z0) { // the one solver both panels share
      const n = N(), hh = h(), zs = [z0], first = [];
      for (let k = 0; k < n; k++) {
        const z = zs[k], k1 = f(z); first.push(k1);
        if (m() === "euler") zs.push(z + hh * k1);
        else { const k2 = f(z + (hh / 2) * k1), k3 = f(z + (hh / 2) * k2), k4 = f(z + hh * k3); zs.push(z + (hh / 6) * (k1 + 2 * k2 + 2 * k3 + k4)); }
      }
      return { zs, first };
    }
    const sC = canvas($("oC1"), draw), sN = canvas($("oC2"), draw), sF = canvas($("oF"), draw);
    function axes(st, v, xl, yl) {
      const c = st.ctx; c.strokeStyle = rgba(COL.ink, 0.25); c.lineWidth = 1; c.beginPath();
      c.moveTo(X(st, v, v.x0 + 0.0001), Y(st, v, 0)); c.lineTo(st.w, Y(st, v, 0)); c.stroke();
      c.font = "12px Overpass, system-ui, sans-serif"; c.fillStyle = COL.ink2; c.textBaseline = "top";
      for (const t of xl) { c.textAlign = "center"; c.fillText(String(t), X(st, v, t), st.h - 16); c.fillRect(X(st, v, t), st.h - 20, 1, 4); }
      c.textBaseline = "middle"; for (const y of yl) { c.textAlign = "left"; c.fillText(String(y), 4, Y(st, v, y)); }
    }
    function timePanel(st, f, col, isN) {
      st.fit(); const e = eq(), pad = (e.y[1] - e.y[0]) * 0.08, v = view(-0.45, TT + 0.15, e.y[0] - pad, e.y[1] + pad + (e.y[1] - e.y[0]) * 0.2), z0 = Z0();
      bg(st); const ticks = e.y[1] > 3 ? [0, 1, 2, 3] : e.y[0] < -1 ? [-2, -1, 0, 1, 2] : [0, 0.5, 1, 1.5];
      axes(st, v, [0, 1, 2, 3, 4], ticks);
      if (isN) { const c = st.ctx; c.fillStyle = rgba(COL.c1, 0.1); c.fillRect(0, Y(st, v, data.hi), st.w, Math.max(1, Y(st, v, data.lo) - Y(st, v, data.hi))); }
      if (chk("oExact")) path(st, v, [...Array(81).keys()].map((i) => [(i * TT) / 80, e.ex((i * TT) / 80, z0, A())]), COL.ink, 1.8, [5, 5], 0.8);
      if (isN) for (const [i, y] of data.obs) cross(st, v, [(i * TT) / NTR, y], COL.c1, 4);
      const { zs, first } = solveWith(f, z0), hh = h(), k = Math.min(K(), N()), pts = zs.map((z, i) => [i * hh, z]);
      if (chk("oSlope")) for (let i = 0; i < N(); i++) path(st, v, [[i * hh, zs[i]], [(i + 1) * hh, zs[i] + hh * first[i]]], COL.ink, i === k ? 2.5 : 1.3, null, i === k ? 0.95 : 0.35);
      path(st, v, pts, col, 2.5);
      pts.forEach((p, i) => dot(st, v, p, col, i === k ? 6 : 3.5, i === k));
      return { zs, first, err: Math.abs(zs[N()] - e.ex(TT, z0, A())) };
    }
    function draw() {
      if (!net) return;
      const e = eq(), C = timePanel(sC, fC, COL.s1, false), M = timePanel(sN, fN, COL.node, true), k = Math.min(K(), N());
      // right-hand side: the whole model is this one curve
      sF.fit(); const z0 = e.z[0] - 0.1, z1 = e.z[1] + 0.1, grid = [...Array(121).keys()].map((i) => z0 + ((z1 - z0) * i) / 120);
      const fv = grid.map((z) => fC(z)), gv = grid.map((z) => fN(z)), lo = Math.min(...fv, ...gv, -0.2), hi = Math.max(...fv, ...gv, 0.2), pd = (hi - lo) * 0.12;
      const v = view(z0 - (z1 - z0) * 0.08, z1, lo - pd, hi + pd + (hi - lo) * 0.25), c = sF.ctx; bg(sF);
      c.fillStyle = rgba(COL.c1, 0.12); c.fillRect(X(sF, v, data.lo), 0, Math.max(2, X(sF, v, data.hi) - X(sF, v, data.lo)), sF.h);
      c.strokeStyle = rgba(COL.ink, 0.25); c.lineWidth = 1; c.beginPath(); c.moveTo(0, Y(sF, v, 0)); c.lineTo(sF.w, Y(sF, v, 0)); c.stroke();
      path(sF, v, grid.map((z, i) => [z, fv[i]]), COL.s1, 2.5); path(sF, v, grid.map((z, i) => [z, gv[i]]), COL.node, 2.5);
      if (k < N()) { dot(sF, v, [C.zs[k], C.first[k]], COL.s1, 5); dot(sF, v, [M.zs[k], M.first[k]], COL.node, 5); }
      c.font = "12px Overpass, system-ui, sans-serif"; c.fillStyle = COL.ink2; c.textAlign = "center"; c.textBaseline = "top";
      for (let t = Math.ceil(z0 * 2) / 2; t <= z1; t += 0.5) c.fillText(String(t), X(sF, v, t), sF.h - 16);
      $("oTag1").textContent = L2(`Classic: dz/dt = ${e.txt(A())}`, `Классика: dz/dt = ${e.txt(A())}`);
      $("oTag2").textContent = L2("Neural ODE: dz/dt = f_θ(z), learned from ×", "Neural ODE: dz/dt = f_θ(z), выучена по ×");
      $("oTagF").textContent = L2("right-hand side vs z: blue written by hand, magenta learned; band = where data was", "правая часть от z: синяя — написана, пурпурная — выучена; полоса — где были данные");
      drawP();
      $("oErrC").textContent = fmt(C.err, 3); $("oErrN").textContent = fmt(M.err, 3); $("oIt").textContent = it;
      const hh = h(), pn = (x) => (x < 0 ? `(−${fmt(-x, 3)})` : fmt(x, 3)), row = (name, fx, Z, col) => k < N()
        ? `<div><b style="color:${col}">${name}</b>: ${fx} = ${fmt(Z.first[k], 3)}; &nbsp;z<sub>${k + 1}</sub> = ${fmt(Z.zs[k], 3)} + ${fmt(hh, 3)}·${m() === "rk4" ? L2("slope", "наклон") : pn(Z.first[k])} = <b>${fmt(Z.zs[k + 1], 3)}</b></div>`
        : `<div><b style="color:${col}">${name}</b>: z(4) = <b>${fmt(Z.zs[k], 3)}</b>, ${L2("exact", "точно")} ${fmt(e.ex(TT, Z0(), A()), 3)}</div>`;
      $("oRead").innerHTML = `<div class="cap">k = ${k}, t<sub>k</sub> = ${(k * hh).toFixed(2)}, z<sub>k</sub> ${L2("on the left", "слева")} = ${fmt(C.zs[k], 3)}, ${L2("on the right", "справа")} = ${fmt(M.zs[k], 3)}</div>`
        + row(L2("Classic", "Классика"), `f(z<sub>${k}</sub>) = ${e.txt(A()).replace(/z/g, `z<sub>${k}</sub>`)}`, C, COL.s1)
        + row("Neural ODE", `f<sub>θ</sub>(z<sub>${k}</sub>) = ${L2("network output", "выход сети")}`, M, COL.node)
        + (Math.abs(Z0() - data.z0) > 1e-9 ? `<div class="cap">${L2(`The network was trained on the path from z(0) = ${fmt(data.z0, 2)}; this start is new to it.`, `Сеть обучена на пути из z(0) = ${fmt(data.z0, 2)}; это начало для неё новое.`)}</div>` : "");
    }
    function setEq() {
      const e = eq(), z = $("oZ0"), a = $("oA"); z.min = e.z[0]; z.max = e.z[1]; z.value = e.z0; a.value = e.a;
      $("oZ0O").textContent = (+z.value).toFixed(2); $("oAO").textContent = (+a.value).toFixed(1); collect(); draw();
    }
    const trainBtn = () => { $("oTrain").textContent = tr(running ? "Pause" : "Train"); };
    on("oEq", setEq); on("oSolver", () => draw()); on("oSlope", () => draw()); on("oExact", () => draw());
    on("oTrain", () => { running = !running; trainBtn(); }, "click");
    on("oRetrain", () => { running = false; trainBtn(); collect(); draw(); }, "click");
    onFrame($("oC2"), () => { if (running) { for (let i = 0; i < 5; i++) trainStep(); draw(); } });
    const cells = () => { for (const td of document.querySelectorAll("table.par td[data-l]")) { const i = td.cellIndex; td.dataset.l = i === 1 ? tr("Classic ODE") : i === 2 ? "Neural ODE" : ""; } };
    window.addEventListener("langchange", () => { trainBtn(); cells(); });
    /* ---- the flight recorder: one solve, call by call ---- */
    const pStudent = () => val("pWho") === "student", pSrc = () => (pStudent() ? tt.net : net), pZ0 = () => (pStudent() ? tStart() : Z0());
    let pPlaying = false, pAcc = 0, pList = null;
    const pN = bind("pN", (v) => v, () => { pClamp(); drawP(); }), pSpeed = bind("pSpeed", (v) => v);
    bind("pCall", (v) => v, () => drawP());
    const pStages = () => (val("pSolver") === "rk4" ? 4 : 1);
    function pClamp() { const n = pN() * pStages(), c = $("pCall"); c.max = n; if (+c.value > n) c.value = n; $("pCallO").textContent = c.value; }
    function pSolve() { // record every network call of one solve
      const n = pN(), hh = TT / n, rk = pStages() === 4, list = [], path = [pZ0()];
      const rec = (k, s, t, z) => { const hs = pSrc().forward([z]); list.push({ k, s, t, z, hid: hs[1], o: hs[2][0] }); return hs[2][0]; };
      let z = pZ0();
      for (let k = 0; k < n; k++) {
        const t = k * hh;
        if (!rk) z += hh * rec(k, 0, t, z);
        else { const a = rec(k, 0, t, z), b = rec(k, 1, t + hh / 2, z + (hh / 2) * a), c = rec(k, 2, t + hh / 2, z + (hh / 2) * b), d = rec(k, 3, t + hh, z + hh * c); z += (hh / 6) * (a + 2 * b + 2 * c + d); }
        path.push(z);
      }
      return { list, path, hh, rk };
    }
    const sS = canvas($("pS"), drawP), sH = canvas($("pH"), drawP);
    function drawP() {
      if (!pSrc() || !data) return;
      pClamp(); const P = (pList = pSolve()), ci = +$("pCall").value, n = P.list.length, done = ci >= n, cur = P.list[Math.min(ci, n - 1)], st = pStages();
      const kDone = done ? pN() : Math.floor(ci / st), e = eq();
      // time series
      sS.fit(); const pad = (e.y[1] - e.y[0]) * 0.08, v = view(-0.3, TT + 0.15, e.y[0] - pad, e.y[1] + pad + (e.y[1] - e.y[0]) * 0.2);
      bg(sS); axes(sS, v, [0, 1, 2, 3, 4], e.y[1] > 3 ? [0, 1, 2, 3] : e.y[0] < -1 ? [-2, -1, 0, 1, 2] : [0, 0.5, 1, 1.5]);
      for (let k = 0; k <= pN(); k++) { const x = X(sS, v, k * P.hh); sS.ctx.fillStyle = rgba(COL.ink, 0.08); sS.ctx.fillRect(x - 0.5, 0, 1, sS.h); }
      if (chk("pExact")) path(sS, v, [...Array(81).keys()].map((i) => [(i * TT) / 80, e.ex((i * TT) / 80, pZ0(), A())]), COL.ink, 1.6, [5, 5], 0.7);
      const pts = P.path.slice(0, kDone + 1).map((z, i) => [i * P.hh, z]);
      path(sS, v, pts, COL.node, 2.5); pts.forEach((p) => dot(sS, v, p, COL.node, 3.5, false));
      if (!done) {
        const mine = P.list.filter((c) => c.k === cur.k && c.s <= cur.s);
        if (chk("pTrial") && P.rk) mine.forEach((c) => { dot(sS, v, [c.t, c.z], COL.ink2, 3.5); label(sS, `k${c.s + 1}`, X(sS, v, c.t) + [-14, -8, 10, 12][c.s], Y(sS, v, c.z) + [-14, -16, 16, -14][c.s], COL.ink2, "center"); });
        const w = P.hh * 0.45; path(sS, v, [[cur.t - w, cur.z - w * cur.o], [cur.t + w, cur.z + w * cur.o]], COL.ink, 2.5);
        dot(sS, v, [cur.t, cur.z], COL.bg, 6); const c = sS.ctx; c.strokeStyle = COL.node; c.lineWidth = 2.5; c.beginPath(); c.arc(X(sS, v, cur.t), Y(sS, v, cur.z), 7, 0, 7); c.stroke();
      }
      $("pTagS").textContent = L2(`z(t) built step by step · ${kDone} of ${pN()} steps done`, `z(t) строится шаг за шагом · сделано ${kDone} из ${pN()} шагов`);
      // diagram of the current call
      pNet(cur.z, cur.hid, cur.o, done);
      $("pNetT").textContent = done ? L2("solve finished; last call shown", "решение закончено; показан последний вызов") : L2(`call ${ci + 1}: input z = ${fmt(cur.z, 3)}`, `вызов ${ci + 1}: вход z = ${fmt(cur.z, 3)}`);
      // heat map: one column per call
      sH.fit(); const H = sH.ctx, left = 24, top = 4, rows = 17, cw = (sH.w - left - 4) / n, rh = (sH.h - top - 18) / rows;
      H.fillStyle = COL.panel; H.fillRect(0, 0, sH.w, sH.h);
      const om = Math.max(1e-9, ...P.list.map((c) => Math.abs(c.o)));
      for (let i = 0; i < Math.min(ci + 1, n); i++) {
        const c = P.list[i];
        for (let r = 0; r < rows; r++) {
          const a = r < 16 ? c.hid[r] : c.o / om, y = top + r * rh + (r === 16 ? 3 : 0);
          H.fillStyle = mix(COL.bg, a >= 0 ? COL.c0 : COL.c1, Math.min(1, Math.abs(a))); H.fillRect(left + i * cw + 0.5, y + 0.5, Math.max(1, cw - 1), rh - 1);
        }
      }
      H.strokeStyle = rgba(COL.ink, 0.35); H.lineWidth = 1;
      if (P.rk) for (let k = 1; k < pN(); k++) { const x = left + k * 4 * cw; H.beginPath(); H.moveTo(x, top); H.lineTo(x, top + rows * rh + 3); H.stroke(); }
      if (!done) { H.strokeStyle = COL.node; H.lineWidth = 2; H.strokeRect(left + ci * cw, top, cw, rows * rh + 3); }
      H.font = "10px Overpass, system-ui, sans-serif"; H.fillStyle = COL.ink2; H.textAlign = "right"; H.textBaseline = "middle";
      for (const r of [0, 3, 7, 11, 15]) H.fillText(String(r + 1), left - 4, top + (r + 0.5) * rh);
      H.fillText("f", left - 4, top + 16.5 * rh + 3);
      H.textAlign = "left"; H.textBaseline = "bottom"; H.fillText(L2(`calls → (${n} in total)`, `вызовы → (всего ${n})`), left, sH.h - 2);
      // numbers
      $("pCallS").textContent = `${Math.min(ci + 1, n)} / ${n}`; $("pStep").textContent = done ? "–" : `${cur.k} · ${cur.s + 1}/${st}`; $("pT").textContent = done ? TT.toFixed(2) : cur.t.toFixed(2);
      const what = !P.rk ? L2("Euler uses this answer directly", "Эйлер использует этот ответ напрямую")
        : [L2("stage 1: at the start of the step, on the path", "стадия 1: в начале шага, на пути"), L2("stage 2: at a trial point halfway, built from stage 1", "стадия 2: в пробной точке посередине, построенной по стадии 1"), L2("stage 3: halfway again, now built from stage 2", "стадия 3: снова посередине, теперь по стадии 2"), L2("stage 4: at the end of the step, built from stage 3", "стадия 4: в конце шага, по стадии 3")][cur.s];
      $("pRead").innerHTML = done
        ? `<div>${L2("Finished", "Готово")}: z(4) = <b>${fmt(P.path.at(-1), 3)}</b>, ${L2("exact", "точно")} ${fmt(e.ex(TT, pZ0(), A()), 3)}. ${L2(`The network was called ${n} times, with the same 49 weights every time.`, `Сеть вызвана ${n} раз, каждый раз с теми же 49 весами.`)}</div>`
        : `<div><b>${L2("input", "вход")}</b> z = ${fmt(cur.z, 3)} &nbsp;→&nbsp; <b>${L2("output", "выход")}</b> f<sub>θ</sub>(z) = <span class="m">${fmt(cur.o, 3)}</span></div><div class="cap">${what}</div>`
          + (P.rk && cur.s === 3 ? `<div>${L2("Step result", "Итог шага")}: z<sub>${cur.k + 1}</sub> = z<sub>${cur.k}</sub> + h·(k1 + 2k2 + 2k3 + k4)/6 = <b>${fmt(P.path[cur.k + 1], 3)}</b></div>` : "")
          + (!P.rk ? `<div>z<sub>${cur.k + 1}</sub> = ${fmt(cur.z, 3)} + ${fmt(P.hh, 2)}·${cur.o < 0 ? `(−${fmt(-cur.o, 3)})` : fmt(cur.o, 3)} = <b>${fmt(P.path[cur.k + 1], 3)}</b></div>` : "");
    }
    function pNet(z, hid, out, done) {
      const P = pSrc().p, W = 420, H = 300, xs = [70, 210, 350], ny = (j) => 12 + ((H - 60) * (j + 0.5)) / 16, yc = 12 + (H - 60) / 2;
      let mx = 1e-9; for (let j = 0; j < 16; j++) mx = Math.max(mx, Math.abs(P[j]), Math.abs(P[32 + j]));
      const e = [], ed = (x0, y0, x1, y1, w) => e.push(`<line x1="${x0}" y1="${y0}" x2="${x1}" y2="${y1}" stroke="${w > 0 ? COL.c0 : COL.c1}" stroke-opacity="${(0.15 + (0.75 * Math.abs(w)) / mx).toFixed(2)}" stroke-width="${(0.6 + (1.8 * Math.abs(w)) / mx).toFixed(2)}"/>`);
      for (let j = 0; j < 16; j++) { ed(xs[0], yc, xs[1], ny(j), P[j]); ed(xs[1], ny(j), xs[2], yc, P[32 + j]); }
      const nodes = hid ? [...Array(16).keys()].map((j) => `<circle cx="${xs[1]}" cy="${ny(j).toFixed(1)}" r="6.5" fill="${mix(COL.bg, hid[j] > 0 ? COL.c0 : COL.c1, Math.min(1, Math.abs(hid[j])))}" stroke="${COL.ink2}" stroke-width="0.8"><title>tanh = ${fmt(hid[j], 2)}</title></circle><text x="${xs[1] + 12}" y="${(ny(j) + 4).toFixed(1)}" class="u">${j + 1}</text>`).join("") : "";
      const io = (x, name, val, anch) => `<circle cx="${x}" cy="${yc}" r="10" fill="${COL.bg}" stroke="${COL.ink}" stroke-width="1.5"/><text x="${anch === "end" ? x - 15 : x + 15}" y="${yc - 6}" text-anchor="${anch}" class="t">${name}</text><text x="${anch === "end" ? x - 15 : x + 15}" y="${yc + 13}" text-anchor="${anch}" class="v">${fmt(val, 3)}</text>`;
      $("pNet").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(L2("Network diagram for the current call", "Схема сети для текущего вызова"))}" style="opacity:${done ? 0.55 : 1}"><style>.t{font:700 15px Overpass,system-ui,sans-serif;fill:${COL.ink}}.v{font:14px Overpass,system-ui,sans-serif;fill:${COL.ink2}}.u{font:11px Overpass,system-ui,sans-serif;fill:${COL.ink2};paint-order:stroke;stroke:${COL.panel};stroke-width:3px}</style>${e.join("")}${nodes}${io(xs[0], "z", z, "end")}${io(xs[2], "dz/dt", out, "start")}<text x="${xs[1]}" y="${H - 22}" text-anchor="middle" class="t">${esc(L2("16 tanh units, called at every step", "16 нейронов tanh, вызов на каждом шаге"))}</text><text x="${xs[1]}" y="${H - 4}" text-anchor="middle" class="v">${esc(L2("same weights at every call", "одни и те же веса при каждом вызове"))}</text></svg>`;
    }
    const pBtn = () => { $("pPlay").textContent = tr(pPlaying ? "Pause" : "Play"); };
    const pGo = (d) => { const c = $("pCall"); c.value = Math.max(0, Math.min(+c.max, +c.value + d)); $("pCallO").textContent = c.value; drawP(); };
    on("pPlay", () => { if (!pPlaying && +$("pCall").value >= +$("pCall").max) $("pCall").value = 0; pPlaying = !pPlaying; pAcc = 0; pBtn(); drawP(); }, "click");
    on("pPrev", () => { pPlaying = false; pBtn(); pGo(-1); }, "click"); on("pNext", () => { pPlaying = false; pBtn(); pGo(1); }, "click");
    on("pSolver", () => { pClamp(); drawP(); }); on("pTrial", () => drawP()); on("pExact", () => drawP());
    onFrame($("pS"), (dt) => { if (!pPlaying) return; pAcc += dt * pSpeed(); if (pAcc >= 1 || reduce) { pAcc = 0; pGo(1); if (+$("pCall").value >= +$("pCall").max) { pPlaying = false; pBtn(); } } });
    window.addEventListener("langchange", pBtn); pBtn();
    /* ---- teacher and student: one training step in slow motion (tt is declared above, next to net) ---- */
    const T_DUR = [1.6, 2.6, 1.5, 2.4, 1.8], T_MAX = 1000, tGrid = [...Array(81).keys()].map((i) => i / 80);
    const tSpeed = bind("tSpeed", (v) => v.toFixed(1) + "×"), tZ0 = bind("tZ0", (v) => v.toFixed(2), () => { tt.ph = 1; tt.u = 1; tt.play = ""; tSync(); });
    const tUse = () => val("tMode") === "use", tPath = () => val("tKind") === "path", lerp = (a, b, u) => a + (b - a) * u;
    const tStart = () => (tUse() ? tZ0() : data.z0);
    const tRule = () => { const e = eq(), a = e.z[0] - 0.1, b = e.z[1] + 0.1; return tGrid.map((g) => { const z = lerp(a, b, g); return [z, tt.net.out([z])[0]]; }); };
    const tSolve = (z0) => NE.odeForward(tt.net, [z0], dTr, "rk4");
    const tGap = (states, z0) => Math.max(...states.map((s, i) => Math.abs(s[0] - eq().ex((i * TT) / NTR, z0, A()))));
    const tSlopes = () => data.obs.map(([, y]) => tt.net.out([y])[0]);
    function tPrepare() { // forward and backward pass for the current weights; nothing is updated yet
      const n = data.obs.length, fw = tSolve(data.z0), c = { states: fw.states.map((s) => s[0]), slopes: tSlopes(), rule: tRule(), adj: null, loss: 0 };
      tt.net.zero();
      if (tPath()) {
        const g = Array(NTR + 1).fill(0), adj = Array(NTR + 1).fill(0);
        for (const [i, y] of data.obs) { const r = c.states[i] - y; c.loss += (r * r) / n; g[i] = (2 * r) / n; }
        // the same exact backward pass as NE.odeBackward, one solver step at a time, so that dL/dz(t) can be drawn
        let a = [0];
        for (let k = NTR; k >= 1; k--) { adj[k] = a[0] + g[k]; a = NE.odeBackward(tt.net, { states: [fw.states[k - 1], fw.states[k]], recs: [fw.recs[k - 1]] }, [dTr[0]], "rk4", { 1: [adj[k]] }); }
        adj[0] = a[0] + g[0]; c.adj = adj;
      } else for (const [, y] of data.obs) { const hs = tt.net.forward([y]), r = hs[2][0] - fC(y); c.loss += (r * r) / n; tt.net.backward(hs, [(2 * r) / n]); }
      c.gn = Math.hypot(...tt.net.g); tt.c = c; tt.applied = false;
    }
    function tApply() { // the optimiser step; keeps the old curves so the change can be animated
      const c = tt.c; tt.losses.push(c.loss); tt.net.adam(0.02 / (1 + tt.it / 400)); tt.it++;
      const s = tSolve(data.z0).states.map((x) => x[0]); c.next = { states: s, slopes: tSlopes(), rule: tRule() };
      c.next.loss = data.obs.reduce((q, [i, y], j) => q + (tPath() ? s[i] - y : c.next.slopes[j] - fC(y)) ** 2, 0) / data.obs.length; tt.applied = true;
    }
    function tReset() {
      tt.net = new NE.Net([1, 16, 1], { seed: 5, zeroLast: 0.3 }); tt.it = 0; tt.losses = []; tt.run = false; tt.play = ""; tt.ph = 2; tt.u = 1;
      const e = eq(), z = $("tZ0"); z.min = e.z[0]; z.max = e.z[1]; z.value = (data.lo + data.hi) / 2; $("tZ0O").textContent = tZ0().toFixed(2);
      tPrepare(); tSync();
    }
    function tPhase(p) { // enter phase p of the current training step
      if (tt.applied && p < 4) tPrepare();
      if (p === 4) { if (tt.applied) tPrepare(); tApply(); }
      tt.ph = p; tt.u = 0;
    }
    const sT = canvas($("tC"), tDraw), sR = canvas($("tR"), tDraw), sL = canvas($("tL"), tDraw);
    const ticksOf = (e) => (e.y[1] > 3 ? [0, 1, 2, 3] : e.y[0] < -1 ? [-2, -1, 0, 1, 2] : [0, 0.5, 1, 1.5]);
    function seg(st, v, p, slope, color, width, alpha = 1, w = 0.17) { path(st, v, [[p[0] - w, p[1] - w * slope], [p[0] + w, p[1] + w * slope]], color, width, null, alpha); }
    function arrowUp(st, x, y, len, color, alpha) {
      const c = st.ctx, s = Math.sign(len), y1 = y - len; if (Math.abs(len) < 2) return;
      c.save(); c.globalAlpha = alpha; c.strokeStyle = c.fillStyle = color; c.lineWidth = 2.5; c.lineCap = "butt"; c.beginPath(); c.moveTo(x, y); c.lineTo(x, y1 + s * 5); c.stroke();
      c.beginPath(); c.moveTo(x, y1); c.lineTo(x - 5, y1 + s * 8); c.lineTo(x + 5, y1 + s * 8); c.closePath(); c.fill(); c.restore();
    }
    function tDraw() {
      if (!tt.net || !data || !tt.c) return;
      const e = eq(), use = tUse(), byPath = tPath(), seen = chk("tTeach"), z0 = tStart(), c = tt.c, ph = use ? 1 : tt.ph, u = reduce ? 1 : tt.u, ob = data.obs.map(([i, y]) => [(i * TT) / NTR, y]);
      const upd = !use && tt.applied, q = upd ? (ph === 4 ? u * u * (3 - 2 * u) : 1) : 0, N2 = c.next;
      const states = use ? tSolve(z0).states.map((s) => s[0]) : c.states.map((s, i) => (upd ? lerp(s, N2.states[i], q) : s));
      const slopes = c.slopes.map((s, i) => (upd ? lerp(s, N2.slopes[i], q) : s)), rule = upd ? c.rule.map((r, i) => [r[0], lerp(r[1], N2.rule[i][1], q)]) : c.rule;
      const at = (t) => { const x = Math.min(NTR - 1e-9, Math.max(0, (t / TT) * NTR)), i = Math.floor(x); return lerp(states[i], states[i + 1], x - i); };
      const upto = (t) => [...states.map((z, i) => [(i * TT) / NTR, z]).filter((p) => p[0] < t - 1e-9), [t, at(t)]];
      // left: the plane (t, z)
      sT.fit(); const pad = (e.y[1] - e.y[0]) * 0.08, v = view(-0.45, TT + 0.15, e.y[0] - pad, e.y[1] + pad + (e.y[1] - e.y[0]) * 0.22), x2 = sT.ctx;
      bg(sT); axes(sT, v, [0, 1, 2, 3, 4], ticksOf(e));
      x2.fillStyle = rgba(COL.c1, 0.1); x2.fillRect(0, Y(sT, v, data.hi), sT.w, Math.max(1, Y(sT, v, data.lo) - Y(sT, v, data.hi)));
      const tNow = u * TT, tEnd = !use && ph === 0 ? tNow : TT;
      if (seen) path(sT, v, tGrid.map((g) => [g * tEnd, e.ex(g * tEnd, z0, A())]), COL.ink, 1.8, [5, 5], 0.75);
      if (!use) for (const [i, p] of ob.entries()) if (p[0] <= tEnd + 1e-9) { if (!byPath) seg(sT, v, p, fC(data.obs[i][1]), COL.c1, 3, 0.9); cross(sT, v, p, COL.c1, 4); }
      if (!use && ph === 0) { if (seen) dot(sT, v, [tEnd, e.ex(tEnd, z0, A())], COL.ink, 5); }
      else if (use || byPath) {
        if (upd) path(sT, v, c.states.map((z, i) => [(i * TT) / NTR, z]), COL.node, 2, null, 0.3);
        path(sT, v, upto(ph === 1 ? tNow : TT), COL.node, 2.8);
        if (ph === 1 && u < 1) { const z = at(tNow); seg(sT, v, [tNow, z], tt.net.out([z])[0], COL.ink, 2.5, 1, 0.28); dot(sT, v, [tNow, z], COL.node, 6); } else if (use) dot(sT, v, [TT, at(TT)], COL.node, 6);
        if (use) dot(sT, v, [0, z0], COL.node, 5);
        if (ph >= 2) for (const [j, p] of ob.entries()) { // the gaps that make up the loss
          const g = ph === 2 ? Math.max(0, Math.min(1, u * 2 - j / ob.length)) : 1, s = states[data.obs[j][0]];
          path(sT, v, [[p[0], s], [p[0], lerp(s, p[1], g)]], COL.s2, 3, null, ph === 2 ? 1 : 0.4);
        }
        if (ph === 3) { // dL/dz(t) swept from T back to 0
          const back = (1 - u) * TT, mx = Math.max(1e-9, ...c.adj.map(Math.abs));
          x2.fillStyle = rgba(COL.s3, 0.12); x2.fillRect(X(sT, v, back), 0, X(sT, v, TT) - X(sT, v, back), sT.h);
          x2.fillStyle = COL.s3; x2.fillRect(X(sT, v, back) - 1, 0, 2, sT.h);
          c.adj.forEach((a, i) => { const t = (i * TT) / NTR; if (t >= back - 1e-9) { arrowUp(sT, X(sT, v, t), Y(sT, v, c.states[i]), (-a / mx) * sT.h * 0.2, COL.s3, 1); } });
        }
      } else { // slope matching: compare dz/dt point by point, no solver
        const shown = ph === 1 ? u * ob.length : 99;
        for (const [j, p] of ob.entries()) if (j < shown) {
          if (upd) seg(sT, v, p, c.slopes[j], COL.node, 2, 0.3);
          if (ph >= 2) { const w = 0.17, g = ph === 2 ? Math.max(0, Math.min(1, u * 2 - j / ob.length)) : 1; path(sT, v, [[p[0] + w, p[1] + w * slopes[j]], [p[0] + w, p[1] + w * lerp(slopes[j], fC(p[1]), g)]], COL.s2, 3, null, ph === 2 ? 1 : 0.5); }
          seg(sT, v, p, slopes[j], COL.node, 3);
        }
      }
      $("tTagC").textContent = use ? L2("the student alone, from a start you choose", "ученик один, из выбранного вами начала") : byPath ? L2("path z(t): teacher × and student", "путь z(t): учитель × и ученик") : L2("slopes dz/dt at the points ×", "наклоны dz/dt в точках ×");
      // right: the plane (z, dz/dt), where each rule is one curve
      sR.fit(); const tr0 = rule.map((r) => [r[0], fC(r[0])]), vals = tr0.map((r) => r[1]), lo = Math.min(...vals, 0), hi = Math.max(...vals, 0), h2 = (hi - lo) * 0.35 + 0.1;
      const w = view(rule[0][0] - (rule[80][0] - rule[0][0]) * 0.06, rule[80][0], lo - h2, hi + h2 * 1.4), r2 = sR.ctx; bg(sR);
      r2.fillStyle = rgba(COL.c1, 0.12); r2.fillRect(X(sR, w, data.lo), 0, Math.max(2, X(sR, w, data.hi) - X(sR, w, data.lo)), sR.h);
      r2.strokeStyle = rgba(COL.ink, 0.25); r2.lineWidth = 1; r2.beginPath(); r2.moveTo(0, Y(sR, w, 0)); r2.lineTo(sR.w, Y(sR, w, 0)); r2.stroke();
      if (seen) path(sR, w, tr0, COL.ink, 1.8, [5, 5], 0.75);
      if (upd) path(sR, w, c.rule, COL.node, 2, null, 0.3);
      path(sR, w, rule, COL.node, 2.8);
      if (!use && !byPath) for (const [, y] of data.obs) cross(sR, w, [y, fC(y)], COL.c1, 3);
      if (ph === 1) { const z = use || byPath ? at(tNow) : data.obs[Math.min(ob.length - 1, Math.floor(u * ob.length))][1]; dot(sR, w, [z, tt.net.out([z])[0]], COL.node, 6); }
      r2.font = "12px Overpass, system-ui, sans-serif"; r2.fillStyle = COL.ink2; r2.textAlign = "center"; r2.textBaseline = "bottom";
      for (let t = Math.ceil(w.x0); t <= w.x1; t++) r2.fillText(String(t), X(sR, w, t), sR.h - 3);
      r2.textAlign = "right"; r2.fillText("z →", sR.w - 6, sR.h - 16);
      $("tTagR").textContent = L2("rule dz/dt for every z", "правило dz/dt для каждого z");
      // loss so far
      sL.fit(); const ls = [...tt.losses, upd ? N2.loss : c.loss].map((l) => Math.log10(Math.max(l, 1e-8))), l0 = Math.floor(Math.min(...ls, -2)), l1 = Math.ceil(Math.max(...ls) + 0.1), m1 = Math.max(20, ls.length - 1), lv = view((-m1 * 48) / Math.max(60, sL.w - 62), m1 * (1 + 14 / Math.max(60, sL.w - 62)), l0 - (l1 - l0) * 0.18, l1 + (l1 - l0) * 0.35), l2 = sL.ctx;
      bg(sL, COL.panel); l2.font = "12px Overpass, system-ui, sans-serif"; l2.textBaseline = "middle";
      const every = Math.ceil((l1 - l0) / 3);
      for (let p = l0; p <= l1; p += every) { l2.fillStyle = rgba(COL.ink, 0.12); l2.fillRect(X(sL, lv, 0), Y(sL, lv, p), sL.w, 1); l2.fillStyle = COL.ink2; l2.textAlign = "right"; l2.fillText(p < -2 ? (10 ** p).toExponential(0) : String(+(10 ** p).toPrecision(1)), X(sL, lv, 0) - 5, Y(sL, lv, p)); }
      path(sL, lv, ls.map((y, i) => [i, y]), COL.s2, 2.2); dot(sL, lv, [ls.length - 1, ls.at(-1)], COL.s2, 4);
      l2.fillStyle = COL.ink2; l2.textAlign = "right"; l2.textBaseline = "bottom"; l2.fillText(String(m1), X(sL, lv, m1), sL.h - 3); l2.textAlign = "left"; l2.fillText("0", X(sL, lv, 0), sL.h - 3);
      $("tTagL").textContent = L2("loss after each training step, log scale", "потери после каждого шага обучения, лог. шкала");
      // numbers and the sentence for the current phase
      const loss = upd ? N2.loss : c.loss, gap = tGap(states.map((s) => [s]), z0);
      $("tLoss").textContent = fmt(loss, 4); $("tIt").textContent = tt.it; $("tGap").textContent = use && !seen ? "?" : fmt(gap, 3);
      for (const b of document.querySelectorAll("#tPh button")) { const p = +b.dataset.p; b.setAttribute("aria-pressed", String(p === ph)); b.style.setProperty("--u", p === ph ? u : p < ph ? 1 : 0); }
      $("tRead").innerHTML = use
        ? L2(`Start z(0) = ${fmt(z0, 2)}. The student was trained only on the path from ${fmt(data.z0, 2)}. Its answer: z(4) = <b>${fmt(states[NTR], 3)}</b>.`, `Начало z(0) = ${fmt(z0, 2)}. Ученик обучался только на пути из ${fmt(data.z0, 2)}. Его ответ: z(4) = <b>${fmt(states[NTR], 3)}</b>.`)
          + " " + (seen ? L2(`The teacher says ${fmt(e.ex(TT, z0, A()), 3)}.`, `Учитель отвечает: ${fmt(e.ex(TT, z0, A()), 3)}.`) : L2("Tick “Show the teacher” to check it.", "Отметьте «Показать учителя», чтобы проверить."))
          + (z0 < data.lo - 1e-9 || z0 > data.hi + 1e-9 ? " " + L2("This start is outside the band seen in training, so the rule there is a guess.", "Это начало вне полосы, виденной при обучении: правило там — догадка.") : "")
        : [
          L2(`The teacher solves dz/dt = ${e.txt(A())} and writes down ${ob.length} points${byPath ? "" : " with their slopes"}. The student gets only these numbers, not the formula.`, `Учитель решает dz/dt = ${e.txt(A())} и записывает ${ob.length} точек${byPath ? "" : " с наклонами"}. Ученик получает только эти числа, а не формулу.`),
          byPath ? L2(`The student starts at the same z(0) = ${fmt(data.z0, 2)}. RK4 asks it for dz/dt ${NTR * 4} times and turns the answers into a path.`, `Ученик стартует из того же z(0) = ${fmt(data.z0, 2)}. RK4 спрашивает у него dz/dt ${NTR * 4} раз и превращает ответы в путь.`) : L2(`The student is asked for dz/dt at each of the ${ob.length} points. There is no path and no solver here.`, `У ученика спрашивают dz/dt в каждой из ${ob.length} точек. Здесь нет ни пути, ни решателя.`),
          L2(`Orange bars are the ${byPath ? "gaps in z" : "gaps in slope"}. The loss is the mean of their squares: <b>${fmt(c.loss, 4)}</b>.`, `Оранжевые отрезки — ${byPath ? "расхождения по z" : "расхождения наклонов"}. Потери — среднее их квадратов: <b>${fmt(c.loss, 4)}</b>.`),
          byPath ? L2(`The error travels back through the solver, from t = 4 to t = 0. Each green arrow says which way that point should move to lower the loss (−∂L/∂z). Combined, they give one correction per weight: 49 in all.`, `Ошибка идёт назад через решатель, от t = 4 к t = 0. Зелёная стрелка показывает, куда сдвинуть точку, чтобы потери упали (−∂L/∂z). Вместе они дают по одной поправке на каждый вес: всего 49.`) : L2("Each slope error goes straight into the network. Nothing is sent back through time, because no solver was used.", "Ошибка каждого наклона идёт прямо в сеть. Назад во времени ничего не передаётся: решателя не было."),
          L2(`All 49 weights move a little. Loss ${fmt(c.loss, 4)} → <b>${upd ? fmt(N2.loss, 4) : "…"}</b>. The pale curve is the student before this step.`, `Все 49 весов немного сдвигаются. Потери ${fmt(c.loss, 4)} → <b>${upd ? fmt(N2.loss, 4) : "…"}</b>. Бледная кривая — ученик до этого шага.`),
        ][ph];
      if (val("pWho") === "student") drawP();
    }
    function tSync() { // labels and controls that depend on the mode
      const use = tUse(), byPath = tPath();
      $("tPh").hidden = use; $("tZRow").hidden = !use; $("tKRow").hidden = use; $("tTrain").hidden = use; $("tReset").hidden = use;
      const names = [L2("Teacher shows", "Учитель показывает"), byPath ? L2("Student solves", "Ученик решает") : L2("Student answers", "Ученик отвечает"), L2("Compare", "Сравнение"), L2("Error goes back", "Ошибка идёт назад"), L2("Weights change", "Веса меняются")];
      for (const b of document.querySelectorAll("#tPh button")) b.textContent = `${+b.dataset.p + 1} · ${names[b.dataset.p]}`;
      $("tStep").textContent = tt.play ? tr("Pause") : use ? L2("Run the student", "Запустить ученика") : tt.u < 1 ? L2("Continue", "Продолжить") : L2("Play one training step", "Показать один шаг обучения");
      $("tTrain").textContent = tt.run ? tr("Pause") : tt.it >= T_MAX ? L2("Training finished", "Обучение закончено") : L2("Train fast", "Обучить быстро"); $("tTrain").disabled = tt.it >= T_MAX;
      tDraw();
    }
    on("tStep", () => {
      tt.run = false;
      if (tt.play) tt.play = ""; else { if (tt.u >= 1) { if (tUse()) { tt.ph = 1; tt.u = 0; } else tPhase(0); } tt.play = "all"; }
      tSync();
    }, "click");
    for (const b of document.querySelectorAll("#tPh button")) b.addEventListener("click", () => { if (+b.dataset.p === 4 && tt.it >= T_MAX) return; tt.run = false; tPhase(+b.dataset.p); tt.play = "one"; tSync(); });
    on("tTrain", () => { tt.run = !tt.run; tt.play = ""; if (tt.applied) tPrepare(); tt.ph = 2; tt.u = 1; tSync(); }, "click");
    on("tReset", tReset, "click"); on("tKind", tReset); on("tTeach", tDraw);
    on("tMode", () => { tt.run = false; tt.play = ""; if (tt.applied) tPrepare(); tt.ph = tUse() ? 1 : 2; tt.u = 1; $("tTeach").checked = !tUse(); tSync(); });
    on("pWho", () => drawP());
    onFrame($("tC"), (dt) => {
      if (tt.run) { for (let i = 0; i < 2 && tt.it < T_MAX; i++) { tPrepare(); tApply(); } tPrepare(); if (tt.it >= T_MAX) { tt.run = false; tSync(); } else tDraw(); return; }
      if (!tt.play) return;
      tt.u += (dt * tSpeed()) / T_DUR[tt.ph];
      if (tt.u < 1) { if (!reduce) tDraw(); return; }
      tt.u = 1;
      if (tt.play === "all" && !tUse() && tt.ph < 4) { if (tt.ph === 3 && tt.it >= T_MAX) tt.play = ""; else tPhase(tt.ph + 1); } else tt.play = "";
      if (tt.play) tDraw(); else tSync();
    });
    window.addEventListener("langchange", tSync);
    trainBtn(); cells(); setEq();
  }

  /* =================== REPOSITORY: Kuramoto on the 14 x 5 graph =================== */
  {
    const CH = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"];
    const POS = { AF3: [-0.3, 0.9], AF4: [0.3, 0.9], F7: [-0.8, 0.55], F3: [-0.35, 0.55], F4: [0.35, 0.55], F8: [0.8, 0.55], FC5: [-0.65, 0.2], FC6: [0.65, 0.2], T7: [-1, -0.15], T8: [1, -0.15], P7: [-0.8, -0.55], P8: [0.8, -0.55], O1: [-0.3, -0.9], O2: [0.3, -0.9] };
    const BANDS = ["δ", "θ", "α", "β", "γ"], R = 14, B = 5, N = R * B;
    const th = new Float64Array(N), amp = new Float64Array(N), xi = new Float64Array(N);
    let edges = [], time = 0, hist = [[], []], playing = !reduce, frameCount = 0;
    const Ks = bind("kKs", (v) => v.toFixed(1)), Kcf = bind("kKcf", (v) => v.toFixed(1)), gate = bind("kGate", (v) => v.toFixed(2)), spread = bind("kSpread", (v) => v.toFixed(2));
    function graph() {
      const g = val("kGraph"); const E = new Set();
      if (g === "chain") for (let i = 0; i < R - 1; i++) E.add(i + "-" + (i + 1));
      if (g === "montage") for (let i = 0; i < R; i++) {
        const d = CH.map((c, j) => [Math.hypot(POS[c][0] - POS[CH[i]][0], POS[c][1] - POS[CH[i]][1]), j]).filter((x) => x[1] !== i).sort((a, b) => a[0] - b[0]);
        for (const [, j] of d.slice(0, 3)) E.add(Math.min(i, j) + "-" + Math.max(i, j));
      }
      edges = [...E].map((s) => s.split("-").map(Number));
    }
    function reset() { const r = NE.rng((Math.random() * 1e9) | 0); for (let i = 0; i < N; i++) { th[i] = r() * 2 * Math.PI; amp[i] = r(); xi[i] = NE.gauss(r); } time = 0; hist = [[], []]; }
    graph(); reset();
    on("kGraph", () => { graph(); draw(); }); on("kReset", () => { reset(); draw(); }, "click");
    on("kPlay", () => { playing = !playing; $("kPlay").textContent = tr(playing ? "Pause" : "Play"); }, "click");
    $("kPlay").textContent = tr(playing ? "Pause" : "Play");
    on("kEdges", () => draw());
    const order = (idx) => { let c = 0, s = 0; for (const i of idx) { c += Math.cos(th[i]); s += Math.sin(th[i]); } return Math.hypot(c, s) / idx.length; };
    const ALL = [...Array(N).keys()], BYB = BANDS.map((_, b) => [...Array(R).keys()].map((r) => r * B + b));
    function step(dt) {
      const g = gate(), ks = Ks(), kcf = Kcf(), sp = spread(), band = val("kFreq") === "band", crossOn = chk("kCross");
      const base = band ? [0.6, 1.0, 1.45, 1.95, 2.6] : [1.2, 1.2, 1.2, 1.2, 1.2];
      const dth = new Float64Array(N), da = new Float64Array(N), deg = new Float64Array(R);
      for (const [i, j] of edges) { deg[i]++; deg[j]++; }
      for (let i = 0; i < N; i++) dth[i] = base[i % B] + sp * xi[i];
      for (const [p, q] of edges) for (let b = 0; b < B; b++) {
        const i = p * B + b, j = q * B + b, s = Math.sin(th[j] - th[i]);
        dth[i] += (g * ks * s) / deg[p]; dth[j] -= (g * ks * s) / deg[q];
        const dA = amp[j] - amp[i]; da[i] += ((1 - g) * 1.5 * dA) / deg[p]; da[j] -= ((1 - g) * 1.5 * dA) / deg[q];
      }
      if (crossOn) for (let r = 0; r < R; r++) for (let b = 0; b < B; b++) for (let c = b + 1; c < B; c++) {
        const i = r * B + b, j = r * B + c, s = Math.sin(th[j] - th[i]); dth[i] += (g * kcf * s) / 4; dth[j] -= (g * kcf * s) / 4;
        const dA = amp[j] - amp[i]; da[i] += ((1 - g) * 0.5 * dA) / 4; da[j] -= ((1 - g) * 0.5 * dA) / 4;
      }
      for (let i = 0; i < N; i++) { th[i] += dt * dth[i]; amp[i] += dt * da[i]; }
      time += dt;
    }
    const st = canvas($("kuraC"), draw);
    const chart = lineChart($("kuraChart"), { xlabel: "simulated time", ylabel: "order parameter r", y0: 0, y1: 1, title: "Synchronisation over time" });
    $("kuraChart").insertAdjacentHTML("beforeend", '<div id="kBars"></div>');
    function draw() {
      if (!st.w) return; bg(st); const c = st.ctx;
      const s = Math.min(st.w / 2.9, st.h / 2.45), cx = st.w / 2, cy = st.h / 2 + 4;
      const P = (ch) => [cx + POS[ch][0] * s * 1.15, cy - POS[ch][1] * s * 0.95];
      c.strokeStyle = rgba(COL.ink, 0.25); c.lineWidth = 2; c.beginPath(); c.ellipse(cx, cy, s * 1.42, s * 1.12, 0, 0, 7); c.stroke();
      c.beginPath(); c.moveTo(cx - 14, cy - s * 1.1); c.lineTo(cx, cy - s * 1.22); c.lineTo(cx + 14, cy - s * 1.1); c.stroke();
      if (chk("kEdges")) { c.strokeStyle = rgba(COL.brown, 0.75); c.lineWidth = 2; c.beginPath(); for (const [i, j] of edges) { const a = P(CH[i]), b = P(CH[j]); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); } c.stroke(); }
      const rr = Math.max(5, Math.min(11, s * 0.05)), cr = rr * 1.75;
      CH.forEach((ch, r) => {
        const [x, y] = P(ch);
        c.fillStyle = rgba(COL.bg, 0.8); c.beginPath(); c.arc(x, y, cr + rr + 3, 0, 7); c.fill();
        for (let b = 0; b < B; b++) {
          const i = r * B + b, ang = -Math.PI / 2 + (b * 2 * Math.PI) / B, bx = x + Math.cos(ang) * cr, by = y + Math.sin(ang) * cr;
          c.fillStyle = rgba(COL.c0, 0.15 + 0.7 * Math.max(0, Math.min(1, amp[i]))); c.beginPath(); c.arc(bx, by, rr, 0, 7); c.fill();
          c.strokeStyle = rgba(COL.ink, 0.5); c.lineWidth = 1; c.stroke();
          c.strokeStyle = COL.route; c.lineWidth = 2.2; c.lineCap = "round"; c.beginPath(); c.moveTo(bx, by); c.lineTo(bx + Math.cos(-th[i]) * rr * 0.95, by + Math.sin(-th[i]) * rr * 0.95); c.stroke();
        }
        label(st, ch, x, y + cr + rr + 12, COL.ink, "center");
      });
      const [lx, ly] = [16, st.h - 18]; label(st, "each electrode: dials δ θ α β γ clockwise from the top", lx, ly, COL.ink2);
    }
    function bars() {
      const rows = BYB.map((idx, b) => [BANDS[b], order(idx)]);
      $("kBars").innerHTML = '<div class="lg">' + esc(tr("synchronisation within each band now")) + '</div>' + rows.map(([n, r]) => `<div class="barrow"><span>${L2(n + " band", n + "-ритм")}</span><div><i style="width:${(r * 100).toFixed(1)}%"></i></div><span>${r.toFixed(2)}</span></div>`).join("");
    }
    function record() {
      hist[0].push([+time.toFixed(2), order(ALL)]); hist[1].push([+time.toFixed(2), BYB.reduce((a, idx) => a + order(idx), 0) / B]);
      const cut = time - 30; for (const h of hist) while (h.length && h[0][0] < cut) h.shift();
      chart.set([{ name: "all 70 nodes", short: "all nodes", c: "c1", pts: hist[0] }, { name: "mean within a band", short: "within band", c: "c0", pts: hist[1] }]);
      bars();
    }
    record(); draw();
    window.addEventListener("langchange", () => { $("kPlay").textContent = tr(playing ? "Pause" : "Play"); bars(); });
    onFrame($("kuraC"), (dt) => {
      if (!playing) return; for (let k = 0; k < 3; k++) step(0.02); draw();
      if (++frameCount % 6 === 0) record();
    });
  }

  /* =================== RESNET -> ODE =================== */
  {
    const st = canvas($("resC"), draw); let v;
    const L = bind("rL", null, draw), T = bind("rT", (x) => x.toFixed(1), draw);
    on("rField", draw); on("rCont", draw); on("rCloud", draw);
    function draw() {
      if (!st.w) return; v = fitSquare(st, 3); bg(st); axesCross(st, v);
      const name = val("rField"), f = field(name); arrows(st, v, f, 15, COL.brown, 0.45);
      const starts = chk("rCloud") ? [[-2.2, 1.6], [-1.4, -2], [2, -1.2], [1.6, 2], [0.4, 2.4], [-2.4, -0.4], [2.4, 0.6]] : [[-2.2, 1.6]];
      if (name === "vdp") starts.forEach((s) => { s[0] *= 0.7; s[1] *= 0.7; });
      let err = 0;
      for (const z0 of starts) {
        const ex = refPath(f, z0, T()), e = ex.pts.at(-1);
        if (chk("rCont")) path(st, v, ex.pts.map((p) => [p[1], p[2]]), COL.ink, 2, [6, 4], 0.75);
        const eu = NE.solve(f, z0, T(), T() / L(), "euler").pts.map((p) => [p[1], p[2]]);
        path(st, v, eu, COL.route, 2.5); eu.forEach((p, i) => dot(st, v, p, COL.route, i === 0 ? 5 : 3.2));
        const last = eu.at(-1); err += Math.hypot(last[0] - e[1], last[1] - e[2]);
      }
      $("rErr").textContent = fmt(err / starts.length);
      $("rPar").textContent = `82 (ResNet: ${82 * L()})`;
      label(st, L2(`${L()} residual block${L() > 1 ? "s" : ""}`, `остаточных блоков: ${L()}`) + `, Δt = ${(T() / L()).toFixed(3)}`, 12, st.h - 16, COL.ink);
    }
    draw();
  }

  /* =================== FIELD PLAYGROUND + SOLVER CONVERGENCE =================== */
  {
    const st = canvas($("fC"), paint); let v, cache = null, z0 = FIELDS.net.z0.slice(), f;
    const P = particles(reduce ? 0 : 260);
    const conv = lineChart($("convChart"), { xlabel: "field evaluations (NFE)", ylabel: "end-point error", logx: true, logy: true, title: "Error against cost for three solvers" });
    const A = $("fA"), Bn = $("fB");
    function setField(keep) {
      const F = FIELDS[val("fField")];
      if (!keep) {
        A.min = F.a[1]; A.max = F.a[2]; A.step = (F.a[2] - F.a[1]) / 100; A.value = F.a[3];
        Bn.min = F.b[1]; Bn.max = F.b[2]; Bn.step = F.b[4] || (F.b[2] - F.b[1]) / 100; Bn.value = F.b[3]; z0 = F.z0.slice(); P.reset();
      }
      $("fAL").textContent = tr(F.a[0]); $("fBL").textContent = tr(F.b[0]);
      $("fAO").textContent = (+A.value).toFixed(2); $("fBO").textContent = F.b[4] ? String(Math.round(+Bn.value)) : (+Bn.value).toFixed(2);
      f = F.make(+A.value, +Bn.value);
    }
    const H = bind("fH", (x) => x.toFixed(2), paint), Tm = bind("fT", (x) => x.toFixed(1), paint), tol = bind("fTol", (x) => "1e" + x, paint);
    on("fField", () => { setField(false); paint(); }); on("fA", () => { setField(true); paint(); }); on("fB", () => { setField(true); paint(); });
    on("fSolver", () => { $("fHRow").hidden = val("fSolver") === "adaptive"; $("fTolRow").hidden = val("fSolver") !== "adaptive"; paint(); });
    for (const id of ["fArrows", "fSteps", "fRef", "fCloud", "fBack"]) on(id, paint);
    on("fFlow", () => { P.reset(); paint(); });
    st.cv.addEventListener("pointerdown", (ev) => { z0 = toWorld(st, v, ev); paint(); });
    st.cv.addEventListener("pointermove", (ev) => { if (!v) return; const p = toWorld(st, v, ev), d = f(0, p); $("fTag").textContent = `z = (${p[0].toFixed(2)}, ${p[1].toFixed(2)})   f(z) = (${d[0].toFixed(2)}, ${d[1].toFixed(2)})`; });
    st.cv.addEventListener("pointerleave", () => { $("fTag").textContent = tr("click to place the start point"); });
    let convTimer = 0;
    function paint() {
      if (!st.w) return; v = fitSquare(st, 3);
      const off = document.createElement("canvas"), d = devicePixelRatio || 1; off.width = st.w * d; off.height = st.h * d;
      const o = { cv: off, ctx: off.getContext("2d"), w: st.w, h: st.h }; o.ctx.setTransform(d, 0, 0, d, 0, 0);
      bg(o); axesCross(o, v); if (chk("fArrows")) arrows(o, v, f, 17, COL.brown, 0.55);
      const method = val("fSolver"), T = Tm(), h = H(), tl = 10 ** tol();
      if (chk("fCloud")) for (let i = 0; i < 9; i++) for (let j = 0; j < 9; j++) {
        const s = [-2.6 + i * 0.65, -2.6 + j * 0.65], r = NE.solve(f, s, T, h, method, tl).pts.map((p) => [p[1], p[2]]);
        path(o, v, r, COL.route, 1.2, null, 0.45); dot(o, v, r.at(-1), COL.route, 2.2, false);
      }
      const ref = refPath(f, z0, T), sol = NE.solve(f, z0, T, h, method, tl);
      if (chk("fRef")) path(o, v, ref.pts.map((p) => [p[1], p[2]]), COL.ink, 2, [6, 4], 0.8);
      const pts = sol.pts.map((p) => [p[1], p[2]]);
      path(o, v, pts, COL.route, 3);
      if (chk("fSteps")) pts.forEach((p) => dot(o, v, p, COL.route, 3.6));
      dot(o, v, z0, COL.ink, 6); dot(o, v, pts.at(-1), COL.route, 6);
      if (chk("fBack")) {
        const back = NE.solve(f, pts.at(-1), -T, h, method, tl).pts.map((p) => [p[1], p[2]]);
        path(o, v, back, COL.ink, 2.5, [3, 5]); dot(o, v, back.at(-1), COL.ink2, 4);
        label(o, `${L2("back at start? miss = ", "вернулись в начало? промах = ")}${fmt(Math.hypot(back.at(-1)[0] - z0[0], back.at(-1)[1] - z0[1]))}`, 12, o.h - 16, COL.ink);
      }
      const e = ref.pts.at(-1), q = sol.pts.at(-1);
      $("fNfe").textContent = sol.nfe; $("fErr").textContent = fmt(Math.hypot(q[1] - e[1], q[2] - e[2]));
      $("fRej").textContent = method === "adaptive" ? sol.rejected : "–";
      cache = off; frame();
      clearTimeout(convTimer); convTimer = setTimeout(convergence, 120);
    }
    function frame() {
      if (!cache) return; const c = st.ctx; c.setTransform(1, 0, 0, 1, 0, 0); c.drawImage(cache, 0, 0); const d = devicePixelRatio || 1; c.setTransform(d, 0, 0, d, 0, 0);
      if (chk("fFlow")) P.draw(st, v, COL.ink);
    }
    function convergence() {
      const T = Tm(), ref = refPath(f, z0, T).pts.at(-1), series = [];
      const hs = [1, 0.5, 0.25, 0.125, 1 / 16, 1 / 32, 1 / 64, 1 / 128, 1 / 256];
      const names = { euler: ["Euler", "s1"], midpoint: ["Midpoint", "s2"], rk4: ["RK4", "s3"] }, orders = {};
      for (const m of ["euler", "midpoint", "rk4"]) {
        const pts = [], eh = [];
        for (const h of hs) { const r = NE.solve(f, z0, T, Math.min(h, T), m), q = r.pts.at(-1); const err = Math.hypot(q[1] - ref[1], q[2] - ref[2]); if (isFinite(err) && r.pts.at(-1)[0] >= T - 1e-9) { pts.push([r.nfe, Math.max(err, 1e-15)]); eh.push([h, err]); } }
        series.push({ name: names[m][0], c: names[m][1], pts, markers: true });
        const good = eh.filter((x) => x[1] > 1e-11 && x[1] < 1);
        orders[m] = good.length >= 2 ? Math.log(good.at(-2)[1] / good.at(-1)[1]) / Math.log(good.at(-2)[0] / good.at(-1)[0]) : NaN;
      }
      conv.set(series);
      $("ordE").textContent = fmt(orders.euler, 2); $("ordM").textContent = fmt(orders.midpoint, 2); $("ordR").textContent = fmt(orders.rk4, 2);
    }
    setField(false); paint();
    const resetTag = () => { $("fTag").textContent = tr("click to place the start point"); };
    resetTag(); window.addEventListener("langchange", () => { setField(true); resetTag(); });
    onFrame(st.cv, () => { if (reduce || !chk("fFlow") || !v) return; P.step(v, f, 1); frame(); });
  }

  /* =================== ADJOINT =================== */
  {
    const st = canvas($("aC"), draw); let v, z0 = [-2, 0.4], tgt = [1.6, 1.8];
    const T = bind("aT", (x) => x.toFixed(1), draw), prog = bind("aProg", (x) => Math.round(x * 100) + "%", draw);
    on("aField", () => { draw(); }); on("aRecon", draw); on("aDesc", draw);
    st.cv.addEventListener("pointerdown", (ev) => { const p = toWorld(st, v, ev); if (val("aClick") === "start") z0 = p; else tgt = p; draw(); });
    let anim = null;
    on("aPlay", () => { anim = performance.now(); }, "click");
    const jacT = (f, z, a) => { // a^T J(z), central differences
      const e = 1e-5, r = [0, 0];
      for (let k = 0; k < 2; k++) { const zp = z.slice(), zm = z.slice(); zp[k] += e; zm[k] -= e; const fp = f(0, zp), fm = f(0, zm); r[k] = (a[0] * (fp[0] - fm[0]) + a[1] * (fp[1] - fm[1])) / (2 * e); }
      return r;
    };
    function adjoint(f, zT, aT, Tv, n) { // integrate (z, a) backwards with RK4
      const h = Tv / n, out = [[zT.slice(), aT.slice()]]; let z = zT.slice(), a = aT.slice();
      const F = (z, a) => { const dz = f(0, z), ja = jacT(f, z, a); return [dz, [-ja[0], -ja[1]]]; };
      for (let k = 0; k < n; k++) {
        const s = -h, [z1, a1] = F(z, a), [z2, a2] = F([z[0] + s * z1[0] / 2, z[1] + s * z1[1] / 2], [a[0] + s * a1[0] / 2, a[1] + s * a1[1] / 2]);
        const [z3, a3] = F([z[0] + s * z2[0] / 2, z[1] + s * z2[1] / 2], [a[0] + s * a2[0] / 2, a[1] + s * a2[1] / 2]), [z4, a4] = F([z[0] + s * z3[0], z[1] + s * z3[1]], [a[0] + s * a3[0], a[1] + s * a3[1]]);
        z = [0, 1].map((i) => z[i] + (s * (z1[i] + 2 * z2[i] + 2 * z3[i] + z4[i])) / 6); a = [0, 1].map((i) => a[i] + (s * (a1[i] + 2 * a2[i] + 2 * a3[i] + a4[i])) / 6);
        out.push([z, a]);
      }
      return out;
    }
    function draw() {
      if (!st.w) return; v = fitSquare(st, 3); bg(st); axesCross(st, v);
      const f = field(val("aField")), Tv = T(), n = Math.max(30, Math.round(Tv * 100));
      arrows(st, v, f, 15, COL.brown, 0.4);
      const fw = NE.solve(f, z0, Tv, Tv / n, "rk4").pts, zT = [fw.at(-1)[1], fw.at(-1)[2]];
      const loss = (s) => { const q = NE.solve(f, s, Tv, Tv / n, "rk4").pts.at(-1); return (q[1] - tgt[0]) ** 2 + (q[2] - tgt[1]) ** 2; };
      const aT = [2 * (zT[0] - tgt[0]), 2 * (zT[1] - tgt[1])], back = adjoint(f, zT, aT, Tv, n), g = back.at(-1)[1];
      const e = 1e-5, gf = [0, 1].map((k) => { const p = z0.slice(), m = z0.slice(); p[k] += e; m[k] -= e; return (loss(p) - loss(m)) / (2 * e); });
      path(st, v, fw.map((p) => [p[1], p[2]]), COL.route, 3);
      const upto = Math.round(prog() * n), shown = back.slice(0, upto + 1);
      if (chk("aRecon")) path(st, v, shown.map((p) => p[0]), COL.ink, 2, [4, 4]);
      const amax = Math.max(1e-9, ...back.map((p) => Math.hypot(p[1][0], p[1][1]))), unit = (v.x1 - v.x0) * 0.13;
      const c = st.ctx;
      for (let k = 0; k <= upto; k += Math.max(1, Math.round(n / 14))) {
        const [z, a] = back[k], m = Math.hypot(a[0], a[1]); if (m < 1e-12) continue;
        const L = unit * (0.35 + 0.65 * (m / amax)), p0 = [X(st, v, z[0]), Y(st, v, z[1])], p1 = [X(st, v, z[0] + (a[0] / m) * L), Y(st, v, z[1] + (a[1] / m) * L)];
        c.strokeStyle = COL.brown; c.lineWidth = 2.4; c.beginPath(); c.moveTo(...p0); c.lineTo(...p1); c.stroke();
        const ang = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]); c.fillStyle = COL.brown; c.beginPath(); c.moveTo(...p1);
        c.lineTo(p1[0] - 8 * Math.cos(ang - 0.4), p1[1] - 8 * Math.sin(ang - 0.4)); c.lineTo(p1[0] - 8 * Math.cos(ang + 0.4), p1[1] - 8 * Math.sin(ang + 0.4)); c.closePath(); c.fill();
      }
      if (chk("aDesc")) {
        const eta = 0.15 / Math.max(1, Math.hypot(g[0], g[1]) / 3), z1 = [z0[0] - eta * g[0], z0[1] - eta * g[1]];
        path(st, v, [z0, z1], COL.ink, 2.5); dot(st, v, z1, COL.ink2, 4);
        path(st, v, NE.solve(f, z1, Tv, Tv / n, "rk4").pts.map((p) => [p[1], p[2]]), COL.route, 1.5, [2, 4], 0.8);
        label(st, L2(`new loss ${fmt(loss(z1))} (was ${fmt(loss(z0))})`, `новые потери ${fmt(loss(z1))} (было ${fmt(loss(z0))})`), 12, st.h - 16);
      }
      cross(st, v, tgt, COL.ink); dot(st, v, z0, COL.ink, 6); dot(st, v, zT, COL.route, 6);
      label(st, "z(0)", X(st, v, z0[0]) + 10, Y(st, v, z0[1]) - 12); label(st, "z(T)", X(st, v, zT[0]) + 10, Y(st, v, zT[1]) - 12); label(st, "target", X(st, v, tgt[0]) + 10, Y(st, v, tgt[1]) + 14);
      $("aGA").textContent = `(${fmt(g[0], 3)}, ${fmt(g[1], 3)})`; $("aGF").textContent = `(${fmt(gf[0], 3)}, ${fmt(gf[1], 3)})`; $("aMem").textContent = `${n + 1} ${L2("vs", "против")} 2`;
    }
    draw();
    onFrame(st.cv, (dt, now) => {
      if (anim == null) return; const p = Math.min(1, (now - anim) / 2200); $("aProg").value = p; $("aProgO").textContent = Math.round(p * 100) + "%"; draw(); if (p >= 1) anim = null;
    });
  }

  /* =================== CLASSIFICATION: MLP vs NEURAL ODE =================== */
  {
    const N = 200; let data, mlp, fld, ro, it = 0, running = false, hist = { m: [], n: [] }, ms = { m: 0, n: 0 }, ver = 0, flowCache = null, tAnim = 0;
    const noise = bind("cNoise", (x) => x.toFixed(2), () => { gen(); resetAll(); }), MH = bind("cMH", null, () => resetAll()), MD = bind("cMD", null, () => resetAll());
    const NH = bind("cNH", null, () => resetAll()), NS = bind("cNS", null, () => { flowCache = null; drawAll(); }), NT = bind("cNT", (x) => x.toFixed(1), () => { flowCache = null; drawAll(); });
    const LR = bind("cLR", (x) => (10 ** x).toFixed(3)), TIME = bind("cTime", (x) => x.toFixed(2) + "·T", () => drawN());
    on("cData", () => { gen(); resetAll(); }); on("cAug", () => resetAll()); on("cNSolver", () => { flowCache = null; drawAll(); });
    on("cGrid", () => drawN()); on("cRegion", () => drawAll());
    on("cTrain", () => { running = !running; $("cTrain").textContent = tr(running ? "Pause" : "Train"); }, "click");
    on("cReset", () => resetAll(), "click");
    function gen() {
      const r = NE.rng(42), nz = noise(), name = val("cData"), X = [], y = [];
      for (let i = 0; i < N; i++) {
        const c = i % 2; let p;
        if (name === "rings") { const rad = c ? 1.35 + r() * 0.65 : r() * 0.75, a = r() * 2 * Math.PI; p = [rad * Math.cos(a), rad * Math.sin(a)]; }
        else if (name === "moons") { const t = r() * Math.PI; p = c ? [1 - Math.cos(t), 0.5 - Math.sin(t)] : [Math.cos(t), Math.sin(t)]; p = [(p[0] - 0.5) * 1.6, (p[1] - 0.25) * 1.6]; }
        else if (name === "spiral") { const t = 0.15 + r() * 0.85, a = 3.6 * t * Math.PI + c * Math.PI; p = [2.1 * t * Math.cos(a), 2.1 * t * Math.sin(a)]; }
        else { const sx = r() < 0.5 ? -1 : 1, sy = (c ? -1 : 1) * sx; p = [sx * 1.1 + NE.gauss(r) * 0.35, sy * 1.1 + NE.gauss(r) * 0.35]; }
        X.push([p[0] + NE.gauss(r) * nz * 1.5, p[1] + NE.gauss(r) * nz * 1.5]); y.push(c);
      }
      data = { X, y };
    }
    const dim = () => (chk("cAug") ? 3 : 2);
    function resetAll() {
      const d = dim(); mlp = new NE.Net([2, ...Array(MD()).fill(MH()), 1], { seed: 3 });
      fld = new NE.Net([d, NH(), d], { seed: 5, zeroLast: 0.5 }); ro = new NE.Net([d, 1], { seed: 9 });
      hist = { m: [], n: [] }; it = 0; ver++; flowCache = null; updStats(); drawAll();
    }
    const dts = () => Array(NS()).fill(NT() / NS());
    const lift = (p) => (dim() === 3 ? [p[0], p[1], 0] : [p[0], p[1]]);
    const predM = (p) => NE.sigmoid(mlp.out(p)[0]);
    const flow = (p) => NE.odeForward(fld, lift(p), dts(), val("cNSolver")).states;
    const predN = (p) => NE.sigmoid(ro.out(flow(p).at(-1))[0]);
    function trainStep() {
      const lr = 10 ** LR() / (1 + it / 600), m = val("cNSolver"), dt = dts(); let lm = 0, ln = 0, t0 = performance.now();
      for (let i = 0; i < N; i++) {
        const hs = mlp.forward(data.X[i]), l = hs.at(-1)[0], p = NE.sigmoid(l), y = data.y[i];
        lm += -(y * Math.log(p + 1e-12) + (1 - y) * Math.log(1 - p + 1e-12)); mlp.backward(hs, [(p - y) / N]);
      }
      mlp.adam(lr); const t1 = performance.now();
      for (let i = 0; i < N; i++) {
        const fw = NE.odeForward(fld, lift(data.X[i]), dt, m), hs = ro.forward(fw.states.at(-1)), p = NE.sigmoid(hs.at(-1)[0]), y = data.y[i];
        ln += -(y * Math.log(p + 1e-12) + (1 - y) * Math.log(1 - p + 1e-12));
        const gz = ro.backward(hs, [(p - y) / N]); NE.odeBackward(fld, fw, dt, m, { [dt.length]: gz });
      }
      fld.adam(lr); ro.adam(lr); const t2 = performance.now();
      ms.m = 0.8 * ms.m + 0.2 * (t1 - t0); ms.n = 0.8 * ms.n + 0.2 * (t2 - t1);
      it++; hist.m.push([it, lm / N]); hist.n.push([it, ln / N]); ver++;
    }
    const acc = (pred) => data.X.reduce((a, p, i) => a + ((pred(p) > 0.5 ? 1 : 0) === data.y[i] ? 1 : 0), 0) / N;
    function updStats() {
      if (!mlp || !fld) return;
      $("cMAcc").textContent = (acc(predM) * 100).toFixed(1) + "%"; $("cNAcc").textContent = (acc(predN) * 100).toFixed(1) + "%";
      $("cMPar").textContent = mlp.n; $("cNPar").textContent = fld.n + ro.n;
      $("cMMs").textContent = it ? ms.m.toFixed(1) : "–"; $("cNMs").textContent = it ? ms.n.toFixed(1) : "–";
      $("cNfe").textContent = NS() * NE.EVALS[val("cNSolver")];
    }
    const chart = lineChart($("lossChart"), { xlabel: "training step", ylabel: "cross-entropy loss", logy: true, title: "Training loss of both models" });
    const stM = canvas($("cM"), drawM), stN = canvas($("cN"), drawN);
    const V = view(-2.7, 2.7, -2.7, 2.7);
    function pointsAt(st, P, W = V) {
      const c = st.ctx;
      P.forEach((p, i) => {
        const x = X(st, W, p[0]), y = Y(st, W, p[1]);
        if (data.y[i]) { c.fillStyle = COL.bg; c.fillRect(x - 5.5, y - 5.5, 11, 11); c.fillStyle = COL.c1; c.fillRect(x - 3.8, y - 3.8, 7.6, 7.6); }
        else { c.fillStyle = COL.bg; c.beginPath(); c.arc(x, y, 6, 0, 7); c.fill(); c.fillStyle = COL.c0; c.beginPath(); c.arc(x, y, 4.2, 0, 7); c.fill(); }
      });
    }
    const shade = (p, a = 1) => rgba(p > 0.5 ? COL.c1 : COL.c0, a * (0.08 + 0.5 * Math.abs(p - 0.5)));
    function drawM() {
      if (!stM.w || !mlp) return; bg(stM, COL.bg); const c = stM.ctx;
      if (chk("cRegion")) { const n = 56, cw = stM.w / n, chh = stM.h / n; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const x = V.x0 + ((i + 0.5) / n) * (V.x1 - V.x0), y = V.y1 - ((j + 0.5) / n) * (V.y1 - V.y0); c.fillStyle = shade(predM([x, y])); c.fillRect(i * cw, j * chh, cw + 0.6, chh + 0.6); } }
      pointsAt(stM, data.X);
    }
    function buildFlow() {
      const n = 26, corners = [], centres = [];
      for (let i = 0; i <= n; i++) { corners.push([]); for (let j = 0; j <= n; j++) corners[i].push(flow([V.x0 + (i / n) * (V.x1 - V.x0), V.y0 + (j / n) * (V.y1 - V.y0)])); }
      for (let i = 0; i < n; i++) { centres.push([]); for (let j = 0; j < n; j++) { const s = flow([V.x0 + ((i + 0.5) / n) * (V.x1 - V.x0), V.y0 + ((j + 0.5) / n) * (V.y1 - V.y0)]); centres[i].push(NE.sigmoid(ro.out(s.at(-1))[0])); } }
      flowCache = { ver, n, corners, centres, pts: data.X.map(flow) };
    }
    const at = (states, tau) => { const s = tau * (states.length - 1), k = Math.min(states.length - 2, Math.floor(s)), w = s - k; if (states.length < 2) return states[0]; const a = states[k], b = states[k + 1]; return [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w]; };
    function drawN() {
      if (!stN.w || !fld) return; if (!flowCache || flowCache.ver !== ver) buildFlow();
      const tau = chk("cAnim") ? Math.min(1, tAnim) : TIME(), c = stN.ctx, F = flowCache; bg(stN, COL.bg);
      const now = F.pts.map((s) => at(s, tau)); // zoom out to follow the points if the flow carries them away
      const bx = [Math.min(...now.map((p) => p[0])), Math.max(...now.map((p) => p[0]))], by = [Math.min(...now.map((p) => p[1])), Math.max(...now.map((p) => p[1]))];
      const half = Math.max(2.7, 0.55 * Math.max(bx[1] - bx[0], by[1] - by[0]) + 0.3), cx = half > 2.7 ? (bx[0] + bx[1]) / 2 : 0, cy = half > 2.7 ? (by[0] + by[1]) / 2 : 0;
      const W = view(cx - half, cx + half, cy - half, cy + half);
      const P = (s) => [X(stN, W, at(s, tau)[0]), Y(stN, W, at(s, tau)[1])];
      const cp = F.corners.map((col) => col.map(P));
      const far = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) > stN.w * 0.3; // a cell torn apart by the flow is skipped
      if (chk("cRegion")) for (let i = 0; i < F.n; i++) for (let j = 0; j < F.n; j++) {
        if (far(cp[i][j], cp[i + 1][j + 1]) || far(cp[i + 1][j], cp[i][j + 1])) continue;
        c.fillStyle = shade(F.centres[i][j]); c.beginPath(); c.moveTo(...cp[i][j]); c.lineTo(...cp[i + 1][j]); c.lineTo(...cp[i + 1][j + 1]); c.lineTo(...cp[i][j + 1]); c.closePath(); c.fill();
      }
      if (chk("cGrid")) {
        c.strokeStyle = rgba(COL.ink, 0.28); c.lineWidth = 1; c.beginPath();
        for (let i = 0; i <= F.n; i += 2) cp[i].forEach((p, j) => (j && !far(p, cp[i][j - 1]) ? c.lineTo(...p) : c.moveTo(...p)));
        for (let j = 0; j <= F.n; j += 2) for (let i = 0; i <= F.n; i++) (i && !far(cp[i][j], cp[i - 1][j]) ? c.lineTo(...cp[i][j]) : c.moveTo(...cp[i][j]));
        c.stroke();
      }
      if (tau > 0.999 && dim() === 2) { // the readout is a straight line in z-space
        const w = ro.p, a = w[0], b = w[1], k = w[2], pts = [];
        if (Math.abs(b) > 1e-9) pts.push([W.x0, -(a * W.x0 + k) / b], [W.x1, -(a * W.x1 + k) / b]); else pts.push([-k / a, W.y0], [-k / a, W.y1]);
        path(stN, W, pts, COL.ink, 2, [6, 4]);
      }
      pointsAt(stN, now, W);
      $("cNTag").textContent = `${L2("Neural ODE at t = ", "Neural ODE в момент t = ")}${(tau * NT()).toFixed(2)}${dim() === 3 ? L2(", first 2 of 3 dims", ", первые 2 из 3 измерений") : ""}${half > 2.7 ? `${L2(", zoomed out ×", ", отдалено ×")}${(half / 2.7).toFixed(1)}` : ""}`;
    }
    function drawAll() { drawM(); drawN(); chart.set([{ name: "MLP", c: "mlp", pts: hist.m }, { name: "Neural ODE", c: "node", pts: hist.n }]); }
    gen(); resetAll();
    window.addEventListener("langchange", () => { $("cTrain").textContent = tr(running ? "Pause" : "Train"); updStats(); });
    let frames = 0;
    onFrame(stN.cv, (dt) => {
      let dirty = false;
      if (running) { const t0 = performance.now(); do { trainStep(); } while (performance.now() - t0 < 14); dirty = true; if (it >= 3000) { running = false; $("cTrain").textContent = tr("Train"); } }
      if (chk("cAnim") && !reduce) { tAnim += dt / 3; if (tAnim > 1.35) tAnim = 0; flowCache && flowCache.ver === ver ? drawN() : null; }
      if (dirty && ++frames % 6 === 0) { updStats(); drawAll(); }
    });
  }

  /* =================== CROSSING (1-D) =================== */
  {
    const NX = 41, xs = Array.from({ length: NX }, (_, i) => -1 + (2 * i) / (NX - 1)), T = 1.5, S = 12;
    const TG = { neg: (x) => -x, sq: (x) => x * x - 0.5, stretch: (x) => 1.6 * x, sin: (x) => 0.8 * Math.sin(3 * x) };
    let mlp, fld, it = 0, running = false, hist = { m: [], n: [] };
    const Hh = bind("xH", null, () => reset());
    on("xTarget", () => reset()); on("xAug", () => reset()); on("xJumps", () => draw());
    on("xTrain", () => { running = !running; $("xTrain").textContent = tr(running ? "Pause" : "Train"); }, "click"); on("xReset", () => reset(), "click");
    const d = () => (chk("xAug") ? 2 : 1), dts = Array(S).fill(T / S);
    const lift = (x) => (d() === 2 ? [x, 0] : [x]);
    function reset() { mlp = new NE.Net([1, Hh(), Hh(), 1], { seed: 4 }); fld = new NE.Net([d(), Hh(), d()], { seed: 6, zeroLast: 0.5 }); it = 0; hist = { m: [], n: [] }; draw(); }
    function step() {
      const tg = TG[val("xTarget")]; let lm = 0, ln = 0;
      for (const x of xs) {
        const hs = mlp.forward([x]), e = hs.at(-1)[0] - tg(x); lm += e * e; mlp.backward(hs, [(2 * e) / NX]);
        const fw = NE.odeForward(fld, lift(x), dts, "rk4"), zT = fw.states.at(-1), en = zT[0] - tg(x); ln += en * en;
        const g = new Float64Array(d()); g[0] = (2 * en) / NX; NE.odeBackward(fld, fw, dts, "rk4", { [S]: g });
      }
      const lr = 0.01 / (1 + it / 600); mlp.adam(lr); fld.adam(lr); it++; hist.m.push([it, lm / NX]); hist.n.push([it, ln / NX]);
    }
    const stT = canvas($("xT"), draw), stF = canvas($("xF"), draw);
    const chart = lineChart($("xChart"), { xlabel: "training step", ylabel: "mean squared error", logy: true, title: "Fit error of both models" });
    const VT = view(-0.08 * T, T * 1.08, -2, 2), VF = view(-1.15, 1.15, -2, 2);
    function draw() {
      if (!stT.w || !mlp) return; const tg = TG[val("xTarget")];
      bg(stT, COL.bg); axesCross(stT, VT);
      const starts = Array.from({ length: 13 }, (_, i) => -1 + i / 6);
      if (chk("xJumps")) for (const x of starts) path(stT, VT, [[0, x], [T, mlp.out([x])[0]]], COL.mlp, 1.4, [5, 4], 0.75);
      starts.forEach((x, i) => {
        const s = NE.odeForward(fld, lift(x), dts, "rk4").states, col = mix(COL.bg, COL.node, 0.3 + (0.7 * i) / 12);
        const c = stT.ctx; c.strokeStyle = col; c.lineWidth = 2.4; c.beginPath(); s.forEach((z, k) => { const px = X(stT, VT, k * (T / S)), py = Y(stT, VT, z[0]); k ? c.lineTo(px, py) : c.moveTo(px, py); }); c.stroke();
        dot(stT, VT, [T, tg(x)], COL.ink, 2.6, false);
      });
      label(stT, "t = 0", X(stT, VT, 0) + 6, stT.h - 14, COL.ink2); label(stT, "t = T", X(stT, VT, T) - 6, stT.h - 14, COL.ink2, "right");
      label(stT, "black dots: targets at t = T", 10, 50, COL.ink2);
      bg(stF, COL.bg); axesCross(stF, VF);
      const grid = Array.from({ length: 81 }, (_, i) => -1.1 + (2.2 * i) / 80);
      path(stF, VF, grid.map((x) => [x, tg(x)]), COL.ink, 2, [6, 4]);
      path(stF, VF, grid.map((x) => [x, mlp.out([x])[0]]), COL.mlp, 2.5);
      path(stF, VF, grid.map((x) => [x, NE.odeForward(fld, lift(x), dts, "rk4").states.at(-1)[0]]), COL.node, 2.5);
      label(stF, "target (dashed)", 10, 50, COL.ink); label(stF, "MLP", 10, 68, COL.mlp); label(stF, "Neural ODE", 10, 86, COL.node);
      chart.set([{ name: "MLP", c: "mlp", pts: hist.m }, { name: "Neural ODE", c: "node", pts: hist.n }]);
      $("xMM").textContent = hist.m.length ? fmt(hist.m.at(-1)[1]) : "–"; $("xNM").textContent = hist.n.length ? fmt(hist.n.at(-1)[1]) : "–";
    }
    reset();
    window.addEventListener("langchange", () => { $("xTrain").textContent = tr(running ? "Pause" : "Train"); });
    let frames = 0;
    onFrame(stT.cv, () => {
      if (!running) return; const t0 = performance.now(); do { step(); } while (performance.now() - t0 < 12);
      if (it >= 2500) { running = false; $("xTrain").textContent = tr("Train"); }
      if (++frames % 4 === 0) draw();
    });
  }

  /* =================== IRREGULAR TIME SERIES =================== */
  {
    const SYS = {
      spiral: { f: (t, z) => [-0.08 * z[0] - 1.0 * z[1], 1.0 * z[0] - 0.08 * z[1]], z0: [2.2, 0], T: 16 },
      vdp: { f: (t, z) => [z[1], (1 - z[0] * z[0]) * z[1] - z[0]], z0: [0.4, 0], T: 18 },
      pend: { f: (t, z) => [z[1], -1.3 * Math.sin(z[0]) - 0.04 * z[1]], z0: [2.3, 0], T: 16 },
    };
    let sys, truth, obs, mlp, fld, it = 0, running = false, hist = { m: [], n: [] }, seed = 1;
    const Nn = bind("sN", null, () => newData()), irr = bind("sIrr", (x) => x.toFixed(2), () => newData()), nz = bind("sNoise", (x) => x.toFixed(2), () => newData()), frac = bind("sTrainFrac", (x) => Math.round(x * 100) + "%", () => newData());
    on("sSys", () => newData()); on("sTrue", () => draw());
    on("sTrain", () => { running = !running; $("sTrain").textContent = tr(running ? "Pause" : "Train"); }, "click"); on("sReset", () => { seed++; newData(); }, "click");
    const truthAt = (t) => { const k = Math.min(truth.length - 1, Math.max(0, Math.round(t / 0.01))); return [truth[k][1], truth[k][2]]; };
    function newData() {
      sys = SYS[val("sSys")]; truth = NE.solve(sys.f, sys.z0, sys.T, 0.01, "rk4").pts;
      const r = NE.rng(seed * 97 + 3), n = Nn(), Tt = frac() * sys.T, rnd = Array.from({ length: n - 1 }, () => r() * Tt).sort((a, b) => a - b);
      const times = [0, ...Array.from({ length: n - 1 }, (_, i) => (1 - irr()) * (((i + 1) * Tt) / (n - 1)) + irr() * rnd[i])].sort((a, b) => a - b);
      obs = times.map((t, i) => { const z = truthAt(t); return { t, z: i === 0 ? z : [z[0] + NE.gauss(r) * nz(), z[1] + NE.gauss(r) * nz()] }; });
      mlp = new NE.Net([1, 32, 32, 2], { seed: 2 }); fld = new NE.Net([2, 24, 2], { seed: 8, zeroLast: 0.5 }); it = 0; hist = { m: [], n: [] }; draw();
    }
    const tin = (t) => [(2 * t) / sys.T - 1];
    function grid(times, hmax) { // step list covering the sorted times, and the state index of each time
      const dts = [], idx = [0]; let k = 0;
      for (let i = 1; i < times.length; i++) { const span = times[i] - times[i - 1], m = Math.max(1, Math.ceil(span / hmax - 1e-9)); for (let j = 0; j < m; j++) dts.push(span / m); k += m; idx.push(k); }
      return { dts, idx };
    }
    function step() {
      const horizon = Math.min(1, 0.3 + it / 400), Tt = frac() * sys.T, use = obs.filter((o) => o.t <= horizon * Tt + 1e-9);
      let lm = 0; for (const o of obs) { const hs = mlp.forward(tin(o.t)), p = hs.at(-1), e = [p[0] - o.z[0], p[1] - o.z[1]]; lm += e[0] ** 2 + e[1] ** 2; mlp.backward(hs, [(2 * e[0]) / obs.length, (2 * e[1]) / obs.length]); }
      mlp.adam(0.01 / (1 + it / 800));
      const g = grid(use.map((o) => o.t), 0.25), fw = NE.odeForward(fld, obs[0].z, g.dts, "rk4"), gs = {}; let ln = 0;
      use.forEach((o, i) => { const z = fw.states[g.idx[i]], e = [z[0] - o.z[0], z[1] - o.z[1]]; if (!isFinite(e[0])) return; ln += e[0] ** 2 + e[1] ** 2; if (i) gs[g.idx[i]] = [(2 * e[0]) / use.length, (2 * e[1]) / use.length]; });
      NE.odeBackward(fld, fw, g.dts, "rk4", gs); fld.adam(0.012 / (1 + it / 800));
      it++; hist.m.push([it, lm / obs.length]); hist.n.push([it, ln / use.length]);
    }
    const stP = canvas($("sP"), draw), stX = canvas($("sX"), draw);
    const chart = lineChart($("sChart"), { xlabel: "training step", ylabel: "training loss (MSE)", logy: true, title: "Training loss of both models" });
    const VP = view(-3, 3, -3, 3);
    function draw() {
      if (!stP.w || !mlp) return;
      const ts = Array.from({ length: 321 }, (_, i) => (i * sys.T) / 320), Tt = frac() * sys.T;
      const pm = ts.map((t) => mlp.out(tin(t))), sn = NE.solve((t, z) => fld.out(z), obs[0].z, sys.T, 0.05, "rk4").pts, pn = ts.map((t) => { const k = Math.min(sn.length - 1, Math.round(t / 0.05)); return [sn[k][1], sn[k][2]]; });
      const tr = ts.map(truthAt);
      bg(stP, COL.bg); axesCross(stP, VP);
      if (chk("sTrue")) path(stP, VP, tr, COL.ink, 1.6, [5, 4], 0.7);
      path(stP, VP, pm, COL.mlp, 2.2); path(stP, VP, pn, COL.node, 2.5);
      obs.forEach((o) => dot(stP, VP, o.z, COL.ink, 3.4));
      label(stP, "MLP of time", 10, 50, COL.mlp); label(stP, "Neural ODE", 10, 68, COL.node); label(stP, "dots: observations", 10, 86, COL.ink2);
      const VX = view(-0.03 * sys.T, sys.T * 1.03, -3, 3), c = stX.ctx; bg(stX, COL.bg);
      c.fillStyle = rgba(COL.c0, 0.12); c.fillRect(X(stX, VX, 0), 0, X(stX, VX, Tt) - X(stX, VX, 0), stX.h); axesCross(stX, VX);
      if (chk("sTrue")) path(stX, VX, ts.map((t, i) => [t, tr[i][0]]), COL.ink, 1.6, [5, 4], 0.7);
      path(stX, VX, ts.map((t, i) => [t, pm[i][0]]), COL.mlp, 2.2); path(stX, VX, ts.map((t, i) => [t, pn[i][0]]), COL.node, 2.5);
      obs.forEach((o) => dot(stX, VX, [o.t, o.z[0]], COL.ink, 3.2));
      label(stX, "training window", X(stX, VX, Tt) - 8, stX.h - 14, COL.ink2, "right"); label(stX, "extrapolation", X(stX, VX, Tt) + 8, stX.h - 14, COL.ink2);
      const rms = (pred, inside) => { let s = 0, n = 0; ts.forEach((t, i) => { if (t <= Tt === inside) { s += (pred[i][0] - tr[i][0]) ** 2 + (pred[i][1] - tr[i][1]) ** 2; n++; } }); return n ? Math.sqrt(s / n) : NaN; };
      $("sMIn").textContent = fmt(rms(pm, true)); $("sNIn").textContent = fmt(rms(pn, true));
      $("sMOut").textContent = frac() < 1 ? fmt(rms(pm, false)) : "–"; $("sNOut").textContent = frac() < 1 ? fmt(rms(pn, false)) : "–";
      chart.set([{ name: "MLP of time", short: "MLP", c: "mlp", pts: hist.m }, { name: "Neural ODE", c: "node", pts: hist.n }]);
    }
    newData();
    window.addEventListener("langchange", () => { $("sTrain").textContent = tr(running ? "Pause" : "Train"); });
    let frames = 0;
    onFrame(stP.cv, () => {
      if (!running) return; const t0 = performance.now(); do { step(); } while (performance.now() - t0 < 12);
      if (it >= 4000) { running = false; $("sTrain").textContent = tr("Train"); }
      if (++frames % 5 === 0) draw();
    });
  }
}
