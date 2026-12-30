/* Topic A models (Mele, Financial Economics, Section 5.7), solved in the browser.
   5.7.1 liquidity management: closed form for the dividend threshold.
   5.7.2 DeMarzo-Sannikov contracting: RK4 shooting on the principal's HJB.
   Mirrors topic_a.py in projects/mele-5-7/python. */
(function (root) {
  "use strict";

  /* ---------- 5.7.1 liquidity management ---------- */
  function liqSolve(mu, sigma, r, dbar) {
    if (!(mu > 0)) return { ok: false, msg: "The drift \u03bc must be positive." };
    const s2 = sigma * sigma, d1 = Math.sqrt(mu * mu + 2 * r * s2);
    const a1 = (-mu - d1) / s2, a2 = (-mu + d1) / s2;
    const sol = { ok: true, mu, sigma, r, dbar, a1, a2, reflected: !isFinite(dbar), corner: false };
    if (sol.reflected) {
      sol.k0 = 2 * Math.log(Math.abs(a1) / a2) / (a2 - a1);
      sol.A = 1 / (a2 * Math.exp(a2 * sol.k0) - a1 * Math.exp(a1 * sol.k0));
      sol.b1 = NaN; sol.B = NaN;
    } else {
      const d2 = Math.sqrt((mu - dbar) ** 2 + 2 * r * s2);
      const b1 = (-(mu - dbar) - d2) / s2, target = dbar / r + 1 / b1;
      sol.b1 = b1;
      if (target <= 0) { sol.corner = true; sol.k0 = 0; sol.A = NaN; sol.B = -dbar / r; }
      else if (target >= 1 / a2) return { ok: false, msg: "No finite threshold for these parameters." };
      else {
        const ratio = k => (1 - Math.exp((a1 - a2) * k)) / (a2 - a1 * Math.exp((a1 - a2) * k));
        let lo = 0, hi = 1;
        while (ratio(hi) < target) hi *= 2;
        for (let i = 0; i < 200; i++) { const m = 0.5 * (lo + hi); if (ratio(m) < target) lo = m; else hi = m; }
        sol.k0 = 0.5 * (lo + hi);
        sol.A = 1 / (a2 * Math.exp(a2 * sol.k0) - a1 * Math.exp(a1 * sol.k0));
        sol.B = Math.exp(-b1 * sol.k0) / b1;
      }
    }
    sol.value = k => liqValue(sol, k);
    sol.Vk0 = sol.value(sol.k0)[0];
    return sol;
  }

  function liqValue(s, k) {               // returns [V(k), V'(k)]
    if (k < 0) return [0, 0];
    if (k <= s.k0 && !s.corner)
      return [s.A * (Math.exp(s.a2 * k) - Math.exp(s.a1 * k)),
              s.A * (s.a2 * Math.exp(s.a2 * k) - s.a1 * Math.exp(s.a1 * k))];
    if (s.reflected) return [k - s.k0 + s.mu / s.r, 1];
    return [s.B * Math.exp(s.b1 * k) + s.dbar / s.r, s.B * s.b1 * Math.exp(s.b1 * k)];
  }

  /* ---------- 5.7.2 continuous-time contracting ---------- */
  // r V = mu + rho w V' + 0.5 lam^2 sigma^2 V''  on [R, wbar]
  // V(R) = L, V'(wbar) = -1, V''(wbar) = 0  =>  V(wbar) = (mu - rho wbar)/r
  function integrate(p, wbar, n, keep) {
    const c = 0.5 * p.lam * p.lam * p.sigma * p.sigma;
    const f = (w, V, D) => [D, (p.r * V - p.mu - p.rho * w * D) / c];
    const h = (p.R - wbar) / n;
    let w = wbar, V = (p.mu - p.rho * wbar) / p.r, D = -1;
    const W = keep ? [w] : null, Vs = keep ? [V] : null, Ds = keep ? [D] : null;
    for (let i = 0; i < n; i++) {
      const k1 = f(w, V, D);
      const k2 = f(w + h / 2, V + h / 2 * k1[0], D + h / 2 * k1[1]);
      const k3 = f(w + h / 2, V + h / 2 * k2[0], D + h / 2 * k2[1]);
      const k4 = f(w + h, V + h * k3[0], D + h * k3[1]);
      V += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
      D += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
      w += h;
      if (!isFinite(V)) return null;
      if (keep) { W.push(w); Vs.push(V); Ds.push(D); }
    }
    return keep ? { w: W.reverse(), V: Vs.reverse(), Vp: Ds.reverse() } : V;
  }

  function dsSolve(p) {
    if (!(p.rho > p.r)) return { ok: false, msg: "The model needs \u03c1 > r (the agent is less patient)." };
    if (!(p.lam > 0)) return { ok: false, msg: "\u03bb must be positive." };
    const miss = wb => { const v = integrate(p, wb, 600, false); return v === null ? NaN : v - p.L; };
    const top = Math.max(p.R + 1, p.mu / p.rho), m = 60;
    let a = NaN, b = NaN, fa, prev = null, prevw = null;
    for (let i = 1; i <= m; i++) {
      const wb = p.R + (top - p.R) * i / m, v = miss(wb);
      if (prev !== null && isFinite(v) && isFinite(prev) && Math.sign(v) !== Math.sign(prev)) { a = prevw; b = wb; fa = prev; break; }
      prev = v; prevw = wb;
    }
    if (!isFinite(a)) return { ok: false, msg: "No payment threshold found; try a higher liquidation value L or a lower R." };
    for (let i = 0; i < 80; i++) {
      const c = 0.5 * (a + b), fc = miss(c);
      if (Math.sign(fc) === Math.sign(fa)) { a = c; fa = fc; } else b = c;
    }
    const wbar = 0.5 * (a + b), g = integrate(p, wbar, 800, true);
    let im = 0; g.V.forEach((v, i) => { if (v > g.V[im]) im = i; });
    const sol = { ok: true, p, wbar, w: g.w, V: g.V, Vp: g.Vp, Vwbar: (p.mu - p.rho * wbar) / p.r,
                  wstar: g.w[im], Vmax: g.V[im] };
    sol.value = x => {
      if (x >= wbar) return sol.Vwbar - (x - wbar);
      const t = Math.max(x, p.R), i = Math.min(g.w.length - 2, Math.floor((t - p.R) / (wbar - p.R) * (g.w.length - 1)));
      const u = (t - g.w[i]) / (g.w[i + 1] - g.w[i]);
      return g.V[i] + u * (g.V[i + 1] - g.V[i]);
    };
    sol.coupon = p.mu - p.rho / p.lam * wbar;
    sol.creditLimit = (wbar - p.R) / p.lam;
    return sol;
  }

  /* ---------- sample paths (seeded) ---------- */
  function rng(seed) {                    // mulberry32 + Box-Muller
    let a = seed >>> 0, spare = null;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return () => { if (spare !== null) { const s = spare; spare = null; return s; }
      let x, y, q; do { x = 2 * u() - 1; y = 2 * u() - 1; q = x * x + y * y; } while (q >= 1 || q === 0);
      const f = Math.sqrt(-2 * Math.log(q) / q); spare = y * f; return x * f; };
  }

  function liqPaths(s, k0, T, dt, n, seed) {
    const z = rng(seed), steps = Math.round(T / dt), out = [];
    for (let j = 0; j < n; j++) {
      let k = Math.min(k0, s.k0), D = 0, dead = false; const ks = [k], Ds = [D];
      for (let i = 0; i < steps; i++) {
        if (!dead) {
          if (s.reflected) { k += s.mu * dt + s.sigma * Math.sqrt(dt) * z(); const ex = Math.max(k - s.k0, 0); k -= ex; D += ex; }
          else { const pay = k >= s.k0 ? s.dbar * dt : 0; k += s.mu * dt + s.sigma * Math.sqrt(dt) * z() - pay; D += pay; }
          if (k <= 0) { k = 0; dead = true; }
        }
        ks.push(k); Ds.push(D);
      }
      out.push({ k: ks, D: Ds });
    }
    return { t: Array.from({ length: steps + 1 }, (_, i) => i * dt), paths: out };
  }

  function dsPaths(s, w0, T, dt, n, seed) {
    const p = s.p, z = rng(seed), steps = Math.round(T / dt), out = [];
    for (let j = 0; j < n; j++) {
      let w = w0, D = 0, dead = false; const ws = [w], Ds = [D];
      for (let i = 0; i < steps; i++) {
        if (!dead) {
          w += p.rho * w * dt + p.lam * p.sigma * Math.sqrt(dt) * z();
          const pay = Math.max(w - s.wbar, 0); w -= pay; D += pay;
          if (w <= p.R) { w = p.R; dead = true; }
        }
        ws.push(w); Ds.push(D);
      }
      out.push({ w: ws, D: Ds });
    }
    return { t: Array.from({ length: steps + 1 }, (_, i) => i * dt), paths: out };
  }

  const api = { liqSolve, dsSolve, liqPaths, dsPaths };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.TopicA = api;
})(this);
