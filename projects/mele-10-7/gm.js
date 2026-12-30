/* Glosten-Milgrom dealers' market (Mele, Financial Economics, 10.7.1-10.7.2).
   Mirrors glosten_milgrom.py in projects/mele-10-7/python. */
(function (root) {
  "use strict";
  const pSell = (a, pi) => 0.5 * (1 - pi) + (1 - a) * pi;          // (10.58)
  const pBuy = (a, pi) => 0.5 * (1 - pi) + a * pi;
  const aSell = (a, pi) => 0.5 * (1 - pi) * a / pSell(a, pi);       // (10.59)
  const aBuy = (a, pi) => 0.5 * (1 + pi) * a / pBuy(a, pi);         // (10.61)

  function quotes(a, pi, dl, dh) {                                   // (10.55), (10.60), (10.63)-(10.65)
    const as = aSell(a, pi), ab = aBuy(a, pi);
    return { bid: as * dh + (1 - as) * dl, ask: ab * dh + (1 - ab) * dl, fair: a * dh + (1 - a) * dl,
             sb: as - a, sa: ab - a, pBuy: pBuy(a, pi), aS: as, aB: ab };
  }

  function rng(seed) {                                               // mulberry32
    let s = seed >>> 0;
    return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  // One session of T orders; high = true if d = dh.
  function session(T, pi, a0, dl, dh, high, u) {
    const alpha = [a0], bid = [], ask = [], order = [], informed = [];
    let a = a0;
    for (let t = 0; t < T; t++) {
      const q = quotes(a, pi, dl, dh);
      bid.push(q.bid); ask.push(q.ask);
      const inf = u() < pi, buy = inf ? high : u() < 0.5;
      order.push(buy ? 1 : -1); informed.push(inf);
      a = buy ? q.aB : q.aS; alpha.push(a);
    }
    return { alpha, bid, ask, order, informed, d: high ? dh : dl };
  }

  // Averages over N sessions: mean belief and spread by order, median orders to
  // reach 95% confidence in the truth, and profit per trade by trader type.
  function averages(T, pi, a0, dl, dh, high, N, seed) {
    const u = rng(seed), mA = new Array(T + 1).fill(0), mS = new Array(T).fill(0), hits = [];
    let gI = 0, nI = 0, gL = 0, nL = 0;
    for (let n = 0; n < N; n++) {
      const s = session(T, pi, a0, dl, dh, high, u);
      let hit = T + 1;
      for (let t = 0; t <= T; t++) {
        mA[t] += s.alpha[t] / N;
        if (hit > T && (high ? s.alpha[t] >= 0.95 : s.alpha[t] <= 0.05)) hit = t;
      }
      for (let t = 0; t < T; t++) {
        mS[t] += (s.ask[t] - s.bid[t]) / N;
        const g = s.order[t] * (s.d - (s.order[t] === 1 ? s.ask[t] : s.bid[t]));
        if (s.informed[t]) { gI += g; nI++; } else { gL += g; nL++; }
      }
      hits.push(hit);
    }
    hits.sort((x, y) => x - y);
    return { meanAlpha: mA, meanSpread: mS, medianHit: hits[Math.floor(N / 2)],
             informedGain: nI ? gI / nI : 0, liquidityGain: nL ? gL / nL : 0 };
  }

  const api = { quotes, session, averages, rng };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.GM = api;
})(this);
