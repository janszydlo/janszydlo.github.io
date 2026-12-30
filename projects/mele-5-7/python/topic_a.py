"""Topic A (Mele, Section 5.7): solvers and simulators.

5.7.1  Liquidity management and optimal dividends (eq. 5.47, 5.52)
5.7.2  Continuous-time contracting, DeMarzo-Sannikov (eq. 5.63, Figure 5.9)

Python port of the MATLAB files in "Topic A MATLAB". Requires numpy, scipy.
"""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# 5.7.1  Liquidity management
# ---------------------------------------------------------------------------
@dataclass
class LiqSolution:
    mu: float
    sigma: float
    r: float
    dbar: float          # np.inf for the reflected (singular control) case
    a1: float            # roots of 0.5 s^2 x^2 + mu x - r = 0  (a1 < 0 < a2)
    a2: float
    b1: float            # negative root of the payout ODE (bounded case only)
    A: float             # V_I(k) = A (exp(a2 k) - exp(a1 k))
    B: float             # V_P(k) = B exp(b1 k) + dbar/r
    k0: float            # dividend threshold (free boundary)
    corner: bool = False

    @property
    def reflected(self):
        return np.isinf(self.dbar)

    def value(self, k):
        """Firm value V(k) and marginal value of cash V'(k)."""
        k = np.asarray(k, dtype=float)
        V = np.zeros_like(k)
        Vp = np.zeros_like(k)
        inn = k <= self.k0
        if not self.corner:
            V[inn] = self.A * (np.exp(self.a2 * k[inn]) - np.exp(self.a1 * k[inn]))
            Vp[inn] = self.A * (self.a2 * np.exp(self.a2 * k[inn]) - self.a1 * np.exp(self.a1 * k[inn]))
        out = ~inn
        if self.reflected:
            V[out] = k[out] - self.k0 + self.mu / self.r      # V(k0) = mu/r
            Vp[out] = 1.0
        else:
            V[out] = self.B * np.exp(self.b1 * k[out]) + self.dbar / self.r
            Vp[out] = self.B * self.b1 * np.exp(self.b1 * k[out])
        V[k < 0] = 0.0
        return V, Vp


def liq_solve(mu, sigma, r, dbar=np.inf):
    """Solve eq. (5.47) for the dividend threshold k0 and the value function.

    Inaction (k < k0):  0 = mu V' + 0.5 s^2 V'' - r V,  V(0) = 0
                        -> V_I = A (exp(a2 k) - exp(a1 k))
    Payout, bounded:    0 = 0.5 s^2 V'' + (mu - dbar) V' - r V + dbar
                        -> V_P = B exp(b1 k) + dbar/r
       value matching, smooth pasting and V'(k0) = 1 give A, B, k0.
    Reflected (dbar = inf): V'(k0) = 1 and V''(k0) = 0 give
       k0 = 2 ln(|a1|/a2) / (a2 - a1),  V(k) = k - k0 + mu/r above k0.
    """
    if mu <= 0:
        raise ValueError("the model needs mu > 0 for a positive threshold")
    s2 = sigma ** 2
    d1 = np.sqrt(mu ** 2 + 2 * r * s2)
    a1, a2 = (-mu - d1) / s2, (-mu + d1) / s2

    if np.isinf(dbar):
        k0 = 2 * np.log(abs(a1) / a2) / (a2 - a1)
        A = 1 / (a2 * np.exp(a2 * k0) - a1 * np.exp(a1 * k0))
        return LiqSolution(mu, sigma, r, dbar, a1, a2, np.nan, A, np.nan, k0)

    d2 = np.sqrt((mu - dbar) ** 2 + 2 * r * s2)
    b1 = (-(mu - dbar) - d2) / s2
    target = dbar / r + 1 / b1                  # V_P(k0), using V_P'(k0) = 1
    if target <= 0:                              # corner: pay at dbar from k = 0
        return LiqSolution(mu, sigma, r, dbar, a1, a2, b1, np.nan, -dbar / r, 0.0, True)
    if target >= 1 / a2:
        raise ValueError("no finite threshold for these parameters")
    # V_I(k)/V_I'(k) in a numerically stable form; it rises from 0 to 1/a2
    ratio = lambda k: (1 - np.exp((a1 - a2) * k)) / (a2 - a1 * np.exp((a1 - a2) * k))
    kmax = 1.0
    while ratio(kmax) < target:
        kmax *= 2
    k0 = brentq(lambda k: ratio(k) - target, 0.0, kmax, xtol=1e-12)
    A = 1 / (a2 * np.exp(a2 * k0) - a1 * np.exp(a1 * k0))
    B = np.exp(-b1 * k0) / b1
    return LiqSolution(mu, sigma, r, dbar, a1, a2, b1, A, B, k0)


def liq_simulate(sol, kinit, N=5000, T=150.0, dt=0.01, nplot=5, seed=1):
    """Monte Carlo paths of dk = mu dt + sigma dW - dD under the optimal policy.

    Bankruptcy at k = 0 uses a Brownian-bridge correction for crossings
    between grid points. Paths alive at T receive V(k_T). Returns a dict with
    time grid, plotted paths, cumulative dividends and the estimate of V(kinit).
    """
    rng = np.random.default_rng(seed)
    n = int(round(T / dt))
    k = np.full(N, float(kinit))
    alive = np.ones(N, bool)
    PV = np.zeros(N)
    tau = np.full(N, np.inf)
    if sol.reflected:                           # pay any excess over k0 at once
        ex = np.maximum(k - sol.k0, 0.0)
        PV += ex
        k -= ex
    t = np.arange(n + 1) * dt
    kpath = np.empty((n + 1, nplot)); kpath[0] = k[:nplot]
    Dpath = np.zeros((n + 1, nplot)); Dcum = np.zeros(N)
    for i in range(n):
        kprev = k.copy()
        dW = np.sqrt(dt) * rng.standard_normal(N)
        if sol.reflected:
            k = k + sol.mu * dt + sol.sigma * dW
            div = np.maximum(k - sol.k0, 0.0)  # local time at k0
            k = k - div
        else:
            div = sol.dbar * dt * (k >= sol.k0)
            k = k + sol.mu * dt + sol.sigma * dW - div
        div[~alive] = 0.0
        PV += np.exp(-sol.r * t[i]) * div
        Dcum += div
        pcross = np.exp(-2 * np.maximum(kprev, 0) * np.maximum(k, 0) / (sol.sigma ** 2 * dt))
        dead = alive & ((k <= 0) | (rng.random(N) < pcross))
        tau[dead] = t[i + 1]
        alive &= ~dead
        k[~alive] = 0.0
        kpath[i + 1] = k[:nplot]
        Dpath[i + 1] = Dcum[:nplot]
    PV[alive] += np.exp(-sol.r * T) * sol.value(k[alive])[0]
    return dict(t=t, k=kpath, D=Dpath, PV=PV, Vhat=PV.mean(),
                se=PV.std(ddof=1) / np.sqrt(N), default_share=np.isfinite(tau).mean())


# ---------------------------------------------------------------------------
# 5.7.2  Continuous-time contracting (DeMarzo-Sannikov)
# ---------------------------------------------------------------------------
@dataclass
class DSSolution:
    p: dict
    wbar: float          # payment threshold (free boundary)
    w: np.ndarray        # grid on [R, wbar]
    V: np.ndarray        # principal's value on the grid
    Vp: np.ndarray
    Vwbar: float
    Vmax: float
    wstar: float         # argmax of V

    def value(self, x):
        """Principal's value V(w); linear with slope -1 above wbar."""
        x = np.asarray(x, dtype=float)
        V = np.empty_like(x)
        inn = x <= self.wbar
        V[inn] = PchipInterpolator(self.w, self.V)(np.maximum(x[inn], self.p["R"]))
        V[~inn] = self.Vwbar - (x[~inn] - self.wbar)
        return V


def ds_solve(mu, sigma, lam, r, rho, R, L, ngrid=600):
    """Solve the principal's HJB (5.63) by shooting.

    r V = mu + rho w V' + 0.5 lam^2 sigma^2 V'' on [R, wbar],
    V(R) = L, V'(wbar) = -1, V''(wbar) = 0  =>  V(wbar) = (mu - rho wbar)/r.
    Guess wbar, integrate down to R, adjust until V(R) = L.
    """
    p = dict(mu=mu, sigma=sigma, lam=lam, r=r, rho=rho, R=R, L=L)
    c = 0.5 * lam ** 2 * sigma ** 2
    rhs = lambda w, y: [y[1], (r * y[0] - mu - rho * w * y[1]) / c]

    def integrate(wbar, t_eval=None):
        return solve_ivp(rhs, (wbar, R), [(mu - rho * wbar) / r, -1.0],
                         rtol=1e-10, atol=1e-10, t_eval=t_eval)

    miss = lambda wbar: integrate(wbar).y[0, -1] - L
    wtop = max(R + 1.0, mu / rho)
    grid = np.linspace(R + 1e-3 * (wtop - R), wtop, 50)
    m = np.array([miss(x) for x in grid])
    idx = np.where(np.sign(m[:-1]) != np.sign(m[1:]))[0]
    if idx.size == 0:
        raise ValueError("no free boundary found; check the parameters")
    wbar = brentq(miss, grid[idx[0]], grid[idx[0] + 1], xtol=1e-10)
    sol = integrate(wbar, t_eval=np.linspace(wbar, R, ngrid))
    w, V, Vp = sol.t[::-1], sol.y[0, ::-1], sol.y[1, ::-1]
    i = int(np.argmax(V))
    return DSSolution(p, wbar, w, V, Vp, (mu - rho * wbar) / r, V[i], w[i])


def ds_simulate(sol, w0, N=5000, T=100.0, dt=0.01, nplot=5, seed=1):
    """Monte Carlo of the optimal contract: dw = rho w dt - dD + lam sigma dW.

    Pay the excess over wbar, terminate at R (Brownian-bridge correction).
    Returns estimates of the principal's value V(w0) and of the agent's value
    (which should equal w0: promise keeping).
    """
    p = sol.p
    rng = np.random.default_rng(seed)
    n = int(round(T / dt))
    w = np.full(N, float(w0))
    alive = np.ones(N, bool)
    PVp = np.zeros(N); PVa = np.zeros(N); tau = np.full(N, np.inf)
    t = np.arange(n + 1) * dt
    wpath = np.empty((n + 1, nplot)); wpath[0] = w[:nplot]
    Dpath = np.zeros((n + 1, nplot)); Dcum = np.zeros(N)
    s_w2 = (p["lam"] * p["sigma"]) ** 2 * dt
    for i in range(n):
        wprev = w.copy()
        dW = np.sqrt(dt) * rng.standard_normal(N)
        dY = p["mu"] * dt + p["sigma"] * dW
        w = w + p["rho"] * w * dt + p["lam"] * p["sigma"] * dW
        pay = np.maximum(w - sol.wbar, 0.0)
        w = w - pay
        dY[~alive] = 0.0; pay[~alive] = 0.0
        PVp += np.exp(-p["r"] * t[i]) * (dY - pay)
        PVa += np.exp(-p["rho"] * t[i]) * pay
        Dcum += pay
        pcross = np.exp(-2 * np.maximum(wprev - p["R"], 0) * np.maximum(w - p["R"], 0) / s_w2)
        ended = alive & ((w <= p["R"]) | (rng.random(N) < pcross))
        tau[ended] = t[i + 1]
        PVp[ended] += np.exp(-p["r"] * t[i + 1]) * p["L"]
        PVa[ended] += np.exp(-p["rho"] * t[i + 1]) * p["R"]
        alive &= ~ended
        w[~alive] = p["R"]
        wpath[i + 1] = w[:nplot]
        Dpath[i + 1] = Dcum[:nplot]
    PVp[alive] += np.exp(-p["r"] * T) * sol.value(w[alive])
    PVa[alive] += np.exp(-p["rho"] * T) * w[alive]
    return dict(t=t, w=wpath, D=Dpath, tau=tau,
                Vhat=PVp.mean(), Vse=PVp.std(ddof=1) / np.sqrt(N),
                What=PVa.mean(), Wse=PVa.std(ddof=1) / np.sqrt(N),
                terminated_share=np.isfinite(tau).mean())
