"""Figures for the Topic B slides (vector PDF). Run: python make_figures.py
Uses ../python/glosten_milgrom.py."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from glosten_milgrom import quotes, half_spreads, spread, simulate

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 13,
                     "legend.frameon": False, "legend.fontsize": 11, "lines.linewidth": 2})
NAVY, RED, GREEN, GREY = "#1F3A68", "#B03A2E", "#2E7D32", "#7F7F7F"
OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)
pi, dl, dh = 0.3, 90.0, 110.0
al = np.linspace(0.001, 0.999, 400)

# 1. quotes and half-spreads against the belief alpha
b, a, f = quotes(al, pi, dl, dh)
sb, sa = half_spreads(al, pi)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
ax[0].plot(al, a, color=RED, label=r"ask $a_t$")
ax[0].plot(al, f, color=GREY, ls=":", label=r"fair value $p_{t-1}$")
ax[0].plot(al, b, color=NAVY, label=r"bid $b_t$")
ax[0].set(xlabel=r"Belief $\alpha_{t-1}=\Pr(d=d_h)$", ylabel="Price", title=rf"Quotes ($\pi={pi}$)")
ax[0].legend(loc="upper left")
ax[1].plot(al, sa, color=RED, label=r"ask side $s^a_t$")
ax[1].plot(al, -sb, color=NAVY, label=r"bid side $-s^b_t$")
ax[1].axvline(0.5, color=GREY, lw=1, ls=":")
ax[1].set(xlabel=r"Belief $\alpha_{t-1}$", ylabel=r"Half-spread / $(d_h-d_l)$", title="Asymmetric half-spreads")
ax[1].legend(loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "gm_quotes.pdf")

# 2. spread against alpha for several pi
fig, ax = plt.subplots(figsize=(6.6, 3.9))
for p_, c in zip([0.1, 0.3, 0.5, 0.8], [GREY, NAVY, RED, GREEN]):
    ax.plot(al, spread(al, p_, dl, dh), color=c, label=rf"$\pi={p_}$")
ax.set(xlabel=r"Belief $\alpha_{t-1}$", ylabel=r"Spread $a_t-b_t$", title=r"Spread: peaks at $\alpha=1/2$ with $\pi(d_h-d_l)$")
ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "gm_spread.pdf")

# 3. one simulated trading session for each true value
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for k, high in enumerate([True, False]):
    s = simulate(60, pi, 0.5, dl, dh, high=high, n_paths=1, seed=4 + k)
    t = np.arange(1, 61)
    ax[k].fill_between(t, s["bid"][0], s["ask"][0], step="mid", color=NAVY, alpha=0.15, lw=0)
    ax[k].step(t, s["ask"][0], where="mid", color=RED, lw=1.2, label="ask")
    ax[k].step(t, s["bid"][0], where="mid", color=NAVY, lw=1.2, label="bid")
    buy = s["order"][0] == 1
    ax[k].plot(t[buy], s["price"][0][buy], "^", color=RED, ms=4.5, label="buy")
    ax[k].plot(t[~buy], s["price"][0][~buy], "v", color=NAVY, ms=4.5, label="sell")
    ax[k].axhline(s["d"], color="k", lw=1, ls="--")
    ax[k].set(xlabel="Order number $t$", title=rf"True value $d={s['d']:.0f}$")
ax[0].set_ylabel("Price"); ax[0].legend(loc="lower right", ncol=2)
fig.tight_layout(); fig.savefig(OUT / "gm_paths.pdf")

# 4. average learning and spread over many sessions
T, N = 80, 4000
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
for p_, c in zip([0.1, 0.3, 0.5], [GREY, NAVY, RED]):
    s = simulate(T, p_, 0.5, dl, dh, high=True, n_paths=N, seed=10)
    ax[0].plot(np.arange(T + 1), s["alpha"].mean(0), color=c, label=rf"$\pi={p_}$")
    ax[1].plot(np.arange(1, T + 1), s["spread"].mean(0), color=c, label=rf"$\pi={p_}$")
ax[0].set(xlabel="Order number $t$", ylabel=r"Mean $\alpha_t$", ylim=(0.45, 1.01), title=r"Learning when $d=d_h$")
ax[1].set(xlabel="Order number $t$", ylabel="Mean spread", title="The spread narrows as dealers learn")
ax[0].legend(loc="lower right"); ax[1].legend(loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "gm_learning.pdf")

# numbers quoted in the slides
s1 = simulate(200, pi, 0.5, dl, dh, True, 20000, 1); s0 = simulate(200, pi, 0.5, dl, dh, False, 20000, 2)
from glosten_milgrom import trader_pnl
p1, p0 = trader_pnl(s1), trader_pnl(s0)
print({k: round((p1[k] + p0[k]) / 2, 4) for k in p1})
first = lambda s: np.argmax(s["alpha"] >= 0.95, axis=1)
print("median orders to alpha>=0.95 (pi=0.3):", np.median(first(s1)))
