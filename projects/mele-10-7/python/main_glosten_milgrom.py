"""Topic B: Glosten-Milgrom dealers' market (Mele 10.7.1-10.7.2).

Prints the quotes and spreads at the prior, checks the zero-profit and
martingale properties by simulation, and saves four figures next to this file.
Run:  python main_glosten_milgrom.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from glosten_milgrom import (quotes, half_spreads, spread, prob_buy, prob_sell,
                             alpha_after_buy, alpha_after_sell, simulate, trader_pnl)

HERE = Path(__file__).resolve().parent

# ---------------- parameters ----------------
pi = 0.3            # probability that an order is informed
alpha0 = 0.5        # prior probability that d = d_h
dl, dh = 90.0, 110.0
T, N = 80, 4000     # orders per session, sessions for averages

# ---------------- quotes at the prior ----------------
b, a, f = quotes(alpha0, pi, dl, dh)
sb, sa = half_spreads(alpha0, pi)
print(f"Prior alpha = {alpha0}: bid = {b:.3f}, ask = {a:.3f}, fair value = {f:.3f}, spread = {a-b:.3f}")
print(f"Half-spreads per unit of d_h - d_l: s^b = {sb:.4f}, s^a = {sa:.4f}")
print(f"Spread at alpha = 1/2 equals pi (d_h - d_l) = {pi*(dh-dl):.3f}")
mart = prob_buy(alpha0, pi) * alpha_after_buy(alpha0, pi) + prob_sell(alpha0, pi) * alpha_after_sell(alpha0, pi)
print(f"Martingale check: E[alpha_t | alpha_(t-1) = {alpha0}] = {mart:.6f}")

# ---------------- simulation checks ----------------
sH = simulate(200, pi, alpha0, dl, dh, high=True, n_paths=N, seed=1)
sL = simulate(200, pi, alpha0, dl, dh, high=False, n_paths=N, seed=2)
pH, pL = trader_pnl(sH), trader_pnl(sL)
w = alpha0
print("\nAverage profit per trade (weighted by the prior over d):")
for k in pH:
    print(f"  {k:9s}: {w*pH[k] + (1-w)*pL[k]: .4f}")
hit = np.argmax(sH["alpha"] >= 0.95, axis=1)
print(f"Median number of orders until alpha >= 0.95 when d = d_h: {np.median(hit):.0f}")

# ---------------- figures ----------------
al = np.linspace(0.001, 0.999, 400)
bb, aa, ff = quotes(al, pi, dl, dh)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(al, aa, "r", label="ask"); ax[0].plot(al, ff, "k:", label="fair value"); ax[0].plot(al, bb, "b", label="bid")
ax[0].set(xlabel="belief alpha", ylabel="price", title=f"Quotes (pi = {pi})"); ax[0].legend()
for p_ in [0.1, 0.3, 0.5, 0.8]:
    ax[1].plot(al, spread(al, p_, dl, dh), label=f"pi = {p_}")
ax[1].set(xlabel="belief alpha", ylabel="spread", title="Spread against the belief"); ax[1].legend()
fig.tight_layout(); fig.savefig(HERE / "gm_quotes.png", dpi=150)

fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for k, high in enumerate([True, False]):
    s = simulate(60, pi, alpha0, dl, dh, high=high, n_paths=1, seed=4 + k); t = np.arange(1, 61)
    ax[k].step(t, s["ask"][0], "r", where="mid", label="ask"); ax[k].step(t, s["bid"][0], "b", where="mid", label="bid")
    ax[k].axhline(s["d"], color="k", ls="--"); ax[k].set(xlabel="order", title=f"true value d = {s['d']:.0f}")
ax[0].set_ylabel("price"); ax[0].legend()
fig.tight_layout(); fig.savefig(HERE / "gm_paths.png", dpi=150)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for p_ in [0.1, 0.3, 0.5]:
    s = simulate(T, p_, alpha0, dl, dh, high=True, n_paths=N, seed=10)
    ax[0].plot(s["alpha"].mean(0), label=f"pi = {p_}"); ax[1].plot(np.arange(1, T + 1), s["spread"].mean(0), label=f"pi = {p_}")
ax[0].set(xlabel="order", ylabel="mean alpha", title="Learning when d = d_h"); ax[0].legend()
ax[1].set(xlabel="order", ylabel="mean spread", title="Spread over time"); ax[1].legend()
fig.tight_layout(); fig.savefig(HERE / "gm_learning.png", dpi=150)
plt.show()
