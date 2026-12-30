"""Topic A, part 1: liquidity management and dividends (Mele 5.7.1).

Solves eq. (5.47) for a bounded dividend rate and for the reflected case,
plots V(k) against the frictionless NPV, simulates cash reserves, checks the
analytical value by Monte Carlo and shows comparative statics of k0.
Figures are shown and saved as PNG files next to this script.
Run:  python main_liquidity.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from topic_a import liq_solve, liq_simulate

HERE = Path(__file__).resolve().parent

# ---------------- parameters (the book gives none for this model) ----------
mu, sigma, r = 1.0, 2.0, 0.05
dbar = 3.0                      # maximum dividend rate, bounded case (eq. 5.43)
kinit, N, T, dt, nplot = 2.0, 5000, 150.0, 0.01, 5

# ---------------- solve ------------------------------------------------------
solR = liq_solve(mu, sigma, r, np.inf)
solB = liq_solve(mu, sigma, r, dbar)
print(f"Roots: alpha1 = {solR.a1:.4f}, alpha2 = {solR.a2:.4f}")
print(f"Reflected case:  k0 = {solR.k0:.4f}, V(k0) = {solR.value([solR.k0])[0][0]:.4f} (= mu/r = {mu/r:.4f})")
print(f"Bounded dbar={dbar:g}:  k0 = {solB.k0:.4f}, V(k0) = {solB.value([solB.k0])[0][0]:.4f}, "
      f"A_I = {solB.A:.4f}, A_P = {solB.B:.4f}, beta1 = {solB.b1:.4f}")

# ---------------- figure 1: value of the firm --------------------------------
k = np.linspace(0, 1.6 * solR.k0, 400)
VR, VpR = solR.value(k)
VB, VpB = solB.value(k)
NPV = k + mu / r
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(k, NPV, "k:", lw=1.2, label=r"NPV$(k) = k + \mu/r$ (no friction)")
ax[0].plot(k, VR, "b-", lw=1.8, label=r"$V(k)$, reflected ($\bar d=\infty$)")
ax[0].plot(k, VB, "r--", lw=1.5, label=rf"$V(k)$, bounded ($\bar d={dbar:g}$)")
ax[0].axvline(solR.k0, color="b", ls=":"); ax[0].axvline(solB.k0, color="r", ls=":")
ax[0].set(xlabel="Cash reserves $k$", ylabel="Value", ylim=(0, NPV.max()),
          title="Value of the firm, eq. (5.48)-(5.52)")
ax[0].legend(loc="lower right")
ax[1].plot(k, VpR, "b-", lw=1.8, label="reflected")
ax[1].plot(k, VpB, "r--", lw=1.5, label="bounded")
ax[1].axhline(1, color="k", ls=":")
ax[1].set(xlabel="Cash reserves $k$", ylabel="$V'(k)$",
          title="Marginal value of cash: pay when $V'(k) = 1$")
ax[1].legend()
fig.tight_layout(); fig.savefig(HERE / "liq_value.png", dpi=150)

# ---------------- figure 2: simulation ---------------------------------------
simR = liq_simulate(solR, kinit, N, T, dt, nplot, seed=1)
simB = liq_simulate(solB, kinit, N, T, dt, nplot, seed=1)
print(f"\nMonte Carlo check at k = {kinit:g} (N = {N}, dt = {dt:g}):")
for name, s, sim in (("reflected", solR, simR), ("bounded  ", solB, simB)):
    print(f"  {name}: analytical V = {s.value([kinit])[0][0]:.3f}, simulated = {sim['Vhat']:.3f} "
          f"(s.e. {sim['se']:.3f}), bankrupt by T: {100*sim['default_share']:.1f}%")

tmax = 40; it = simR["t"] <= tmax
fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
ax[0].plot(simR["t"][it], simR["k"][it], lw=1)
ax[0].axhline(solR.k0, color="k", ls="--")
ax[0].set(ylabel="$k_t$", title=r"Cash reserves: reflected at $k^\circ$, absorbed at 0")
ax[1].plot(simR["t"][it], simR["D"][it], lw=1)
ax[1].set(xlabel="Time", ylabel="$D_t$", title=r"Cumulative dividends (local time of $k$ at $k^\circ$)")
fig.tight_layout(); fig.savefig(HERE / "liq_paths.png", dpi=150)

# ---------------- figure 3: comparative statics ------------------------------
sig = np.linspace(0.5, 4, 40); mus = np.linspace(0.25, 2, 40)
k0s = [liq_solve(mu, s, r).k0 for s in sig]
k0m = [liq_solve(m, sigma, r).k0 for m in mus]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(sig, k0s, "b-", lw=1.8); ax[0].set(xlabel=r"$\sigma$", ylabel=r"$k^\circ$", title="Threshold vs volatility")
ax[1].plot(mus, k0m, "b-", lw=1.8); ax[1].set(xlabel=r"$\mu$", ylabel=r"$k^\circ$", title="Threshold vs drift")
fig.tight_layout(); fig.savefig(HERE / "liq_statics.png", dpi=150)

plt.show()
