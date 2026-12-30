"""Topic A, part 2: continuous-time contracting (Mele 5.7.2, DeMarzo-Sannikov).

Solves the HJB (5.63) by shooting, replicates Figure 5.9, simulates the
optimal contract, checks V(w0) and w0 by Monte Carlo, and shows comparative
statics of the payment threshold. Figures are shown and saved as PNG files.
Run:  python main_contracting.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from topic_a import ds_solve, ds_simulate

HERE = Path(__file__).resolve().parent

# ---------------- parameters (Figure 5.9) ------------------------------------
P = dict(mu=10.0, sigma=5.0, lam=0.8, r=0.10, rho=0.15, R=0.0, L=25.0)
w0 = None                       # initial promise; None uses w* = argmax V(w)
N, T, dt, nplot = 5000, 100.0, 0.01, 5

# ---------------- solve ------------------------------------------------------
sol = ds_solve(**P)
print(f"Free boundary wbar = {sol.wbar:.4f}, V(wbar) = {sol.Vwbar:.4f}")
print(f"Max principal value {sol.Vmax:.4f} at w* = {sol.wstar:.4f};  V(R) = {sol.V[0]:.4f} (= L)")
if w0 is None:
    w0 = sol.wstar

# ---------------- figure 1: Figure 5.9 ---------------------------------------
mu, r, rho = P["mu"], P["r"], P["rho"]
wg = np.linspace(0, 90, 500)
wr = wg[wg >= sol.wbar]
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(sol.w, sol.V, "b-", lw=2, label="$V(w)$, no payments")
ax.plot(wr, sol.value(wr), "b--", lw=1.2, label=r"$V(w) = V(w^\circ) - (w - w^\circ)$")
ax.plot(wg, mu / r - (rho / r) * wg, "k-", lw=0.8, label=r"$\mu/r - (\rho/r)\,w$")
ax.plot(wg, mu / r - wg, "k:", lw=1.2, label=r"First best $\mu/r - w$")
ax.axvline(sol.wbar, color="k", ls="--", lw=1, label=r"$w^\circ$")
ax.set(xlim=(0, 90), ylim=(0, 100), xlabel="Agent payoff, $w$", ylabel="Principal payoff, $V(w)$",
       title=rf"Figure 5.9: $w^\circ = {sol.wbar:.2f}$")
ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(HERE / "ds_figure_5_9.png", dpi=150)

# ---------------- figure 2: simulation ---------------------------------------
sim = ds_simulate(sol, w0, N, T, dt, nplot, seed=1)
print(f"\nMonte Carlo check at w0 = {w0:.3f} (N = {N}, dt = {dt:g}):")
print(f"  principal: V(w0) = {sol.value([w0])[0]:.3f}, simulated = {sim['Vhat']:.3f} (s.e. {sim['Vse']:.3f})")
print(f"  agent:     w0 = {w0:.3f}, simulated = {sim['What']:.3f} (s.e. {sim['Wse']:.3f})")
print(f"  contracts terminated by T: {100*sim['terminated_share']:.1f}%")

tmax = 30; it = sim["t"] <= tmax
fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
ax[0].plot(sim["t"][it], sim["w"][it], lw=1)
ax[0].axhline(sol.wbar, color="k", ls="--"); ax[0].axhline(P["R"], color="k")
ax[0].set(ylabel="$w_t$", title=r"Agent continuation utility: pay at $w^\circ$, terminate at $R$")
ax[1].plot(sim["t"][it], sim["D"][it], lw=1)
ax[1].set(xlabel="Time", ylabel="$D_t$", title="Cumulative payments to the agent")
fig.tight_layout(); fig.savefig(HERE / "ds_paths.png", dpi=150)

# ---------------- figure 3: comparative statics ------------------------------
lams = np.linspace(0.3, 1, 8); sigs = np.linspace(2, 8, 8)
wl = [ds_solve(**{**P, "lam": x}).wbar for x in lams]
ws = [ds_solve(**{**P, "sigma": x}).wbar for x in sigs]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(lams, wl, "b-o", lw=1.5); ax[0].set(xlabel=r"$\lambda$", ylabel=r"$w^\circ$", title="Threshold vs agency problem")
ax[1].plot(sigs, ws, "b-o", lw=1.5); ax[1].set(xlabel=r"$\sigma$", ylabel=r"$w^\circ$", title="Threshold vs volatility")
fig.tight_layout(); fig.savefig(HERE / "ds_statics.png", dpi=150)

plt.show()
