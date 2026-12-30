"""Figures for the Topic A slides (vector PDF). Run from this folder:
python make_figures.py   (uses ../python/topic_a.py)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from topic_a import liq_solve, liq_simulate, ds_solve, ds_simulate

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 13,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 13,
    "legend.frameon": False, "legend.fontsize": 11, "lines.linewidth": 2,
})
NAVY, RED, GREY = "#1F3A68", "#B03A2E", "#7F7F7F"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
pal = ["#1F3A68", "#B03A2E", "#2E7D32", "#C77C02", "#6A1B9A"]

# ---------------- Part I: liquidity management -------------------------------
mu, sigma, r, dbar = 1.0, 2.0, 0.05, 3.0
sR = liq_solve(mu, sigma, r, np.inf)
sB = liq_solve(mu, sigma, r, dbar)
k = np.linspace(0, 1.6 * sR.k0, 400)
VR, VpR = sR.value(k); VB, VpB = sB.value(k)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
ax[0].plot(k, k + mu / r, ":", color=GREY, label=r"NPV$(k)=k+\mu/r$")
ax[0].plot(k, VR, color=NAVY, label=r"$V(k)$, reflected ($\bar d=\infty$)")
ax[0].plot(k, VB, "--", color=RED, label=rf"$V(k)$, bounded ($\bar d={dbar:g}$)")
ax[0].axvline(sR.k0, color=NAVY, lw=1, ls=":")
ax[0].annotate(rf"$k^\circ={sR.k0:.2f}$", (sR.k0, 3), xytext=(6, 0), textcoords="offset points", color=NAVY)
ax[0].set(xlabel="Cash reserves $k$", ylabel="Value", ylim=(0, 35), title="Value of the firm")
ax[0].legend(loc="lower right")
ax[1].plot(k, VpR, color=NAVY, label="reflected")
ax[1].plot(k, VpB, "--", color=RED, label="bounded")
ax[1].axhline(1, color=GREY, lw=1, ls=":")
ax[1].axvline(sR.k0, color=NAVY, lw=1, ls=":")
ax[1].set(xlabel="Cash reserves $k$", ylabel=r"$V'(k)$", title=r"Marginal value of cash")
ax[1].legend(loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "liq_value.pdf")

sim = liq_simulate(sR, 2.0, N=2000, T=40, dt=0.01, nplot=4, seed=3)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for j in range(4):
    ax[0].plot(sim["t"], sim["k"][:, j], lw=0.9, color=pal[j])
    ax[1].plot(sim["t"], sim["D"][:, j], lw=1.2, color=pal[j])
ax[0].axhline(sR.k0, color="k", lw=1, ls="--")
ax[0].text(40, sR.k0 + 0.3, r"$k^\circ$", ha="right")
ax[0].set(xlabel="Time", ylabel="$k_t$", title=r"Cash: reflected at $k^\circ$, absorbed at 0")
ax[1].set(xlabel="Time", ylabel="$D_t$", title=r"Cumulative dividends (local time)")
fig.tight_layout(); fig.savefig(OUT / "liq_paths.pdf")

sig = np.linspace(0.5, 4, 60); mus = np.linspace(0.25, 2, 60)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(sig, [liq_solve(mu, s, r).k0 for s in sig], color=NAVY)
ax[0].set(xlabel=r"$\sigma$", ylabel=r"$k^\circ$", title="Threshold vs volatility")
ax[1].plot(mus, [liq_solve(m, sigma, r).k0 for m in mus], color=NAVY)
ax[1].set(xlabel=r"$\mu$", ylabel=r"$k^\circ$", title="Threshold vs drift")
fig.tight_layout(); fig.savefig(OUT / "liq_statics.pdf")

# ---------------- Part II: contracting ----------------------------------------
P = dict(mu=10.0, sigma=5.0, lam=0.8, r=0.10, rho=0.15, R=0.0, L=25.0)
ds = ds_solve(**P)
wg = np.linspace(0, 90, 600); wr = wg[wg >= ds.wbar]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot(ds.w, ds.V, color=NAVY, lw=2.4, label=r"$V(w)$, no payments")
ax.plot(wr, ds.value(wr), "--", color=NAVY, lw=1.5, label=r"$V(w^\circ)-(w-w^\circ)$")
ax.plot(wg, P["mu"]/P["r"] - P["rho"]/P["r"]*wg, color="k", lw=0.9, label=r"$\mu/r-(\rho/r)\,w$")
ax.plot(wg, P["mu"]/P["r"] - wg, ":", color=GREY, lw=1.6, label=r"First best $\mu/r-w$")
ax.axvline(ds.wbar, color="k", lw=0.8, ls="--")
ax.plot([ds.wstar], [ds.Vmax], "o", color=RED, ms=5)
ax.annotate(rf"$w^*={ds.wstar:.1f}$", (ds.wstar, ds.Vmax), xytext=(-10, 10), textcoords="offset points", color=RED, ha="center")
ax.annotate(rf"$w^\circ={ds.wbar:.2f}$", (ds.wbar, 4), xytext=(5, 0), textcoords="offset points")
ax.set(xlim=(0, 90), ylim=(0, 100), xlabel="Agent payoff $w$", ylabel="Principal payoff $V(w)$")
ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "ds_figure_5_9.pdf")

sim = ds_simulate(ds, ds.wstar, N=2000, T=30, dt=0.01, nplot=4, seed=5)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for j in range(4):
    ax[0].plot(sim["t"], sim["w"][:, j], lw=0.9, color=pal[j])
    ax[1].plot(sim["t"], sim["D"][:, j], lw=1.2, color=pal[j])
ax[0].axhline(ds.wbar, color="k", lw=1, ls="--"); ax[0].axhline(P["R"], color="k", lw=1)
ax[0].text(30, ds.wbar + 0.6, r"$w^\circ$", ha="right")
ax[0].set(xlabel="Time", ylabel="$w_t$", title=r"Promise: paid at $w^\circ$, terminated at $R$")
ax[1].set(xlabel="Time", ylabel="$D_t$", title="Cumulative payments to the agent")
fig.tight_layout(); fig.savefig(OUT / "ds_paths.pdf")

lams = np.linspace(0.3, 1, 8); sigs = np.linspace(2, 8, 8)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(lams, [ds_solve(**{**P, "lam": x}).wbar for x in lams], "-o", color=NAVY, ms=4)
ax[0].set(xlabel=r"$\lambda$", ylabel=r"$w^\circ$", title="Threshold vs agency problem")
ax[1].plot(sigs, [ds_solve(**{**P, "sigma": x}).wbar for x in sigs], "-o", color=NAVY, ms=4)
ax[1].set(xlabel=r"$\sigma$", ylabel=r"$w^\circ$", title="Threshold vs volatility")
fig.tight_layout(); fig.savefig(OUT / "ds_statics.pdf")

print(f"k0 = {sR.k0:.4f} (bounded {sB.k0:.4f}); wbar = {ds.wbar:.4f}, V(wbar) = {ds.Vwbar:.4f}, "
      f"w* = {ds.wstar:.4f}, Vmax = {ds.Vmax:.4f}, coupon = {P['mu']-P['rho']/P['lam']*ds.wbar:.4f}, "
      f"credit limit = {(ds.wbar-P['R'])/P['lam']:.4f}")
