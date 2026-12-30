# Topic A simulation (Mele, Section 5.7)

Run the two main scripts in MATLAB from this folder. Each one has its parameters at the top.

- `main_liquidity.m` covers 5.7.1, liquidity management and dividends. It solves eq. (5.47) for a bounded dividend rate and for the reflected case. It plots V(k) against NPV(k) and the marginal value of cash, simulates cash-reserve paths, checks V(k) by Monte Carlo, and shows how the threshold k° depends on sigma and mu.
- `main_contracting.m` covers 5.7.2, DeMarzo-Sannikov. It solves eq. (5.63) by shooting and replicates Figure 5.9 (w° ≈ 21.85, V(w°) ≈ 67.23). It simulates the agent's continuation utility, checks V(w0) and w0 by Monte Carlo, and shows how w° depends on lambda and sigma.

Helper functions: `liq_solve`, `liq_value`, `liq_simulate`, `ds_solve`, `ds_simulate`, `set_seed`.

The simulations use a Brownian-bridge correction for hitting 0 (or R) between time steps. Without it, a dt = 0.01 grid overstates value by several standard errors.
