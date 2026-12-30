# Glosten–Milgrom dealers' market in Python (Mele, Sections 10.7.1–10.7.2)

Setup, done once: `pip install numpy matplotlib`

- `glosten_milgrom.py` has the Bayesian updating, the quotes and half-spreads (eqs. 10.55–10.65), the simulation of trading sessions (eq. 10.62) and the profit of each trader type.
- `main_glosten_milgrom.py` prints the quotes at the prior and checks the martingale and zero-profit properties. It saves three figures (the PNG files here).
