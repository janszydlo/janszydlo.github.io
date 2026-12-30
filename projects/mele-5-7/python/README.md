# Topic A simulation in Python (Mele, Section 5.7)

This is a port of the MATLAB files in `../matlab`, with the same models, parameters and output.

Setup, done once:  `pip install numpy scipy matplotlib`

- `python main_liquidity.py` covers 5.7.1, liquidity management and dividends (eq. 5.47 and 5.52). It runs in about 5 seconds.
- `python main_contracting.py` covers 5.7.2, DeMarzo-Sannikov, and replicates Figure 5.9. It runs in about 15 seconds.

Each main script has its parameters at the top. It prints the solution and the Monte Carlo checks, shows the figures, and saves them as PNG files in this folder. The PNG files here came from a test run with the default parameters, so you can drop them straight into slides.

`topic_a.py` holds the solvers and simulators: `liq_solve`, `liq_simulate`, `ds_solve` and `ds_simulate`.
