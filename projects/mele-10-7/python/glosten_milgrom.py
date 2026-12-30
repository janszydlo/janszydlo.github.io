"""Glosten-Milgrom (1985) dealers' market with asymmetric information.

Mele, Financial Economics, Sections 10.7.1-10.7.2.

Asset payoff d is d_h with probability alpha, d_l otherwise. Each period one
market order arrives: with probability pi it comes from an informed trader
(buys if d = d_h, sells if d = d_l); with probability 1 - pi from a liquidity
trader who buys or sells with probability 1/2. Competitive, risk-neutral
dealers post regret-free quotes before seeing the order (zero interest rate).
"""
import numpy as np


# ---------------------------------------------------------------------------
# Bayesian updating and quotes, eqs. (10.55)-(10.65)
# ---------------------------------------------------------------------------
def prob_sell(alpha, pi):
    """Pr(sell | F_{t-1}), eq. (10.58)."""
    return 0.5 * (1 - pi) + (1 - alpha) * pi


def prob_buy(alpha, pi):
    """Pr(buy | F_{t-1})."""
    return 0.5 * (1 - pi) + alpha * pi


def alpha_after_sell(alpha, pi):
    """Pr(d = d_h | F_{t-1}, sell), eq. (10.59)."""
    return 0.5 * (1 - pi) * alpha / prob_sell(alpha, pi)


def alpha_after_buy(alpha, pi):
    """Pr(d = d_h | F_{t-1}, buy), eq. (10.61)."""
    return 0.5 * (1 + pi) * alpha / prob_buy(alpha, pi)


def quotes(alpha, pi, dl, dh):
    """Bid, ask and fair value posted at t given alpha_{t-1}: eqs. (10.55), (10.60), (10.63)."""
    bid = alpha_after_sell(alpha, pi) * dh + (1 - alpha_after_sell(alpha, pi)) * dl
    ask = alpha_after_buy(alpha, pi) * dh + (1 - alpha_after_buy(alpha, pi)) * dl
    fair = alpha * dh + (1 - alpha) * dl
    return bid, ask, fair


def half_spreads(alpha, pi):
    """s^b < 0 and s^a > 0 in eqs. (10.64)-(10.65), per unit of d_h - d_l."""
    sb = -(1 - alpha) * alpha * pi / prob_sell(alpha, pi)
    sa = (1 - alpha) * alpha * pi / prob_buy(alpha, pi)
    return sb, sa


def spread(alpha, pi, dl, dh):
    """Bid-ask spread a_t - b_t = (s^a - s^b)(d_h - d_l)."""
    sb, sa = half_spreads(alpha, pi)
    return (sa - sb) * (dh - dl)


# ---------------------------------------------------------------------------
# Simulation, eq. (10.62) and footnote 6
# ---------------------------------------------------------------------------
def simulate(T, pi, alpha0, dl, dh, high=True, n_paths=1, seed=1):
    """Simulate n_paths sequences of T orders given the true payoff.

    Returns a dict of arrays with shape (n_paths, T+1) for alpha, and
    (n_paths, T) for bid, ask, spread, the order sign (+1 buy, -1 sell),
    whether the order was informed, and the transaction price.
    """
    rng = np.random.default_rng(seed)
    a = np.empty((n_paths, T + 1)); a[:, 0] = alpha0
    bid = np.empty((n_paths, T)); ask = np.empty((n_paths, T))
    order = np.empty((n_paths, T), dtype=int); informed = np.empty((n_paths, T), dtype=bool)
    for t in range(T):
        b_t, a_t, _ = quotes(a[:, t], pi, dl, dh)
        bid[:, t], ask[:, t] = b_t, a_t
        inf = rng.random(n_paths) < pi
        liquidity_buy = rng.random(n_paths) < 0.5
        buy = np.where(inf, high, liquidity_buy)
        order[:, t] = np.where(buy, 1, -1); informed[:, t] = inf
        a[:, t + 1] = np.where(buy, alpha_after_buy(a[:, t], pi), alpha_after_sell(a[:, t], pi))
    price = np.where(order == 1, ask, bid)
    return dict(alpha=a, bid=bid, ask=ask, spread=ask - bid, order=order,
                informed=informed, price=price, d=dh if high else dl)


def trader_pnl(sim):
    """Average profit per trade of informed and liquidity traders, and of dealers."""
    d, side, price = sim["d"], sim["order"], sim["price"]
    gain = side * (d - price)                  # buyer gains d - ask, seller gains bid - d
    inf = sim["informed"]
    return dict(informed=gain[inf].mean(), liquidity=gain[~inf].mean(), dealer=-gain.mean())
