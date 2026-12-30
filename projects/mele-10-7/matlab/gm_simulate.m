function out = gm_simulate(T, pi, alpha0, dl, dh, high, N, seed)
%GM_SIMULATE  Simulate N trading sessions of T orders (eq. 10.62).
%   high = true if the true payoff is d_h. Each order is informed with
%   probability pi (buys if d = d_h, sells otherwise); liquidity orders are
%   buys or sells with probability 1/2.
if nargin < 8, seed = 1; end
set_seed(seed);
a = zeros(N, T+1); a(:,1) = alpha0;
bid = zeros(N, T); ask = zeros(N, T); order = zeros(N, T); informed = false(N, T);
for t = 1:T
    [b_t, a_t, ~, ~, ~, aS, aB] = gm_quotes(a(:,t), pi, dl, dh);
    bid(:,t) = b_t; ask(:,t) = a_t;
    inf = rand(N,1) < pi;
    buy = (inf & high) | (~inf & rand(N,1) < 0.5);
    order(:,t) = 2*buy - 1; informed(:,t) = inf;
    a(:,t+1) = buy.*aB + (~buy).*aS;
end
out.alpha = a; out.bid = bid; out.ask = ask; out.spread = ask - bid;
out.order = order; out.informed = informed;
out.price = (order == 1).*ask + (order == -1).*bid;
if high, out.d = dh; else, out.d = dl; end
end
