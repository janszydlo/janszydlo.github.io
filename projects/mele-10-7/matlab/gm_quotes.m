function [bid, ask, fair, sb, sa, aS, aB] = gm_quotes(alpha, pi, dl, dh)
%GM_QUOTES  Glosten-Milgrom quotes given the belief alpha = Pr(d = d_h).
%   Mele, Sections 10.7.1-10.7.2, eqs. (10.55)-(10.65). Works elementwise.
%   bid, ask : regret-free quotes posted before the order arrives
%   fair     : fair value E(d | F_{t-1})
%   sb, sa   : half-spreads per unit of d_h - d_l (sb < 0 < sa)
%   aS, aB   : updated beliefs after a sell or a buy order
pS = 0.5*(1 - pi) + (1 - alpha).*pi;      % Pr(sell), eq. (10.58)
pB = 0.5*(1 - pi) + alpha.*pi;            % Pr(buy)
aS = 0.5*(1 - pi).*alpha./pS;             % eq. (10.59)
aB = 0.5*(1 + pi).*alpha./pB;             % eq. (10.61)
bid  = aS*dh + (1 - aS)*dl;               % eq. (10.55)
ask  = aB*dh + (1 - aB)*dl;               % eq. (10.60)
fair = alpha*dh + (1 - alpha)*dl;         % eq. (10.63)
sb = aS - alpha;                          % eq. (10.64)
sa = aB - alpha;                          % eq. (10.65)
end
