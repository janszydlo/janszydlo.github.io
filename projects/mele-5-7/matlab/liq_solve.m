function sol = liq_solve(p)
%LIQ_SOLVE  Liquidity management / optimal dividend model (Mele, Section 5.7.1).
%
%   Cash reserves:  dk = mu dt + sigma dW - dD,  bankruptcy when k hits 0.
%   Firm value:     V(k) = sup E[ int_0^tau exp(-r t) dD_t ].
%
%   p.mu, p.sigma, p.r : drift, volatility, discount rate (mu > 0)
%   p.dbar             : maximum dividend rate (eq. 5.43). Use Inf for the
%                        reflected Brownian motion / singular control case.
%
%   Inaction region (k < k0), eq. (5.47) first line:
%       0 = mu V' + 0.5 sigma^2 V'' - r V
%       => V_I(k) = A (exp(a2 k) - exp(a1 k))            (uses V(0) = 0)
%   Payout region (k > k0), eq. (5.47) second line, bounded case:
%       0 = 0.5 sigma^2 V'' + (mu - dbar) V' - r V + dbar
%       => V_P(k) = B exp(b1 k) + dbar/r                   (boundedness kills b2)
%   Unknowns A, B, k0 from value matching, smooth pasting and V'(k0) = 1.
%   Reflected case: V'(k0) = 1 and V''(k0) = 0 (super contact) give k0 in
%   closed form, and V(k) = k - k0 + mu/r for k > k0.

mu = p.mu; s2 = p.sigma^2; r = p.r; dbar = p.dbar;
if mu <= 0
    error('liq_solve: the model needs mu > 0 for a positive threshold k0.');
end

% roots of 0.5 sigma^2 x^2 + mu x - r = 0  (inaction ODE)
d1 = sqrt(mu^2 + 2*r*s2);
a1 = (-mu - d1)/s2;                 % < 0
a2 = (-mu + d1)/s2;                 % > 0

sol.p = p; sol.a1 = a1; sol.a2 = a2;
sol.reflected = isinf(dbar);
sol.corner = false;

if sol.reflected
    % super contact: a2^2 exp(a2 k0) = a1^2 exp(a1 k0)
    k0 = 2*log(abs(a1)/a2)/(a2 - a1);
    A  = 1/(a2*exp(a2*k0) - a1*exp(a1*k0));
    sol.b1 = NaN; sol.B = NaN;
else
    % roots of 0.5 sigma^2 x^2 + (mu - dbar) x - r = 0  (payout ODE)
    d2 = sqrt((mu - dbar)^2 + 2*r*s2);
    b1 = (-(mu - dbar) - d2)/s2;    % < 0
    target = dbar/r + 1/b1;         % = V_P(k0), using V_P'(k0) = 1
    % V_I(k)/V_I'(k), written in a numerically stable form; it rises from 0 to 1/a2
    ratio = @(k) (1 - exp((a1 - a2)*k)) ./ (a2 - a1*exp((a1 - a2)*k));
    if target <= 0
        % corner: pay at the maximum rate from k = 0 onwards
        sol.corner = true;
        k0 = 0; A = NaN; B = -dbar/r;
    elseif target >= 1/a2
        error('liq_solve: no finite threshold for these parameters.');
    else
        g = @(k) ratio(k) - target;
        kmax = 1;
        while g(kmax) < 0
            kmax = 2*kmax;
        end
        k0 = fzero(g, [0 kmax]);
        A = 1/(a2*exp(a2*k0) - a1*exp(a1*k0));
        B = exp(-b1*k0)/b1;
    end
    sol.b1 = b1; sol.B = B;
end

sol.k0 = k0;
sol.A  = A;
sol.Vk0 = liq_value(k0, sol);
end
