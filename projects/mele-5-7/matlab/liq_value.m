function [V, Vp] = liq_value(k, sol)
%LIQ_VALUE  Firm value V(k) and marginal value of cash V'(k) from LIQ_SOLVE.
p = sol.p; a1 = sol.a1; a2 = sol.a2; k0 = sol.k0; A = sol.A;
V = zeros(size(k)); Vp = V;
in = k <= k0;
if ~sol.corner
    V(in)  = A*(exp(a2*k(in)) - exp(a1*k(in)));
    Vp(in) = A*(a2*exp(a2*k(in)) - a1*exp(a1*k(in)));
end
out = ~in;
if sol.reflected
    VK0 = p.mu/p.r;                          % V(k0) = mu/r
    V(out)  = k(out) - k0 + VK0;
    Vp(out) = 1;
else
    V(out)  = sol.B*exp(sol.b1*k(out)) + p.dbar/p.r;
    Vp(out) = sol.B*sol.b1*exp(sol.b1*k(out));
end
V(k < 0) = 0;
end
