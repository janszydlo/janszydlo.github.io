function sol = ds_solve(p)
%DS_SOLVE  Continuous-time contracting model (DeMarzo-Sannikov; Mele, Section 5.7.2).
%
%   Cash flows dY = mu dt + sigma dW, seen only by the agent. The agent's
%   continuation utility w is the state variable:
%       dw = rho w dt - dD + lambda sigma dW   (incentive compatibility binds: phi = lambda)
%   Principal's value V(w) solves, on [R, wbar], eq. (5.63):
%       r V = mu + rho w V'(w) + 0.5 lambda^2 sigma^2 V''(w)
%   with V(R) = L (termination), V'(wbar) = -1 (free boundary) and
%   V''(wbar) = 0 (super contact). For w > wbar: V(w) = V(wbar) - (w - wbar).
%
%   Super contact plus V'(wbar) = -1 in the ODE gives V(wbar) = (mu - rho wbar)/r,
%   so the problem is solved by shooting: guess wbar, integrate the ODE from
%   wbar down to R, and adjust wbar until V(R) = L.
%
%   p.mu, p.sigma, p.lambda, p.r, p.rho (> r), p.R, p.L
%   Optional p.ngrid (default 600) points on [R, wbar].

if ~isfield(p, 'ngrid'), p.ngrid = 600; end
if p.rho <= p.r
    warning('ds_solve: the model assumes rho > r (impatient agent).');
end
c   = 0.5*p.lambda^2*p.sigma^2;
ode = @(w, y) [y(2); (p.r*y(1) - p.mu - p.rho*w*y(2))/c];
opt = odeset('RelTol', 1e-9, 'AbsTol', 1e-9);

miss = @(wb) ds_miss(wb, ode, p, opt);

% bracket the root on a grid, then refine with fzero
wtop = max(p.R + 1, p.mu/p.rho);
grid = linspace(p.R + 1e-3*(wtop - p.R), wtop, 50);
m = arrayfun(miss, grid);
idx = find(sign(m(1:end-1)) ~= sign(m(2:end)), 1, 'first');
if isempty(idx)
    error('ds_solve: no free boundary found; check the parameters.');
end
wbar = fzero(miss, grid([idx idx+1]));

% value function on a grid from R to wbar
wspan = linspace(wbar, p.R, p.ngrid);
[wv, Y] = ode45(ode, wspan, [(p.mu - p.rho*wbar)/p.r; -1], opt);
[w, ord] = sort(wv);
sol.p    = p;
sol.wbar = wbar;
sol.w    = w;
sol.V    = Y(ord,1);
sol.Vp   = Y(ord,2);
sol.Vwbar = (p.mu - p.rho*wbar)/p.r;
[sol.Vmax, i] = max(sol.V);
sol.wstar = w(i);                    % agent payoff that maximises the principal's value
sol.Vfun = @(x) ds_value(x, sol);
end

function V = ds_value(x, sol)
V = zeros(size(x));
in = x <= sol.wbar;
V(in)  = interp1(sol.w, sol.V, max(x(in), sol.p.R), 'pchip');
V(~in) = sol.Vwbar - (x(~in) - sol.wbar);
end

function m = ds_miss(wbar, ode, p, opt)
% V(R) - L when the ODE is started at the free boundary wbar
[~, Y] = ode45(ode, [wbar p.R], [(p.mu - p.rho*wbar)/p.r; -1], opt);
m = Y(end,1) - p.L;
end
