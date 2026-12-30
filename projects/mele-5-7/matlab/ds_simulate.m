function out = ds_simulate(sol, w0, N, T, dt, nplot, seed)
%DS_SIMULATE  Monte Carlo simulation of the optimal contract (Section 5.7.2).
%
%   Simulates N paths of the agent's continuation utility
%       dw = rho w dt - dD + lambda sigma dW
%   starting at w0: no pay while w < wbar, pay the excess when w reaches wbar
%   (reflection), terminate the contract when w hits R. The same shocks drive
%   the cash flows dY = mu dt + sigma dW. Returns the first nplot paths and
%   Monte Carlo estimates of the principal's value V(w0) and of the agent's
%   value, which should be close to w0 (promise keeping).
if nargin < 7, seed = 1; end
set_seed(seed);

p = sol.p; wbar = sol.wbar;
nsteps = round(T/dt);
w = w0*ones(N,1);
alive = true(N,1);
PVp = zeros(N,1);                    % principal: int e^{-rt}(dY - dD) + e^{-r tau} L
PVa = zeros(N,1);                    % agent:     int e^{-rho t} dD + e^{-rho tau} R
tau = inf(N,1);

t = (0:nsteps)'*dt;
wpath = nan(nsteps+1, nplot); wpath(1,:) = w(1:nplot)';
Dpath = zeros(nsteps+1, nplot); Dcum = zeros(N,1);

for n = 1:nsteps
    wprev = w;
    dW = sqrt(dt)*randn(N,1);
    dY = p.mu*dt + p.sigma*dW;
    w  = w + p.rho*w*dt + p.lambda*p.sigma*dW;
    pay = max(w - wbar, 0);          % payments only at the boundary
    w  = w - pay;
    dY(~alive) = 0; pay(~alive) = 0;
    PVp = PVp + exp(-p.r*t(n))*(dY - pay);
    PVa = PVa + exp(-p.rho*t(n))*pay;
    Dcum = Dcum + pay;
    % termination: w ends below R, or crosses R inside the step (Brownian
    % bridge correction for discrete monitoring); agent gets R, principal L
    pcross = exp(-2*max(wprev - p.R,0).*max(w - p.R,0)/(p.lambda^2*p.sigma^2*dt));
    ended = alive & ((w <= p.R) | (rand(N,1) < pcross));
    tau(ended) = t(n+1);
    PVp(ended) = PVp(ended) + exp(-p.r*t(n+1))*p.L;
    PVa(ended) = PVa(ended) + exp(-p.rho*t(n+1))*p.R;
    alive = alive & ~ended;
    w(~alive) = p.R;
    wpath(n+1,:) = w(1:nplot)';
    Dpath(n+1,:) = Dcum(1:nplot)';
end

% contracts still running at T (truncation correction)
PVp(alive) = PVp(alive) + exp(-p.r*T)*sol.Vfun(w(alive));
PVa(alive) = PVa(alive) + exp(-p.rho*T)*w(alive);

out.t = t; out.w = wpath; out.D = Dpath; out.tau = tau;
out.Vhat = mean(PVp); out.Vse = std(PVp)/sqrt(N);
out.What = mean(PVa); out.Wse = std(PVa)/sqrt(N);
out.terminated_share = mean(isfinite(tau));
end
