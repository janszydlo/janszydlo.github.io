function out = liq_simulate(sol, kinit, N, T, dt, nplot, seed)
%LIQ_SIMULATE  Monte Carlo simulation of cash reserves under the optimal policy.
%
%   Simulates N paths of dk = mu dt + sigma dW - dD with the threshold policy
%   from LIQ_SOLVE, starting at kinit, on [0, T] with step dt. Bankruptcy at
%   k = 0 stops a path. Returns the first nplot paths and a Monte Carlo
%   estimate of V(kinit), to compare with the analytical value.
if nargin < 7, seed = 1; end
set_seed(seed);

p = sol.p; k0 = sol.k0;
nsteps = round(T/dt);
k = kinit*ones(N,1);
alive = true(N,1);
PV = zeros(N,1);
tau = inf(N,1);

% a firm that starts above k0 pays the excess at once (reflected case)
if sol.reflected
    ex = max(k - k0, 0); PV = PV + ex; k = k - ex;
end

t = (0:nsteps)'*dt;
kpath = nan(nsteps+1, nplot);  kpath(1,:) = k(1:nplot)';
Dpath = zeros(nsteps+1, nplot); Dcum = zeros(N,1);

for n = 1:nsteps
    kprev = k;
    dW = sqrt(dt)*randn(N,1);
    if sol.reflected
        k = k + p.mu*dt + p.sigma*dW;
        div = max(k - k0, 0);              % local time: pay what exceeds k0
        k = k - div;
    else
        div = p.dbar*dt*(k >= k0);         % pay at the maximum rate above k0
        k = k + p.mu*dt + p.sigma*dW - div;
    end
    div(~alive) = 0;
    PV = PV + exp(-p.r*t(n))*div;
    Dcum = Dcum + div;
    % bankruptcy: k ends below 0, or crosses 0 inside the step (Brownian
    % bridge correction, which removes most of the discretisation bias)
    pcross = exp(-2*max(kprev,0).*max(k,0)/(p.sigma^2*dt));
    newdead = alive & ((k <= 0) | (rand(N,1) < pcross));
    tau(newdead) = t(n+1);
    alive = alive & ~newdead;
    k(~alive) = 0;
    kpath(n+1,:) = k(1:nplot)';
    Dpath(n+1,:) = Dcum(1:nplot)';
end

% value of firms still alive at T (truncation correction)
PV(alive) = PV(alive) + exp(-p.r*T)*liq_value(k(alive), sol);

out.t = t; out.k = kpath; out.D = Dpath;
out.PV = PV; out.Vhat = mean(PV); out.se = std(PV)/sqrt(N);
out.tau = tau; out.default_share = mean(isfinite(tau));
end
