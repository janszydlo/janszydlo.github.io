%% MAIN_CONTRACTING  Topic A, part 2: continuous-time contracting (Mele 5.7.2)
%
% Solves the principal's HJB (5.63) by shooting, replicates Figure 5.9,
% simulates the agent's continuation utility under the optimal contract and
% checks V(w0) and the agent's value against Monte Carlo estimates.
%
% Files needed in the same folder: ds_solve.m, ds_simulate.m, set_seed.m.

clear; close all; clc;

% make sure MATLAB finds the helper functions stored next to this script
thisdir = fileparts(mfilename('fullpath'));
if ~isempty(thisdir), addpath(thisdir); end
if isempty(which('liq_solve')) || isempty(which('ds_solve'))
    error(['Helper functions not found. Keep all the .m files of the Topic A ', ...
           'folder together and run this script from that folder.']);
end

%% Parameters (Figure 5.9)
p.r      = 0.10;  % principal's discount rate
p.rho    = 0.15;  % agent's discount rate (rho > r)
p.lambda = 0.8;   % private benefit per unit of diverted cash
p.R      = 0;     % agent's outside option at termination
p.L      = 25;    % liquidation value for the principal
p.sigma  = 5;     % cash-flow volatility
p.mu     = 10;    % cash-flow drift

% simulation settings
w0    = [];       % initial promise; [] uses w* = argmax V(w)
N     = 5000;     % Monte Carlo paths
T     = 100;      % horizon (years)
dt    = 0.01;     % time step
nplot = 5;        % paths to plot

%% Solve
sol = ds_solve(p);
fprintf('Free boundary wbar = %.4f, V(wbar) = %.4f\n', sol.wbar, sol.Vwbar);
fprintf('Max principal value %.4f at w* = %.4f;  V(R) = %.4f (= L)\n', sol.Vmax, sol.wstar, sol.V(1));
if isempty(w0), w0 = sol.wstar; end

%% Figure 1: replication of Figure 5.9
wg = linspace(0, 90, 500);
figure('Name', 'Figure 5.9');
hold on; box on;
plot(sol.w, sol.V, 'b-', 'LineWidth', 2);                             % no payments region
wr = wg(wg >= sol.wbar);
plot(wr, sol.Vfun(wr), 'b--', 'LineWidth', 1.2);                      % payments: slope -1
plot(wg, p.mu/p.r - (p.rho/p.r)*wg, 'k-', 'LineWidth', 0.8);          % V = mu/r - (rho/r) w
plot(wg, p.mu/p.r - wg, 'k:', 'LineWidth', 1.2);                      % first best
plot([sol.wbar sol.wbar], [0 100], 'k--');
xlim([0 90]); ylim([0 100]);
xlabel('Agent payoff, w'); ylabel('Principal payoff, V(w)');
legend('V(w), no payments', 'V(w) = V(w^\circ) - (w - w^\circ)', ...
       '\mu/r - (\rho/r) w', 'First best \mu/r - w', 'w^\circ', 'Location', 'northeast');
title(sprintf('Figure 5.9: w^\\circ = %.2f', sol.wbar));

%% Figure 2: simulated contract
sim = ds_simulate(sol, w0, N, T, dt, nplot, 1);
fprintf('\nMonte Carlo check at w0 = %.3f (N = %d, dt = %g):\n', w0, N, dt);
fprintf('  principal: V(w0) = %.3f, simulated = %.3f (s.e. %.3f)\n', sol.Vfun(w0), sim.Vhat, sim.Vse);
fprintf('  agent:     w0 = %.3f, simulated = %.3f (s.e. %.3f)\n', w0, sim.What, sim.Wse);
fprintf('  contracts terminated by T: %.1f%%\n', 100*sim.terminated_share);

tmax = 30; it = sim.t <= tmax;
figure('Name', 'Simulated contract');
subplot(2,1,1); hold on; box on;
plot(sim.t(it), sim.w(it,:), 'LineWidth', 1);
plot([0 tmax], [sol.wbar sol.wbar], 'k--'); plot([0 tmax], [p.R p.R], 'k-');
xlabel('Time'); ylabel('w_t');
title('Agent continuation utility: pay at w^\circ, terminate at R');
subplot(2,1,2); hold on; box on;
plot(sim.t(it), sim.D(it,:), 'LineWidth', 1);
xlabel('Time'); ylabel('D_t'); title('Cumulative payments to the agent');

%% Figure 3: comparative statics of the payment threshold
lams = linspace(0.3, 1, 8); sigs = linspace(2, 8, 8);
wl = zeros(size(lams)); ws = zeros(size(sigs));
for i = 1:numel(lams)
    q = p; q.lambda = lams(i); s = ds_solve(q); wl(i) = s.wbar;
    q = p; q.sigma  = sigs(i); s = ds_solve(q); ws(i) = s.wbar;
end
figure('Name', 'Comparative statics');
subplot(1,2,1); plot(lams, wl, 'b-o', 'LineWidth', 1.5); box on;
xlabel('\lambda'); ylabel('w^\circ'); title('Threshold vs agency problem');
subplot(1,2,2); plot(sigs, ws, 'b-o', 'LineWidth', 1.5); box on;
xlabel('\sigma'); ylabel('w^\circ'); title('Threshold vs volatility');
