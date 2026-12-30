%% MAIN_LIQUIDITY  Topic A, part 1: liquidity management and dividends (Mele 5.7.1)
%
% Solves eq. (5.47) analytically for a bounded dividend rate dbar and for the
% reflected case (dbar = Inf), plots the value of the firm against the
% frictionless NPV, simulates cash-reserve paths under the optimal policy, and
% checks the analytical value against a Monte Carlo estimate.
%
% Files needed in the same folder: liq_solve.m, liq_value.m, liq_simulate.m,
% set_seed.m. The book gives no parameters for this model; change them below.

clear; close all; clc;

% make sure MATLAB finds the helper functions stored next to this script
thisdir = fileparts(mfilename('fullpath'));
if ~isempty(thisdir), addpath(thisdir); end
if isempty(which('liq_solve')) || isempty(which('ds_solve'))
    error(['Helper functions not found. Keep all the .m files of the Topic A ', ...
           'folder together and run this script from that folder.']);
end

%% Parameters
p.mu    = 1.0;    % drift of cash flows
p.sigma = 2.0;    % volatility of cash flows
p.r     = 0.05;   % discount rate
dbar    = 3.0;    % maximum dividend rate for the bounded case (eq. 5.43)

% simulation settings
kinit = 2;        % initial cash reserves
N     = 5000;     % Monte Carlo paths
T     = 150;      % horizon (years); paths still alive get V(k_T) at T
dt    = 0.01;     % time step
nplot = 5;        % paths to plot

%% Solve the model
pR = p; pR.dbar = Inf;   solR = liq_solve(pR);    % reflected (singular control)
pB = p; pB.dbar = dbar;  solB = liq_solve(pB);    % bounded dividend rate

fprintf('Roots: alpha1 = %.4f, alpha2 = %.4f\n', solR.a1, solR.a2);
fprintf('Reflected case:  k0 = %.4f, V(k0) = %.4f (= mu/r = %.4f)\n', solR.k0, solR.Vk0, p.mu/p.r);
fprintf('Bounded dbar=%g:  k0 = %.4f, V(k0) = %.4f, A_I = %.4f, A_P = %.4f, beta1 = %.4f\n', ...
        dbar, solB.k0, solB.Vk0, solB.A, solB.B, solB.b1);

%% Figure 1: value of the firm vs frictionless NPV
k = linspace(0, 1.6*solR.k0, 400);
[VR, VpR] = liq_value(k, solR);
[VB, VpB] = liq_value(k, solB);
NPV = k + p.mu/p.r;

figure('Name', 'Value of the firm');
subplot(1,2,1); hold on; box on;
plot(k, NPV, 'k:', 'LineWidth', 1.2);
plot(k, VR, 'b-', 'LineWidth', 1.8);
plot(k, VB, 'r--', 'LineWidth', 1.5);
yl = [0 max(NPV)];
plot([solR.k0 solR.k0], yl, 'b:'); plot([solB.k0 solB.k0], yl, 'r:');
ylim(yl); xlabel('Cash reserves k'); ylabel('Value');
legend('NPV(k) = k + \mu/r (no friction)', 'V(k), reflected (d = \infty)', ...
       sprintf('V(k), bounded (d = %g)', dbar), 'Location', 'southeast');
title('Value of the firm, eq. (5.48)-(5.52)');

subplot(1,2,2); hold on; box on;
plot(k, VpR, 'b-', 'LineWidth', 1.8);
plot(k, VpB, 'r--', 'LineWidth', 1.5);
plot(k, ones(size(k)), 'k:');
xlabel('Cash reserves k'); ylabel('V''(k)');
title('Marginal value of cash: pay when V''(k) = 1');
legend('reflected', 'bounded', 'Location', 'northeast');

%% Figure 2: simulated paths (reflected case)
simR = liq_simulate(solR, kinit, N, T, dt, nplot, 1);
simB = liq_simulate(solB, kinit, N, T, dt, nplot, 1);
[VRk0, ~] = liq_value(kinit, solR); [VBk0, ~] = liq_value(kinit, solB);
fprintf('\nMonte Carlo check at k = %g (N = %d, dt = %g):\n', kinit, N, dt);
fprintf('  reflected: analytical V = %.3f, simulated = %.3f (s.e. %.3f), bankrupt by T: %.1f%%\n', ...
        VRk0, simR.Vhat, simR.se, 100*simR.default_share);
fprintf('  bounded:   analytical V = %.3f, simulated = %.3f (s.e. %.3f), bankrupt by T: %.1f%%\n', ...
        VBk0, simB.Vhat, simB.se, 100*simB.default_share);

tmax = 40; it = simR.t <= tmax;
figure('Name', 'Simulated cash reserves');
subplot(2,1,1); hold on; box on;
plot(simR.t(it), simR.k(it,:), 'LineWidth', 1);
plot([0 tmax], [solR.k0 solR.k0], 'k--');
xlabel('Time'); ylabel('k_t'); title('Cash reserves: reflected at k^\circ, absorbed at 0');
subplot(2,1,2); hold on; box on;
plot(simR.t(it), simR.D(it,:), 'LineWidth', 1);
xlabel('Time'); ylabel('D_t'); title('Cumulative dividends (local time of k at k^\circ)');

%% Figure 3: comparative statics of the threshold
sig = linspace(0.5, 4, 40); mus = linspace(0.25, 2, 40);
k0s = zeros(size(sig)); k0m = zeros(size(mus));
for i = 1:numel(sig)
    q = pR; q.sigma = sig(i); s = liq_solve(q); k0s(i) = s.k0;
    q = pR; q.mu = mus(i);    s = liq_solve(q); k0m(i) = s.k0;
end
figure('Name', 'Comparative statics');
subplot(1,2,1); plot(sig, k0s, 'b-', 'LineWidth', 1.8); box on;
xlabel('\sigma'); ylabel('k^\circ'); title('Threshold vs volatility');
subplot(1,2,2); plot(mus, k0m, 'b-', 'LineWidth', 1.8); box on;
xlabel('\mu'); ylabel('k^\circ'); title('Threshold vs drift');
