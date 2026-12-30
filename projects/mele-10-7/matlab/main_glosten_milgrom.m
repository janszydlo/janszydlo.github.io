%% MAIN_GLOSTEN_MILGROM  Topic B: dealers' market with asymmetric information
% Mele, Financial Economics, Sections 10.7.1-10.7.2 (Glosten and Milgrom 1985).
% Prints quotes and spreads, checks the martingale and zero-profit properties
% by simulation, and plots quotes, a trading session and average learning.
% Files needed in this folder: gm_quotes.m, gm_simulate.m, set_seed.m.

clear; close all; clc;
thisdir = fileparts(mfilename('fullpath'));
if ~isempty(thisdir), addpath(thisdir); end

%% Parameters
pi = 0.3;            % probability that an order is informed
alpha0 = 0.5;        % prior Pr(d = d_h)
dl = 90; dh = 110;   % low and high payoff
T = 80; N = 4000;    % orders per session, sessions for averages

%% Quotes at the prior
[b, a, f, sb, sa, aS, aB] = gm_quotes(alpha0, pi, dl, dh);
fprintf('Prior %.2f: bid = %.3f, ask = %.3f, fair = %.3f, spread = %.3f\n', alpha0, b, a, f, a - b);
fprintf('Half-spreads per unit of dh - dl: s^b = %.4f, s^a = %.4f\n', sb, sa);
pB = 0.5*(1-pi) + alpha0*pi;
fprintf('Martingale check: E[alpha_t] = %.6f\n', pB*aB + (1-pB)*aS);

%% Profits by type (weighted by the prior over d)
sH = gm_simulate(200, pi, alpha0, dl, dh, true, N, 1);
sL = gm_simulate(200, pi, alpha0, dl, dh, false, N, 2);
gH = sH.order.*(sH.d - sH.price); gL = sL.order.*(sL.d - sL.price);
inf_ = alpha0*mean(gH(sH.informed)) + (1-alpha0)*mean(gL(sL.informed));
liq_ = alpha0*mean(gH(~sH.informed)) + (1-alpha0)*mean(gL(~sL.informed));
dea_ = -(alpha0*mean(gH(:)) + (1-alpha0)*mean(gL(:)));
fprintf('Profit per trade: informed %.4f, liquidity %.4f, dealer %.4f\n', inf_, liq_, dea_);

%% Figure 1: quotes and spread against the belief
al = linspace(0.001, 0.999, 400);
[bb, aa, ff] = gm_quotes(al, pi, dl, dh);
figure('Name', 'Quotes');
subplot(1,2,1); hold on; box on;
plot(al, aa, 'r-', 'LineWidth', 1.8); plot(al, ff, 'k:', 'LineWidth', 1.2); plot(al, bb, 'b-', 'LineWidth', 1.8);
xlabel('belief \alpha'); ylabel('price'); legend('ask', 'fair value', 'bid', 'Location', 'northwest');
title(sprintf('Quotes (\\pi = %.1f)', pi));
subplot(1,2,2); hold on; box on;
for p_ = [0.1 0.3 0.5 0.8]
    [b_, a_] = gm_quotes(al, p_, dl, dh); plot(al, a_ - b_, 'LineWidth', 1.6);
end
xlabel('belief \alpha'); ylabel('spread'); title('Spread peaks at \alpha = 1/2');
legend('\pi = 0.1', '\pi = 0.3', '\pi = 0.5', '\pi = 0.8');

%% Figure 2: one trading session for each true value
figure('Name', 'Trading sessions');
vals = [true false];
for k = 1:2
    s = gm_simulate(60, pi, alpha0, dl, dh, vals(k), 1, 3 + k);
    subplot(1,2,k); hold on; box on;
    stairs(1:60, s.ask, 'r-'); stairs(1:60, s.bid, 'b-');
    plot([1 60], [s.d s.d], 'k--');
    xlabel('order'); ylabel('price'); title(sprintf('true value d = %g', s.d));
end

%% Figure 3: average learning and spread over many sessions
figure('Name', 'Learning');
pis = [0.1 0.3 0.5];
for p_ = pis
    s = gm_simulate(T, p_, alpha0, dl, dh, true, N, 10);
    subplot(1,2,1); hold on; plot(0:T, mean(s.alpha, 1), 'LineWidth', 1.6);
    subplot(1,2,2); hold on; plot(1:T, mean(s.spread, 1), 'LineWidth', 1.6);
end
subplot(1,2,1); box on; xlabel('order'); ylabel('mean \alpha_t'); title('Learning when d = d_h');
legend('\pi = 0.1', '\pi = 0.3', '\pi = 0.5', 'Location', 'southeast');
subplot(1,2,2); box on; xlabel('order'); ylabel('mean spread'); title('Spread over time');
