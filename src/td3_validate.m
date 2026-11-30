function td3_validate(outDir)
% TD3_VALIDATE  Check the trained agent against the targets of the guide / reference papers.
%
%   td3_validate              uses td3_agent.mat in the current folder, saves files here
%   td3_validate(outDir)      saves td3_validation.png and td3_validation_summary.csv in outDir
%
%   Needs td3_ieee9_build.m and td3_agent.mat. Does NOT need Simulink.
%   Prints a PASS / FAIL table. Targets are from the guide (Table 2); the papers report them
%   for DDPG / MADDPG on PSS/E or PowerWorld, so here they are targets, not guarantees.

if nargin < 1 || isempty(outDir), outDir = pwd; end
P = td3_ieee9_build('params');
if exist('td3_agent.mat', 'file')
    S = load('td3_agent.mat'); agent = S.td3Agent;
elseif evalin('base', 'exist(''td3Agent'',''var'')')
    agent = evalin('base', 'td3Agent');
else
    error('No agent found (td3_agent.mat). Train first: run_train_fast');
end
try, agent.UseExplorationPolicy = false; catch, end   % no exploration noise when testing

lo = 0.95; hi = 1.05; N = P.Nsteps; tD = P.t_dist;

% ---- nominal load: agent vs fixed Vref --------------------------------
A = rollout(P, agent, 1.0);
B = rollout(P, [],    1.0);

pre   = A.t < tD;                       % before the disturbance
post  = A.t >= tD + 3;                  % "about 2 s" recovery + margin
tSet  = settle(A.t, A.V, tD, lo, hi);
tSetB = settle(B.t, B.V, tD, lo, hi);
dQ    = sum(A.Qg(2:3, A.t == 10)) - sum(A.Qg(2:3, A.t == tD - 1));

% ---- robustness: 20 random load levels --------------------------------
rng(1);
nR = 20; okA = 0; okB = 0; crashA = 0;
for i = 1:nR
    ls = P.ls_min + (P.ls_max - P.ls_min) * rand;
    Ai = rollout(P, agent, ls);  Bi = rollout(P, [], ls);
    pi_ = Ai.t >= tD + 3;
    okA = okA + all(all(Ai.V(:, pi_) >= lo & Ai.V(:, pi_) <= hi));
    okB = okB + all(all(Bi.V(:, Bi.t >= tD + 3) >= lo & Bi.V(:, Bi.t >= tD + 3) <= hi));
    crashA = crashA + Ai.done;
end

% ---- checks ------------------------------------------------------------
C = {
 'Before 5 s all 9 voltages inside 0.95..1.05 p.u.  (fixed grid works)', all(all(A.V(:, pre) >= lo & A.V(:, pre) <= hi));
 'Disturbance is visible: fixed Vref drops a bus below 0.95 after 5 s',   any(any(B.V(:, B.t >= tD) < lo));
 'TD3: no grid collapse during the episode',                              ~A.done;
 'TD3: Vref of G2, G3 always inside 0.8..1.3 p.u.',                       all(A.a(:) >= P.Vref_min - 1e-9 & A.a(:) <= P.Vref_max + 1e-9);
 'TD3: all voltages back inside 0.95..1.05 within 3 s of the step',       all(all(A.V(:, post) >= lo & A.V(:, post) <= hi));
 'TD3: G2 + G3 reactive power rises after the step (Mvar > 0 gain)',      dQ > 0;
 'TD3: Vref does not jump wildly (max change per step < 0.2 p.u.)',       max(abs(diff(A.a(:, A.t >= tD), 1, 2)), [], 'all') < 0.2;
 'TD3 lifts the lowest voltage (from 1 s after the step) above fixed Vref',               min(A.V(:, A.t >= tD + 1), [], 'all') > min(B.V(:, B.t >= tD + 1), [], 'all');
 sprintf('Robustness: TD3 recovers in more of %d random loads than fixed Vref', nR), okA > okB;
 };

fprintf('\n================ VALIDATION (agent vs targets) ================\n');
for i = 1:size(C, 1)
    fprintf('  [%s] %s\n', ternary(C{i, 2}, 'PASS', 'FAIL'), C{i, 1});
end
fprintf('---------------------------------------------------------------\n');
fprintf('  Lowest voltage after step : fixed %.3f   TD3 %.3f  p.u.\n', min(B.V(:, B.t >= tD), [], 'all'), min(A.V(:, A.t >= tD), [], 'all'));
fprintf('  Highest voltage after step: fixed %.3f   TD3 %.3f  p.u.\n', max(B.V(:, B.t >= tD), [], 'all'), max(A.V(:, A.t >= tD), [], 'all'));
fprintf('  Time to stay inside band  : fixed %s   TD3 %s  s after the step\n', num2str(tSetB), num2str(tSet));
fprintf('  Extra Q of G2+G3 (t=10 vs t=4): %.1f Mvar (step is 90 Mvar)\n', dQ * 100);
fprintf('  Episode reward            : fixed %.2f   TD3 %.2f\n', B.R, A.R);
fprintf('  Random loads recovered    : fixed %d/%d   TD3 %d/%d   (TD3 collapses: %d)\n', okB, nR, okA, nR, crashA);
fprintf('  Passed %d of %d checks.\n===============================================================\n\n', sum([C{:, 2}]), size(C, 1));

% ---- save table and figure --------------------------------------------
T = cell2table([C(:, 1), num2cell(double([C{:, 2}]'))], 'VariableNames', {'check', 'pass'});
writetable(T, fullfile(outDir, 'td3_validation_summary.csv'));
fig = figure('Name', 'TD3 validation', 'Color', 'w', 'Position', [80 60 1000 720]);
subplot(2, 2, 1); hold on; grid on;
plot(B.t, B.V(8, :), 'r--', 'LineWidth', 1.6); plot(A.t, A.V(8, :), 'r-', 'LineWidth', 1.8);
plot(B.t, B.V(5, :), 'b--', 'LineWidth', 1.6); plot(A.t, A.V(5, :), 'b-', 'LineWidth', 1.8);
yline(lo, ':k'); yline(hi, ':k'); xline(tD, ':m'); xlabel('time (s)'); ylabel('V (p.u.)');
title('Bus 8 and Bus 5 (dashed = fixed, solid = TD3)'); legend('B8 fixed', 'B8 TD3', 'B5 fixed', 'B5 TD3', 'Location', 'southeast');
subplot(2, 2, 2); hold on; grid on; plot(A.t, A.V', 'LineWidth', 1); yline(lo, ':k'); yline(hi, ':k'); xline(tD, ':m');
xlabel('time (s)'); ylabel('V (p.u.)'); title('All 9 buses with TD3');
subplot(2, 2, 3); hold on; grid on; plot(B.t, B.a', '--', 'LineWidth', 1.4); plot(A.t, A.a', '-', 'LineWidth', 1.8);
yline(P.Vref_min, ':k'); yline(P.Vref_max, ':k'); xlabel('time (s)'); ylabel('Vref (p.u.)'); title('Vref of G2, G3 (dashed = fixed)');
subplot(2, 2, 4); hold on; grid on; plot(B.t, B.Qg(2:3, :)' * 100, '--', 'LineWidth', 1.4); plot(A.t, A.Qg(2:3, :)' * 100, '-', 'LineWidth', 1.8);
xlabel('time (s)'); ylabel('Q (Mvar)'); title('Reactive power of G2, G3');
try, exportgraphics(fig, fullfile(outDir, 'td3_validation.png'), 'Resolution', 150); catch, end
fprintf('Saved td3_validation.png and td3_validation_summary.csv in %s\n', outDir);
end

function R = rollout(P, agent, ls)
% One episode in the same equations as the Simulink model. agent = [] -> fixed Vref.
N = P.Nsteps;
x = P.x0;
y = td3_ieee9_build('measure', [x; 0; ls]);
V = y(1:9);  Vp = V;
R.t = 0:N;  R.V = zeros(9, N + 1);  R.Qg = zeros(3, N + 1);  R.a = zeros(2, N + 1);
R.V(:, 1) = V;  R.Qg(:, 1) = y(10:12);  R.a(:, 1) = P.Vref0(2:3);
R.R = 0;  R.done = false;
obs = [V; zeros(9, 1)];
for k = 0:N-1
    if isempty(agent)
        a = P.Vref0(2:3);
    else
        act = getAction(agent, {obs});
        a = double(act{1}(:));
        a = min(max(a, P.Vref_min), P.Vref_max);
    end
    x = td3_ieee9_build('step', [x; a; k * P.Ts; ls]);
    t = (k + 1) * P.Ts;
    y = td3_ieee9_build('measure', [x; t; ls]);
    V = y(1:9);  dv = V - Vp;  Vp = V;
    rd = td3_ieee9_build('reward', [V; dv; a; t]);
    R.R = R.R + rd(1);
    R.V(:, k + 2) = V;  R.Qg(:, k + 2) = y(10:12);
    if isempty(agent) || t < P.T_init, R.a(:, k + 2) = P.Vref0(2:3); else, R.a(:, k + 2) = a; end
    obs = [V; dv];
    if rd(2) > 0.5
        R.done = true;  R.V(:, k + 3:end) = repmat(V, 1, N - k - 1);
        R.Qg(:, k + 3:end) = repmat(y(10:12), 1, N - k - 1);  R.a(:, k + 3:end) = repmat(a, 1, N - k - 1);
        break
    end
end
end

function ts = settle(t, V, tD, lo, hi)
% seconds after the disturbance until all voltages stay inside the band (NaN if never)
ok = all(V >= lo & V <= hi, 1);
idx = find(t >= tD);
ts = NaN;
for i = idx
    if all(ok(i:end)), ts = t(i) - tD; return; end
end
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
