function td3_make_charts(runDir, outDir)
% TD3_MAKE_CHARTS  Report / LinkedIn figures made from the experiment results.
%
%   td3_make_charts                      reads runs\experiments_summary.csv, saves in results\figures
%   td3_make_charts(runDir, outDir)      other folders
%
%   Run it from the project folder (the one with td3_agent.mat) AFTER td3_experiments('all'),
%   because the CSV must hold every run. It makes two PNG files:
%     td3_results_overview.png   A: random-load recovery, seeds vs fixed Vref
%                                B: voltage range after the step for each experiment
%     td3_time_response.png      Bus 8 and Bus 5 voltage over time, fixed Vref vs the 3 TD3 seeds

if nargin < 1 || isempty(runDir), runDir = 'runs'; end
if nargin < 2 || isempty(outDir), outDir = fullfile('results', 'figures'); end
if ~isfolder(outDir), mkdir(outDir); end
T = readtable(fullfile(runDir, 'experiments_summary.csv'));

blue = [0.18 0.44 0.80];  orange = [0.85 0.51 0.17];  gray = [0.70 0.70 0.70];

%% ---------------- Figure 1: overview ----------------------------------
f1 = figure('Color', 'w', 'Position', [60 60 1350 520]);

% ---- A: robustness over 100 random loads
subplot(1, 2, 1); hold on; grid on; box on;
seedRuns = {'td3_s1', 'td3_s2', 'td3_s3'};
vals = zeros(1, 3);
for i = 1:3, vals(i) = T.rec_of_100(strcmp(T.run, seedRuns{i})); end
base = T.fixedVref_rec_of_100(find(strcmp(T.run, 'td3_s1'), 1));
y = [base, vals];
b = bar(1:4, y, 'FaceColor', 'flat', 'EdgeColor', 'k', 'LineWidth', 0.6);
b.CData = [gray; blue; blue; blue];
for i = 1:4, text(i, y(i) + 1.5, num2str(y(i)), 'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 12); end
yline(base, ':', 'Color', [0.4 0.4 0.4]);
set(gca, 'XTick', 1:4, 'XTickLabel', {'Fixed Vref', 'TD3 seed 1', 'TD3 seed 2', 'TD3 seed 3'}, 'FontSize', 11);
ylim([0 80]); ylabel('random load levels recovered (of 100)');
title({'A. Robustness: 100 random loads (80-120 %)', 'all voltages inside 0.95-1.05 p.u. from 3 s after the step'}, 'FontSize', 11);

% ---- B: lowest to highest voltage after the step, per experiment
list = { ...
    'td3_s1',          'TD3 seed 1',              blue;
    'td3_s2',          'TD3 seed 2',              blue;
    'td3_s3',          'TD3 seed 3',              blue;
    'ddpg_s1',         'DDPG (1 seed)',           orange;
    'td3_step150',     '150 Mvar step, retrained', orange;
    'td3_wide_090_120', 'Action range 0.9-1.2',   orange;
    'td3_wide_080_130', 'Action range 0.8-1.3',   orange;
    'td3_paper',       'Paper reward',            orange;
    'td3_paper_roc',   'Paper + rate of change',  orange;
    'td3_paper_hist',  'Paper + rate + history',  orange};
n = size(list, 1);
subplot(1, 2, 2); hold on; box on;
patch('XData', [0.95 1.05 1.05 0.95], 'YData', [0 0 n + 1 n + 1], 'FaceColor', [0.81 0.91 0.81], 'EdgeColor', 'none');
for i = 1:n
    k = find(strcmp(T.run, list{i, 1}), 1);
    if isempty(k), continue, end
    lo = T.minV_after_1s(k);  hi = T.maxV_after_step(k);
    plot([lo hi], [i i], '-', 'Color', list{i, 3}, 'LineWidth', 7);
    text(hi + 0.004, i, sprintf('%.3f - %.3f', lo, hi), 'VerticalAlignment', 'middle', 'FontSize', 9);
end
set(gca, 'YDir', 'reverse', 'YTick', 1:n, 'YTickLabel', list(:, 2), 'FontSize', 10);
xlim([0.89 1.26]); ylim([0.3 n + 0.7]); grid on;
xlabel('voltage range after the step (p.u.), nominal load');
title({'B. Lowest to highest bus voltage after the +90 Mvar step', '(blue = main result, orange = experiments that did not work)'}, 'FontSize', 11);
text(0.9525, n + 0.45, 'target band 0.95-1.05', 'FontSize', 9, 'Color', [0.2 0.45 0.2]);

savefig_png(f1, fullfile(outDir, 'td3_results_overview.png'));

%% ---------------- Figure 2: time response ------------------------------
setenv('TD3_CFG', '');  clear td3_ieee9_build
P = td3_ieee9_build('params');
files = {fullfile(pwd, 'td3_agent.mat'), ...                       % seed 1 = your original agent
         fullfile(runDir, 'td3_s2', 'td3_agent.mat'), ...
         fullfile(runDir, 'td3_s3', 'td3_agent.mat')};
R = cell(1, 3);
for i = 1:3
    if ~isfile(files{i}), warning('Agent file not found: %s', files{i}); continue, end
    L = load(files{i}); ag = L.td3Agent;
    try, ag.UseExplorationPolicy = false; catch, end
    R{i} = rollout(P, ag, 1.0);
end
B = rollout(P, [], 1.0);
lo = 0.95; hi = 1.05; tD = P.t_dist;

f2 = figure('Color', 'w', 'Position', [60 60 1250 480]);
buses = [8 5]; ttl = {'Bus 8 (load step bus)', 'Bus 5'};
for s = 1:2
    subplot(1, 2, s); hold on; grid on; box on;
    patch('XData', [0 P.Nsteps P.Nsteps 0], 'YData', [lo lo hi hi], 'FaceColor', [0.81 0.91 0.81], 'EdgeColor', 'none');
    plot(B.t, B.V(buses(s), :), '--', 'Color', [0.8 0.1 0.1], 'LineWidth', 2);
    for i = 1:3
        if ~isempty(R{i}), plot(R{i}.t, R{i}.V(buses(s), :), '-', 'Color', blue * (0.55 + 0.15 * i) , 'LineWidth', 1.6); end
    end
    xline(tD, ':m', 'load step', 'LabelVerticalAlignment', 'bottom');
    xlabel('time (s)'); ylabel('voltage (p.u.)'); title(ttl{s}, 'FontSize', 11); set(gca, 'FontSize', 11);
    if s == 1, legend('target band', 'fixed Vref', 'TD3 seed 1', 'TD3 seed 2', 'TD3 seed 3', 'Location', 'southeast'); end
end
sgtitle('Voltage after a +90 Mvar load step: fixed Vref vs three TD3 agents', 'FontWeight', 'bold');
savefig_png(f2, fullfile(outDir, 'td3_time_response.png'));

clear td3_ieee9_build
fprintf('Saved td3_results_overview.png and td3_time_response.png in %s\n', outDir);
end

%% ------------------------------------------------------------------------
function savefig_png(fig, file)
try
    exportgraphics(fig, file, 'Resolution', 200);
catch
    saveas(fig, file);
end
end

function R = rollout(P, agent, ls)
% One episode, same equations as the Simulink model (copy of the helper in td3_validate). agent = [] -> fixed Vref.
N = P.Nsteps;
x = P.x0;
y = td3_ieee9_build('measure', [x; 0; ls]);
V = y(1:9);  Vp = V;
R.t = 0:N;  R.V = zeros(9, N + 1);
R.V(:, 1) = V;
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
    R.V(:, k + 2) = V;
    obs = [V; dv];
    if rd(2) > 0.5
        R.V(:, k + 3:end) = repmat(V, 1, N - k - 1);
        break
    end
end
end
