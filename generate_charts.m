function generate_charts()
% GENERATE_CHARTS  Regenerate validation and 11-run benchmark figures standalone
rootDir = fileparts(mfilename('fullpath'));
if isempty(rootDir), rootDir = pwd; end

addpath(fullfile(rootDir, 'src'));
addpath(fullfile(rootDir, 'models'));
addpath(fullfile(rootDir, 'results'));

resDir = fullfile(rootDir, 'results');
figDir = fullfile(resDir, 'figures');
if ~isfolder(figDir), mkdir(figDir); end

% 1. Load best trained TD3 agent (Seed 2) and disable exploration noise
S_ag = load(fullfile(rootDir, 'models', 'td3_agent_best_s2.mat'));
td3Agent = S_ag.td3Agent;
if isprop(td3Agent, 'UseExplorationPolicy')
    td3Agent.UseExplorationPolicy = false;
end
assignin('base', 'td3Agent', td3Agent);

% 2. Run 9-point dynamic validation -> saves results/figures/td3_validation.png
td3_validate(figDir);
valCsvInFig = fullfile(figDir, 'td3_validation_summary.csv');
if isfile(valCsvInFig)
    movefile(valCsvInFig, fullfile(resDir, 'td3_validation_summary.csv'), 'f');
end

% 3. Generate 3-panel 11-run benchmark chart directly from results/experiments_summary.csv
csvPath = fullfile(resDir, 'experiments_summary.csv');
assert(isfile(csvPath), 'Missing results/experiments_summary.csv.');
T = readtable(csvPath);

order = {'td3_s2','td3_s1','td3_s3','ddpg_s1','td3_paper_hist','td3_paper', ...
         'td3_paper_roc','td3_wide_090_120','td3_wide_080_130','td3_step150','td3_s1_on_step150'};
[~, idx] = ismember(order, T.run);
T = T(idx(idx > 0), :);
n = height(T);
y = 1:n;

labels = {'td3\_s2 (Best Seed)','td3\_s1 (Seed 1)','td3\_s3 (Seed 3)','ddpg\_s1 (DDPG)', ...
          'td3\_paper\_hist','td3\_paper (500 ep)','td3\_paper\_roc','td3\_wide\_090\_120', ...
          'td3\_wide\_080\_130','td3\_step150 (Retrained)','td3\_s1\_on\_step150'};
fw = {'normal', 'bold'};

fig = figure('Visible', 'off', 'Color', 'w', 'Position', [40 50 1750 760]);
tl = tiledlayout(1, 3, 'TileSpacing', 'loose', 'Padding', 'compact');
title(tl, 'TD3-Based Voltage Regulation of the IEEE 9-Bus Power System using Generator Excitation Control', ...
      'FontWeight', 'bold', 'FontSize', 13);
subtitle(tl, '11-Run Benchmark | 3-Seed TD3 Mean: 49.0% Random-Load Recovery (vs. 35.0% Fixed-Vref), 2.3 s Mean Settle Time, 0/300 Collapses', ...
         'FontSize', 9.5, 'Color', [0.25 0.30 0.38]);

% Panel A: Clean 4-Bar Comparison (omits repetitive 0% ablation bars)
ax1 = nexttile; hold(ax1, 'on');
s2Idx = find(strcmp(T.run, 'td3_s2'), 1);
s1Idx = find(strcmp(T.run, 'td3_s1'), 1);
s3Idx = find(strcmp(T.run, 'td3_s3'), 1);

aVals  = [T.rec_of_100(s2Idx), T.rec_of_100(s1Idx), T.rec_of_100(s3Idx), T.fixedVref_rec_of_100(s1Idx)];
a20    = [T.rec_of_20(s2Idx),  T.rec_of_20(s1Idx),  T.rec_of_20(s3Idx),  NaN];
aNames = {'TD3 Seed 2\n(Best Seed)', 'TD3 Seed 1\n(Default)', 'TD3 Seed 3\n(Default)', 'Fixed-Vref\nBaseline'};
aCols  = [0.11 0.31 0.78; 0.15 0.39 0.92; 0.23 0.51 0.96; 0.60 0.65 0.72];

for k = 1:4
    bar(ax1, k, aVals(k), 0.50, 'FaceColor', aCols(k,:), 'EdgeColor', 'k', 'LineWidth', 0.7);
end
td3Mean = mean(aVals(1:3));
hMean = yline(ax1, td3Mean, '--', 'Color', [0.05 0.46 0.42], 'LineWidth', 1.4);
hBase = yline(ax1, aVals(4), ':',  'Color', [0.25 0.28 0.35], 'LineWidth', 1.3);

yOff = [1.5, 6.2, 1.5, 1.5];
for k = 1:4
    if k <= 3
        lbl = sprintf('%d%%\n(%d/20)', aVals(k), a20(k));
    else
        lbl = sprintf('%d%%', aVals(k));
    end
    text(ax1, k, aVals(k) + yOff(k), lbl, 'HorizontalAlignment', 'center', ...
         'VerticalAlignment', 'bottom', 'FontWeight', 'bold', 'FontSize', 8.8);
end

text(ax1, 2.5, 84, sprintf(['All 8 ablation variants scored 0/100 on strict\n' ...
     '[0.95, 1.05] p.u. recovery due to upper-band\n' ...
     'overshoot (>1.05 p.u.) or +150 MVar spread.']), ...
     'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', 'FontAngle', 'italic', 'FontSize', 8.0, ...
     'BackgroundColor', [0.97 0.98 0.99], 'EdgeColor', [0.65 0.70 0.76], 'Margin', 5);

xticks(ax1, 1:4); xticklabels(ax1, aNames);
xlim(ax1, [0.35 4.65]); ylim(ax1, [0 92]); grid(ax1, 'on');
ylabel(ax1, 'Recovered Scenarios out of 100 Randomized Loads (%)');
title(ax1, 'A. In-Band Recovery (100 Random Loads)');
legend(ax1, [hMean, hBase], ...
       {sprintf('TD3 3-Seed Mean (%.1f%%)', td3Mean), sprintf('Fixed-Vref Baseline (%.1f%%)', aVals(4))}, ...
       'Location', 'northoutside', 'NumColumns', 1, 'FontSize', 8.0);

% Panel B: Post-Step Bus Voltage Envelope (All 11 Runs)
ax2 = nexttile; hold(ax2, 'on');
hBand  = patch(ax2, [0.95 1.05 1.05 0.95], [0.3 0.3 n+0.7 n+0.7], [0.84 0.96 0.88], ...
               'EdgeColor', 'none', 'FaceAlpha', 0.75);
xline(ax2, [0.95 1.05], '--', 'Color', [0.10 0.52 0.25], 'LineWidth', 1.2);
hNadir = xline(ax2, 0.924, ':', 'Color', [0.25 0.28 0.35], 'LineWidth', 1.3);
hPass  = plot(ax2, nan, nan, '-o', 'Color', [0.05 0.46 0.42], 'MarkerFaceColor', [0.05 0.46 0.42], 'LineWidth', 2.4, 'MarkerSize', 5);
hFail  = plot(ax2, nan, nan, '-o', 'Color', [0.82 0.15 0.15], 'MarkerFaceColor', [0.82 0.15 0.15], 'LineWidth', 2.4, 'MarkerSize', 5);

for i = 1:n
    val = T.recovered_nominal(i);
    if iscell(val), val = val{1}; end
    if ischar(val) || isstring(val)
        isPass = strcmpi(string(val), 'true') || strcmp(string(val), '1');
    else
        isPass = logical(val);
    end
    c = [0.82 0.15 0.15];
    if isPass, c = [0.05 0.46 0.42]; end
    plot(ax2, [T.minV_after_1s(i) T.maxV_after_step(i)], [y(i) y(i)], '-o', ...
         'Color', c, 'MarkerFaceColor', c, 'LineWidth', 2.5, 'MarkerSize', 5);
    text(ax2, T.maxV_after_step(i) + 0.008, y(i), ...
         sprintf('[%.3f, %.3f]', T.minV_after_1s(i), T.maxV_after_step(i)), ...
         'FontSize', 8.3, 'FontWeight', fw{isPass + 1});
end
set(ax2, 'YDir', 'reverse');
yticks(ax2, y); yticklabels(ax2, labels);
xlim(ax2, [0.88 1.34]); ylim(ax2, [0.3 n+0.7]); grid(ax2, 'on');
xlabel(ax2, 'Post-Step Bus Voltage Envelope [Min V > 1 s, Max V] (p.u.)');
title(ax2, 'B. Post-Step Bus Voltage Envelope (All 11 Runs)');
legend(ax2, [hBand, hPass, hFail, hNadir], ...
       {'Safe Band [0.95, 1.05 p.u.]', 'Nominal Pass (In-Band)', 'Band Violation (Over/Under)', 'Fixed-Vref Nadir (0.924 p.u.)'}, ...
       'Location', 'northoutside', 'NumColumns', 2, 'FontSize', 8.0);

% Panel C: Reactive Support dQ & Settling Time
ax3 = nexttile; hold(ax3, 'on');
hOpt     = patch(ax3, [68 76 76 68], [0.3 0.3 n+0.7 n+0.7], [0.84 0.96 0.88], ...
                 'EdgeColor', 'none', 'FaceAlpha', 0.75);
hBarPass = barh(ax3, nan, nan, 'FaceColor', [0.05 0.46 0.42], 'EdgeColor', 'none');
hBarFail = barh(ax3, nan, nan, 'FaceColor', [0.82 0.15 0.15], 'EdgeColor', 'none');

for i = 1:n
    val = T.recovered_nominal(i);
    if iscell(val), val = val{1}; end
    if ischar(val) || isstring(val)
        isPass = strcmpi(string(val), 'true') || strcmp(string(val), '1');
    else
        isPass = logical(val);
    end
    c = [0.82 0.15 0.15];
    if isPass
        c = [0.05 0.46 0.42];
        stStr = sprintf('Pass (%.1f s)', T.settle_s(i));
    else
        stStr = 'No Settle (NaN)';
    end
    barh(ax3, y(i), T.dQ_G2G3_Mvar(i), 0.56, 'FaceColor', c, 'EdgeColor', 'none');
    text(ax3, T.dQ_G2G3_Mvar(i) + 3.5, y(i), ...
         sprintf('%+.1f MVar | %s', T.dQ_G2G3_Mvar(i), stStr), ...
         'FontSize', 8.3, 'FontWeight', fw{isPass + 1});
end
set(ax3, 'YDir', 'reverse');
yticks(ax3, y); yticklabels(ax3, []);
xlim(ax3, [0 315]); ylim(ax3, [0.3 n+0.7]); grid(ax3, 'on');
xlabel(ax3, 'Generator G2+G3 Reactive Power Injection \\DeltaQ (MVar)');
title(ax3, 'C. Reactive Support \\DeltaQ & Settling Time');
legend(ax3, [hOpt, hBarPass, hBarFail], ...
       {'Balanced Support (~70–75 MVar)', 'Nominal Recovery (<= 3.0 s)', 'Over/Under-Compensation'}, ...
       'Location', 'northoutside', 'NumColumns', 2, 'FontSize', 8.0);

exportgraphics(fig, fullfile(figDir, 'experiments_summary.png'), 'Resolution', 300);
close(fig);
fprintf('Generated td3_validation.png and experiments_summary.png in %s\\n', figDir);
end
