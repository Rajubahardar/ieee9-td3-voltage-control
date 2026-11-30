function T = td3_experiments(which, nEp, useParallel)
% TD3_EXPERIMENTS  Runs the "next steps" experiments and builds one results table.
%
%   td3_experiments('smoke')    3 episodes per run, no pool: checks that every code path works (do this first)
%   td3_experiments('seeds')    TD3 seeds 1-3  (seed 1 = your existing td3_agent.mat, only evaluated)
%   td3_experiments('ddpg')     DDPG on the same model
%   td3_experiments('step150')  existing agent tested at +150 Mvar, plus an agent trained at +150 Mvar
%   td3_experiments('wide')     TD3 trained with action ranges 0.90-1.20 and 0.80-1.30
%   td3_experiments('reward')   TD3 with the paper-style rewards (3 variants)
%   td3_experiments('all')      everything above
%   td3_experiments(which, nEp, useParallel)   nEp default 1000, useParallel default true
%
%   Run it from the folder that holds td3_agent.mat and the other .m files.
%   Each run lives in runs\<name>\ (agent, stats, metrics). Finished runs are skipped, so you can
%   stop and run the same command again. Your original td3_agent.mat is never changed.
%   Output: runs\experiments_summary.csv and runs\experiments_summary.png

if nargin < 1 || isempty(which), which = 'seeds'; end
if nargin < 2 || isempty(nEp), nEp = 1000; end
if nargin < 3 || isempty(useParallel), useParallel = true; end
root = 'runs';
if strcmpi(which, 'smoke'), which = 'all'; nEp = 3; useParallel = false; root = 'runs_smoke'; end

startDir = pwd;
buildDir = fileparts(which_file('td3_ieee9_build'));
if isempty(buildDir), error('td3_ieee9_build.m not found. Run this from the project folder.'); end
addpath(buildDir);
cleanupObj = onCleanup(@() resetCfg());              % always restore the normal settings
existingAgent = fullfile(startDir, 'td3_agent.mat');

specs = get_specs();
if strcmpi(which, 'all')
    sel = 1:numel(specs);
else
    sel = find(arrayfun(@(s) any(strcmp(s.group, which)), specs));
    if isempty(sel), error('Unknown group "%s".', which); end
end
sel = sel(:)';          % row vector: the loop must take one run at a time

rows = {};
for i = sel
    S = specs(i);
    runDir = fullfile(startDir, root, S.name);
    if ~exist(runDir, 'dir'), mkdir(runDir); end
    metFile = fullfile(runDir, 'metrics.mat');
    if exist(metFile, 'file')
        L = load(metFile); rows{end+1} = L.M; %#ok<AGROW>
        fprintf('[%s] already done, skipped.\n', S.name);
        continue
    end
    fprintf('\n=============== %s  (config %s, %s) ===============\n', S.name, S.cfg, upper(S.algo));
    try
        set_cfg(S.cfg);
        if S.useExisting
            agentFile = existingAgent;
            if ~exist(agentFile, 'file'), error('td3_agent.mat not found in %s', startDir); end
            nTrained = NaN;
        else
            agentFile = fullfile(runDir, 'td3_agent.mat');
            if ~exist(agentFile, 'file')
                old = cd(runDir); back = onCleanup(@() cd(old));
                rng(S.seed);
                td3_fast_train(nEp, useParallel, S.algo, false);
                clear back
            end
            nTrained = nEp;
        end
        L = load(agentFile); agent = L.td3Agent;
        try, agent.UseExplorationPolicy = false; catch, end
        P = td3_ieee9_build('params');
        M = evaluate(P, agent, 100);
        M.name = S.name; M.cfg = S.cfg; M.algo = S.algo; M.seed = S.seed; M.episodes = nTrained;
        save(metFile, 'M');
        rows{end+1} = M; %#ok<AGROW>
        fprintf('[%s] recovered at nominal load: %d | random loads %d/20, %d/100 (fixed Vref %d/100) | min V %.3f | max V %.3f\n', ...
            S.name, M.recovered, M.rec20, M.rec100, M.base100, M.minV, M.maxV);
    catch ME
        fprintf(2, '[%s] FAILED: %s\n', S.name, ME.message);
        cd(startDir);
    end
end
if isempty(rows), T = table(); return, end

% ---- summary table ----------------------------------------------------
for i = 1:numel(rows)
    M = rows{i};
    Ti = table({M.name}, {M.algo}, {M.cfg}, M.seed, M.episodes, M.recovered, M.tSet, M.minV, M.maxV, ...
        M.dQ, M.collapsed, M.rec20, M.rec100, M.crash100, M.base100, ...
        'VariableNames', {'run', 'algo', 'config', 'seed', 'episodes', 'recovered_nominal', 'settle_s', ...
        'minV_after_1s', 'maxV_after_step', 'dQ_G2G3_Mvar', 'collapsed_nominal', 'rec_of_20', ...
        'rec_of_100', 'crashes_of_100', 'fixedVref_rec_of_100'});
    if i == 1, T = Ti; else, T = [T; Ti]; end %#ok<AGROW>
end
writetable(T, fullfile(startDir, root, 'experiments_summary.csv'));
disp(T);

% seed spread
k = ismember(T.run, {'td3_s1', 'td3_s2', 'td3_s3'});
if nnz(k) >= 2
    fprintf('\nTD3 seed spread over %d runs (min / mean / max):\n', nnz(k));
    fprintf('  random loads recovered of 100 : %d / %.1f / %d   (fixed Vref: %d)\n', min(T.rec_of_100(k)), mean(T.rec_of_100(k)), max(T.rec_of_100(k)), T.fixedVref_rec_of_100(find(k, 1)));
    fprintf('  settle time (s)               : %.1f / %.1f / %.1f   (NaN = never settled)\n', min(T.settle_s(k)), mean(T.settle_s(k), 'omitnan'), max(T.settle_s(k)));
    fprintf('  lowest voltage after 1 s      : %.3f / %.3f / %.3f\n', min(T.minV_after_1s(k)), mean(T.minV_after_1s(k)), max(T.minV_after_1s(k)));
end

% bar chart of robustness
fig = figure('Color', 'w', 'Position', [80 80 1000 460]);
Y = [T.rec_of_100, T.fixedVref_rec_of_100];
if size(Y, 1) == 1, Y = [Y; nan(1, 2)]; end      % bar() needs 2+ rows to make grouped bars
b = bar(Y); grid on; xlim([0.5 height(T) + 0.5]);
b(1).FaceColor = [0.2 0.45 0.8]; b(2).FaceColor = [0.7 0.7 0.7];
set(gca, 'XTick', 1:height(T), 'XTickLabel', strrep(T.run, '_', '\_'), 'XTickLabelRotation', 30);
ylabel('random load levels recovered (of 100)'); legend('agent', 'fixed Vref (same scenario)', 'Location', 'best');
title('Recovery inside 0.95-1.05 p.u. from 3 s after the step');
try, exportgraphics(fig, fullfile(startDir, root, 'experiments_summary.png'), 'Resolution', 150); catch, end
fprintf('\nSaved %s and .png\n', fullfile(startDir, root, 'experiments_summary.csv'));
end

%% ------------------------------------------------------------------------
function specs = get_specs()
mk = @(name, cfg, algo, seed, existing, group) struct('name', name, 'cfg', cfg, 'algo', algo, ...
    'seed', seed, 'useExisting', existing, 'group', {group});
specs = [
    mk('td3_s1',            'default',    'td3',  1, true,  {'seeds'})
    mk('td3_s2',            'default',    'td3',  2, false, {'seeds'})
    mk('td3_s3',            'default',    'td3',  3, false, {'seeds'})
    mk('ddpg_s1',           'default',    'ddpg', 1, false, {'ddpg'})
    mk('td3_s1_on_step150', 'step150',    'td3',  1, true,  {'step150'})
    mk('td3_step150',       'step150',    'td3',  1, false, {'step150'})
    mk('td3_wide_090_120',  'wide1',      'td3',  1, false, {'wide'})
    mk('td3_wide_080_130',  'wide2',      'td3',  1, false, {'wide'})
    mk('td3_paper',         'paper',      'td3',  1, false, {'reward'})
    mk('td3_paper_roc',     'paper_roc',  'td3',  1, false, {'reward'})
    mk('td3_paper_hist',    'paper_hist', 'td3',  1, false, {'reward'})
    ];
end

function set_cfg(cfg)
% switch the settings of td3_ieee9_build; pool workers read them when they start, so close the pool
if exist('gcp', 'file') == 2
    try, p = gcp('nocreate'); if ~isempty(p), delete(p); end, catch, end
end
setenv('TD3_CFG', cfg);
clear td3_ieee9_build            % the settings are cached inside the function
end

function resetCfg()
setenv('TD3_CFG', '');
clear td3_ieee9_build
end

function p = which_file(f)
p = which(f);
end

%% ------------------------------------------------------------------------
function M = evaluate(P, agent, nR)
lo = 0.95; hi = 1.05; tD = P.t_dist;
inBand = @(R) all(all(R.V(:, R.t >= tD + 3) >= lo & R.V(:, R.t >= tD + 3) <= hi));
A = rollout(P, agent, 1.0);
B = rollout(P, [],    1.0);
M.recovered = inBand(A);
M.tSet      = settle(A.t, A.V, tD, lo, hi);
M.minV      = min(A.V(:, A.t >= tD + 1), [], 'all');
M.maxV      = max(A.V(:, A.t >= tD), [], 'all');
M.dQ        = (sum(A.Qg(2:3, A.t == 10)) - sum(A.Qg(2:3, A.t == tD - 1))) * 100;   % Mvar
M.collapsed = A.done;
M.fixedRecovered = inBand(B);
rng(1);                                  % the first 20 loads are the same as in td3_validate
okA = false(nR, 1); okB = okA; crash = okA;
for i = 1:nR
    ls = P.ls_min + (P.ls_max - P.ls_min) * rand;
    Ai = rollout(P, agent, ls); Bi = rollout(P, [], ls);
    okA(i) = inBand(Ai); okB(i) = inBand(Bi); crash(i) = Ai.done;
end
M.rec20 = sum(okA(1:20)); M.rec100 = sum(okA); M.crash100 = sum(crash);
M.base20 = sum(okB(1:20)); M.base100 = sum(okB);
end

function R = rollout(P, agent, ls)
% One episode, same equations as the Simulink model (copy of the helper in td3_validate). agent = [] -> fixed Vref.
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
ok = all(V >= lo & V <= hi, 1);
ts = NaN;
for i = find(t >= tD)
    if all(ok(i:end)), ts = t(i) - tD; return; end
end
end
