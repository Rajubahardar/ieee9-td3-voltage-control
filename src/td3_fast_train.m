function td3_fast_train(nEp, useParallel, algo, runTest)
% TD3_FAST_TRAIN  Fast TD3 training WITHOUT Simulink (same grid, same reward), resumable.
%
%   td3_fast_train            train 1000 episodes (resumes from td3_agent.mat if it exists)
%   td3_fast_train(500)       train 500 more episodes
%   td3_fast_train(500,false) same, without the parallel pool
%   td3_fast_train(1000,true,'ddpg',false)   DDPG instead of TD3, no Simulink test at the end
%
%   Needs td3_ieee9_build.m in the same folder (it provides the grid and reward).
%   Saves td3_agent.mat (the same file td3_ieee9_build('test') uses).
%   Run it again later: it continues from the saved agent, so the second run starts
%   where the first stopped and the pool is reused if it is still open.

if nargin < 1 || isempty(nEp), nEp = 1000; end
if nargin < 2 || isempty(useParallel), useParallel = true; end
if nargin < 3 || isempty(algo), algo = 'td3'; end
if nargin < 4 || isempty(runTest), runTest = true; end
algo = lower(algo);
for f = {'rlTD3Agent', 'rlDDPGAgent', 'rlFunctionEnv', 'td3_ieee9_build'}
    if exist(f{1}) == 0 %#ok<EXIST>
        error('%s not found. Keep td3_ieee9_build.m in the same folder and install Reinforcement Learning Toolbox.', f{1});
    end
end
P = td3_ieee9_build('params');

obsInfo = rlNumericSpec([P.numObs 1]);  obsInfo.Name = 'obs';
actInfo = rlNumericSpec([P.numAct 1], 'LowerLimit', P.Vref_min, 'UpperLimit', P.Vref_max);
actInfo.Name = 'Vref';
env = rlFunctionEnv(obsInfo, actInfo, @fastStep, @fastReset);

% ---- agent: resume if saved, else new --------------------------------
agentFile = fullfile(pwd, 'td3_agent.mat');       % full path: never picks up another folder's agent
if exist(agentFile, 'file')
    S = load(agentFile);
    agent = S.td3Agent;
    fprintf('Resuming from %s\n', agentFile);
else
    if strcmp(algo, 'ddpg'), agent = makeDDPG(P, obsInfo, actInfo);
    else,                    agent = makeAgent(P, obsInfo, actInfo); end
    fprintf('Starting a new %s agent\n', upper(algo));
end

% ---- training options -------------------------------------------------
% ---- training options -------------------------------------------------
opts = rlTrainingOptions('MaxEpisodes', nEp, 'MaxStepsPerEpisode', P.Nsteps, ...
    'ScoreAveragingWindowLength', 20, 'StopTrainingCriteria', 'EpisodeCount', ...
    'Plots', 'training-progress', 'Verbose', false);
try
    opts.SaveAgentCriteria = 'EpisodeCount';
    opts.SaveAgentValue = 100;                       % checkpoint every 100 episodes
    opts.SaveAgentDirectory = 'savedAgents';
catch
end

% ---- parallel pool (reused if already open) ---------------------------
usePar = false;
if useParallel && exist('parpool', 'file') == 2 && license('test', 'Distrib_Computing_Toolbox')
    try
        pool = gcp('nocreate');
        if isempty(pool)
            nW = min(4, feature('numcores'));
            pool = parpool('Processes', nW, 'IdleTimeout', Inf);
        end
        addAttachedFiles(pool, {which('td3_ieee9_build'), which('td3_fast_train'), which('td3_configs')});
        opts.UseParallel = true;
        opts.ParallelizationOptions.Mode = 'async';
        opts.ParallelizationOptions.DataToSendFromWorkers = 'experiences';
        opts.ParallelizationOptions.StepsUntilDataIsSent = P.Nsteps;
        usePar = true;
        fprintf('Parallel pool: %d workers\n', pool.NumWorkers);
    catch ME
        warning('Parallel pool not used (%s). Training on one core.', ME.message);
    end
else
    fprintf('Training on one core (no Parallel Computing Toolbox or switched off).\n');
end

% ---- train ------------------------------------------------------------
fprintf('Training up to %d episodes ... (the Stop button in the plot window is safe)\n', nEp);
t0 = tic;
stats = train(agent, env, opts); %#ok<NASGU>
fprintf('Training time: %.1f min%s\n', toc(t0) / 60, ternary(usePar, ' (parallel)', ''));

td3Agent = agent; %#ok<NASGU>
save(agentFile, 'td3Agent');
save(fullfile(pwd, 'td3_train_stats.mat'), 'stats');
if runTest, assignin('base', 'td3Agent', agent); end
fprintf('Saved %s\n', agentFile);

% ---- test with the Simulink model, if it exists -----------------------
if runTest
    try
        td3_ieee9_build('test');
    catch ME
        fprintf(['Test plot skipped (%s).\nRun td3_ieee9_build once to create the Simulink model, ' ...
            'then td3_ieee9_build(''test'').\n'], ME.message);
    end
end
end

%% ------------------------------------------------------------------------
function agent = makeAgent(P, obsInfo, actInfo)
% TD3 agent. Every option is changed ELEMENT BY ELEMENT on the options the agent already
% has (TD3 has 2 critics), so no option array ends up with the wrong length.
init  = rlAgentInitializationOptions('NumHiddenUnit', P.hidden);
agent = rlTD3Agent(obsInfo, actInfo, init);
opt   = agent.AgentOptions;
span  = P.Vref_max - P.Vref_min;

opt.SampleTime             = P.Ts;
opt.DiscountFactor         = P.gamma;
opt.MiniBatchSize          = P.batch;
opt.ExperienceBufferLength = P.buf;
opt.TargetSmoothFactor     = P.tau;
opt.PolicyUpdateFrequency  = 2;

% exploration noise: starts wide, decays to a small value (Min is set FIRST)
sd0 = 0.3 * span; sdMin = 0.05 * span;   % relative to the action range
opt.ExplorationModel.StandardDeviationMin       = sdMin;
opt.ExplorationModel.StandardDeviation          = sd0;     % must be > Min, or it never decays
opt.ExplorationModel.StandardDeviationDecayRate = 5e-5;    % must be > 0

sdT = P.sigma_target * span;
opt.TargetPolicySmoothModel.StandardDeviationMin = min(0.01, sdT);
opt.TargetPolicySmoothModel.StandardDeviation    = sdT;
opt.TargetPolicySmoothModel.LowerLimit = -P.clip_target * span;
opt.TargetPolicySmoothModel.UpperLimit =  P.clip_target * span;

for i = 1:numel(opt.ActorOptimizerOptions),  opt.ActorOptimizerOptions(i).LearnRate  = P.lr_actor;  end
for i = 1:numel(opt.CriticOptimizerOptions), opt.CriticOptimizerOptions(i).LearnRate = P.lr_critic; end

agent.AgentOptions = opt;
end

%% ------------------------------------------------------------------------
function agent = makeDDPG(P, obsInfo, actInfo)
% DDPG agent with the same networks size, discount, buffer and learning rates as the TD3 agent.
% Noise option names differ between releases (NoiseOptions / ExplorationModel), so both are tried.
init  = rlAgentInitializationOptions('NumHiddenUnit', P.hidden);
agent = rlDDPGAgent(obsInfo, actInfo, init);
opt   = agent.AgentOptions;
span  = P.Vref_max - P.Vref_min;
opt.SampleTime             = P.Ts;
opt.DiscountFactor         = P.gamma;
opt.MiniBatchSize          = P.batch;
opt.ExperienceBufferLength = P.buf;
opt.TargetSmoothFactor     = P.tau;
done = false;
for fld = {'NoiseOptions', 'ExplorationModel'}
    if done, break, end
    try
        opt.(fld{1}).StandardDeviationMin       = 0.05 * span;
        opt.(fld{1}).StandardDeviation          = 0.3 * span;
        opt.(fld{1}).StandardDeviationDecayRate = 5e-5;
        done = true;
    catch
    end
end
if ~done, warning('DDPG noise options not set: default exploration noise is used.'); end
try
    for i = 1:numel(opt.ActorOptimizerOptions),  opt.ActorOptimizerOptions(i).LearnRate  = P.lr_actor;  end
    for i = 1:numel(opt.CriticOptimizerOptions), opt.CriticOptimizerOptions(i).LearnRate = P.lr_critic; end
catch
    warning('DDPG learning rates not set: default rates are used.');
end
agent.AgentOptions = opt;
end

%% ------------------------------------------------------------------------
function [obs, S] = fastReset()
P = td3_ieee9_build('params');
S.ls = P.ls_min + (P.ls_max - P.ls_min) * rand;   % random load level 80..120 %
S.x  = P.x0;
S.k  = 0;
y = td3_ieee9_build('measure', [S.x; 0; S.ls]);
V = y(1:9);
S.Vprev = V;
obs = [V; zeros(9, 1)];
end

function [obs, r, done, S] = fastStep(a, S)
P = td3_ieee9_build('params');
a = min(max(double(a(:)), P.Vref_min), P.Vref_max);
S.x = td3_ieee9_build('step', [S.x; a; S.k * P.Ts; S.ls]);   % one control step
S.k = S.k + 1;
t = S.k * P.Ts;
y  = td3_ieee9_build('measure', [S.x; t; S.ls]);
V  = y(1:9);
dv = V - S.Vprev;
S.Vprev = V;
rd = td3_ieee9_build('reward', [V; dv; a; t]);
r = rd(1);
done = (rd(2) > 0.5) || (S.k >= P.Nsteps);
obs = [V; dv];
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
