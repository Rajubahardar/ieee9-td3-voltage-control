function varargout = td3_ieee9_build(mode, arg)
% TD3_IEEE9_BUILD  One-file builder for "TD3 voltage regulation of the IEEE 9-bus system".
%
%   td3_ieee9_build            builds the Simulink model (colour-coded subsystems), creates the
%                              TD3 agent and environment, runs a SHORT smoke training (10 episodes),
%                              tests the agent and plots it against the fixed-Vref baseline.
%   td3_ieee9_build('train')   FULL training (2000 episodes), saves td3_agent.mat, then tests.
%   td3_ieee9_build('train',N) training with N episodes (resumes from td3_agent.mat if it exists).
%   td3_ieee9_build('test')    tests the saved agent and plots the comparison.
%   td3_ieee9_build('baseline') plots ONLY the fixed-Vref grid (no agent, no toolboxes needed): quick check.
%
%   After editing nb9_data run   clear td3_ieee9_build   (the settings are cached).
%
%   Needs: Simulink and Reinforcement Learning Toolbox (+ Deep Learning Toolbox).
%   Does NOT need Simscape Electrical: the grid is a reduced-order model written as equations
%   (one-axis generators, IEEE type-1 style exciter, constant-impedance loads), see nb9_data below.
%   Keep this file in the Current Folder and do not rename it: the Simulink blocks call it by name.
%
%   All settings are in the function nb9_data (bottom of this file).

if nargin < 1, mode = 'build'; end
if nargin < 2, arg = []; end
switch lower(mode)
    case 'build',   build_all();
    case 'train',   train_full(arg);
    case 'test',    test_agent();
    case 'baseline', baseline_plot();
    case 'measure', varargout{1} = blk_measure(arg);
    case 'step',    varargout{1} = blk_step(arg);
    case 'reward',  varargout{1} = blk_reward(arg);
    case 'reset',   varargout{1} = reset_fcn(arg);
    case 'params',  varargout{1} = nb9_data();
    case 'makeagent', varargout{1} = make_agent(nb9_data(), arg{1}, arg{2});
    otherwise
        error('td3_ieee9_build: unknown mode "%s". Use build, train, test.', mode);
end
end

%% ======================================================================
%  PART 1: BUILD EVERYTHING
%% ======================================================================
function build_all()
P = nb9_data();
fprintf('\n=== TD3 / IEEE 9-bus builder ===\n');
need = {'rlTD3Agent','rlSimulinkEnv','new_system'};
for i = 1:numel(need)
    if exist(need{i}) == 0 %#ok<EXIST>   % no 'file' option: new_system is a built-in, not a file
        error('Required function %s not found. Install Simulink and Reinforcement Learning Toolbox (type ver).', need{i});
    end
end
push_vars(P);

% --- 1. quick numerical self-check of the grid equations --------------
Z = nb9_zmat(P, 1, false);
dx = nb9_deriv(P, Z, P.x0, P.Vref0);
fprintf('Grid self-check: max |dx/dt| at the start = %.2e (should be ~0)\n', max(abs(dx)));
R0 = replay(P, [], 10);
iEnd = find(R0.t < 4.99, 1, 'last');
fprintf('Baseline (fixed Vref): Bus 8 = %.3f p.u. before the step, min after = %.3f, end = %.3f p.u.\n', ...
    R0.V(8, iEnd), min(R0.V(8, R0.t >= 5)), R0.V(8, end));

% --- 2. Simulink model ------------------------------------------------
build_model(P);

% --- 3. agent and environment ----------------------------------------
[env, obsInfo, actInfo] = make_env(P);
agent = make_agent(P, obsInfo, actInfo);
assignin('base', 'td3Agent', agent);
assignin('base', 'env', env);
try
    set_param([P.mdl '/RL Agent'], 'Agent', 'td3Agent');
catch
    warning('Could not set the Agent parameter. Double-click the RL Agent block and type td3Agent.');
end
try
    set_param(P.mdl, 'SimulationCommand', 'update');
    fprintf('Model compiled without errors.\n');
catch ME
    warning('Model update reported a problem:\n%s', ME.message);
end
save_system(P.mdl);

% --- 4. smoke training (short) ---------------------------------------
fprintf('\nSmoke training: 10 episodes, only to prove that everything runs ...\n');
opts = rlTrainingOptions('MaxEpisodes', 10, 'MaxStepsPerEpisode', P.Nsteps, ...
    'ScoreAveragingWindowLength', 5, 'Plots', 'none', 'Verbose', true);
try
    train(agent, env, opts);
catch ME
    warning('Smoke training failed:\n%s', ME.message);
end
td3Agent = agent; %#ok<NASGU>
save('td3_agent.mat', 'td3Agent');
assignin('base', 'td3Agent', agent);

% --- 5. test and plot -------------------------------------------------
try
    test_agent();
catch ME
    warning('Test run failed:\n%s', ME.message);
end

fprintf('\n=== DONE. Model: %s.slx ===\n', P.mdl);
fprintf('FULL TRAINING (2000 episodes), type in the Command Window:\n\n');
fprintf('      td3_ieee9_build(''train'')\n\n');
fprintf('Other options:  td3_ieee9_build(''train'', 500)   500 episodes\n');
fprintf('                td3_ieee9_build(''test'')           test the saved agent again\n\n');
end

function push_vars(P)
assignin('base', 'Ts',        P.Ts);
assignin('base', 'Tstop',     P.Tstop);
assignin('base', 'x0',        P.x0);
assignin('base', 'V0abs',     abs(P.V0));
assignin('base', 'a0',        P.Vref0(2:3));
assignin('base', 'loadScale', 1.0);
end

%% ----------------------------------------------------------------------
%  Simulink model construction
%% ----------------------------------------------------------------------
function build_model(P)
mdl = P.mdl;
fname = 'td3_ieee9_build';
if bdIsLoaded(mdl), close_system(mdl, 0); end
new_system(mdl);
open_system(mdl);
set_param(mdl, 'SolverType', 'Fixed-step', 'Solver', 'FixedStepDiscrete', ...
    'FixedStep', 'Ts', 'StopTime', 'Tstop');

% colours (R G B)
cScen  = [1.00 0.78 0.45];   % orange
cGrid  = [0.62 0.80 1.00];   % light blue
cObs   = [0.65 0.92 0.65];   % green
cRew   = [1.00 0.70 0.75];   % pink
cAgent = [1.00 0.92 0.45];   % yellow
cMisc  = [0.82 0.74 0.96];   % lilac
cScope = [0.85 0.85 0.85];   % grey

% ---- Subsystem 1: Scenario (clock and load scale) --------------------
s = new_sub(mdl, 'Scenario', [40 60 200 140], cScen, {}, {'t', 'ls'}, ...
    ['Scenario' char(10) 'clock + load scale']);
add_block('simulink/Sources/Digital Clock', [s '/Clock'], 'SampleTime', 'Ts', 'Position', [120 40 190 70]);
add_block('simulink/Sources/Constant', [s '/LoadScale'], 'Value', 'loadScale', 'Position', [120 110 190 140]);
colour(s, 'Clock', cScen); colour(s, 'LoadScale', cScen);
add_line(s, 'Clock/1', 't/1', 'autorouting', 'on');
add_line(s, 'LoadScale/1', 'ls/1', 'autorouting', 'on');

% ---- Subsystem 2: IEEE 9-bus grid ------------------------------------
s = new_sub(mdl, 'IEEE9_Grid', [330 40 520 170], cGrid, {'a', 't', 'ls'}, {'V', 'Qg'}, ...
    ['IEEE 9-bus grid' char(10) '3 generators, 6 lines, 3 loads']);
add_block('simulink/Discrete/Unit Delay', [s '/X_state'], 'InitialCondition', 'x0', ...
    'SampleTime', 'Ts', 'Position', [120 200 170 240]);
add_block('simulink/Signal Routing/Mux', [s '/Mux_meas'], 'Inputs', '3', 'DisplayOption', 'bar', ...
    'Position', [220 40 225 120]);
add_interp(s, 'Measure', [270 60 400 100], [fname '(''measure'',u)'], 12);
add_block('simulink/Signal Routing/Demux', [s '/Demux_meas'], 'Outputs', '[9 3]', ...
    'DisplayOption', 'bar', 'Position', [450 50 455 130]);
add_block('simulink/Signal Routing/Mux', [s '/Mux_step'], 'Inputs', '4', 'DisplayOption', 'bar', ...
    'Position', [220 180 225 280]);
add_interp(s, 'Step', [270 210 400 250], [fname '(''step'',u)'], 12);
for b = {'X_state', 'Mux_meas', 'Measure', 'Demux_meas', 'Mux_step', 'Step'}
    colour(s, b{1}, lighter(cGrid));
end
add_line(s, 'X_state/1', 'Mux_meas/1', 'autorouting', 'on');
add_line(s, 't/1',  'Mux_meas/2', 'autorouting', 'on');
add_line(s, 'ls/1', 'Mux_meas/3', 'autorouting', 'on');
add_line(s, 'Mux_meas/1', 'Measure/1', 'autorouting', 'on');
add_line(s, 'Measure/1', 'Demux_meas/1', 'autorouting', 'on');
add_line(s, 'Demux_meas/1', 'V/1',  'autorouting', 'on');
add_line(s, 'Demux_meas/2', 'Qg/1', 'autorouting', 'on');
add_line(s, 'X_state/1', 'Mux_step/1', 'autorouting', 'on');
add_line(s, 'a/1',  'Mux_step/2', 'autorouting', 'on');
add_line(s, 't/1',  'Mux_step/3', 'autorouting', 'on');
add_line(s, 'ls/1', 'Mux_step/4', 'autorouting', 'on');
add_line(s, 'Mux_step/1', 'Step/1', 'autorouting', 'on');
add_line(s, 'Step/1', 'X_state/1', 'autorouting', 'on');

% ---- Subsystem 3: Observation (18 numbers) ---------------------------
s = new_sub(mdl, 'Observation', [620 40 780 120], cObs, {'V'}, {'obs', 'dv'}, ...
    ['Observation' char(10) '[v ; dv] = 18 numbers']);
add_block('simulink/Discrete/Unit Delay', [s '/V_prev'], 'InitialCondition', 'V0abs', ...
    'SampleTime', 'Ts', 'Position', [120 120 170 160]);
add_block('simulink/Math Operations/Sum', [s '/dV'], 'Inputs', '+-', 'Position', [230 60 260 90]);
add_block('simulink/Signal Routing/Mux', [s '/Mux_obs'], 'Inputs', '2', 'DisplayOption', 'bar', ...
    'Position', [330 30 335 110]);
for b = {'V_prev', 'dV', 'Mux_obs'}, colour(s, b{1}, lighter(cObs)); end
add_line(s, 'V/1', 'V_prev/1', 'autorouting', 'on');
add_line(s, 'V/1', 'dV/1', 'autorouting', 'on');
add_line(s, 'V_prev/1', 'dV/2', 'autorouting', 'on');
add_line(s, 'V/1', 'Mux_obs/1', 'autorouting', 'on');
add_line(s, 'dV/1', 'Mux_obs/2', 'autorouting', 'on');
add_line(s, 'Mux_obs/1', 'obs/1', 'autorouting', 'on');
add_line(s, 'dV/1', 'dv/1', 'autorouting', 'on');

% ---- Subsystem 4: Reward and stop signal -----------------------------
s = new_sub(mdl, 'RewardCalc', [620 220 780 330], cRew, {'V', 'dv', 'aprev', 't'}, {'r', 'isDone'}, ...
    ['Reward' char(10) 'band penalty + stop signal']);
add_block('simulink/Signal Routing/Mux', [s '/Mux_r'], 'Inputs', '4', 'DisplayOption', 'bar', ...
    'Position', [150 30 155 170]);
add_interp(s, 'Reward_fcn', [200 80 330 120], [fname '(''reward'',u)'], 2);
add_block('simulink/Signal Routing/Demux', [s '/Demux_r'], 'Outputs', '2', 'DisplayOption', 'bar', ...
    'Position', [380 70 385 130]);
add_block('simulink/Signal Attributes/Data Type Conversion', [s '/ToBoolean'], ...
    'OutDataTypeStr', 'boolean', 'Position', [440 110 500 140]);
for b = {'Mux_r', 'Reward_fcn', 'Demux_r', 'ToBoolean'}, colour(s, b{1}, lighter(cRew)); end
add_line(s, 'V/1',     'Mux_r/1', 'autorouting', 'on');
add_line(s, 'dv/1',    'Mux_r/2', 'autorouting', 'on');
add_line(s, 'aprev/1', 'Mux_r/3', 'autorouting', 'on');
add_line(s, 't/1',     'Mux_r/4', 'autorouting', 'on');
add_line(s, 'Mux_r/1', 'Reward_fcn/1', 'autorouting', 'on');
add_line(s, 'Reward_fcn/1', 'Demux_r/1', 'autorouting', 'on');
add_line(s, 'Demux_r/1', 'r/1', 'autorouting', 'on');
add_line(s, 'Demux_r/2', 'ToBoolean/1', 'autorouting', 'on');
add_line(s, 'ToBoolean/1', 'isDone/1', 'autorouting', 'on');

% ---- RL Agent block --------------------------------------------------
try
    add_block('rllib/RL Agent', [mdl '/RL Agent'], 'Position', [860 60 980 150]);
catch
    error('Could not add the RL Agent block. Is the Reinforcement Learning Toolbox installed?');
end
set_param([mdl '/RL Agent'], 'BackgroundColor', mat2str(cAgent));

% ---- Action delay (used by the reward) -------------------------------
add_block('simulink/Discrete/Unit Delay', [mdl '/Action_Delay'], 'InitialCondition', 'a0', ...
    'SampleTime', 'Ts', 'Position', [860 230 920 270]);
set_param([mdl '/Action_Delay'], 'BackgroundColor', mat2str(cMisc));

% ---- Scopes ----------------------------------------------------------
scopes = {'Scope_Bus_Voltages', [620 400 680 440]; 'Scope_Vref_Action', [720 400 780 440]; ...
          'Scope_Gen_Q', [820 400 880 440]; 'Scope_Reward', [920 400 980 440]};
for i = 1:size(scopes, 1)
    add_block('simulink/Sinks/Scope', [mdl '/' scopes{i, 1}], 'Position', scopes{i, 2});
    set_param([mdl '/' scopes{i, 1}], 'BackgroundColor', mat2str(cScope));
end

% ---- top-level wiring ------------------------------------------------
L = @(a, b) add_line(mdl, a, b, 'autorouting', 'on');
L('Scenario/1', 'IEEE9_Grid/2');
L('Scenario/2', 'IEEE9_Grid/3');
L('Scenario/1', 'RewardCalc/4');
L('IEEE9_Grid/1', 'Observation/1');
L('IEEE9_Grid/1', 'RewardCalc/1');
L('IEEE9_Grid/1', 'Scope_Bus_Voltages/1');
L('IEEE9_Grid/2', 'Scope_Gen_Q/1');
L('Observation/1', 'RL Agent/1');
L('Observation/2', 'RewardCalc/2');
L('RewardCalc/1', 'RL Agent/2');
L('RewardCalc/2', 'RL Agent/3');
L('RewardCalc/1', 'Scope_Reward/1');
L('RL Agent/1', 'IEEE9_Grid/1');
L('RL Agent/1', 'Action_Delay/1');
L('RL Agent/1', 'Scope_Vref_Action/1');
L('Action_Delay/1', 'RewardCalc/3');

set_param(mdl, 'ZoomFactor', 'fit to view');
end

function s = new_sub(parent, name, pos, rgb, inN, outN, label)
s = [parent '/' name];
add_block('built-in/Subsystem', s, 'Position', pos);
Simulink.SubSystem.deleteContents(s);
for i = 1:numel(inN)
    add_block('simulink/Sources/In1', [s '/' inN{i}], 'Port', num2str(i), ...
        'Position', [30 40 + 60*(i-1) 60 54 + 60*(i-1)]);
end
for i = 1:numel(outN)
    add_block('simulink/Sinks/Out1', [s '/' outN{i}], 'Port', num2str(i), ...
        'Position', [560 40 + 60*(i-1) 590 54 + 60*(i-1)]);
end
set_param(s, 'BackgroundColor', mat2str(rgb), 'ForegroundColor', 'black', ...
    'AttributesFormatString', label);
end

function add_interp(sys, name, pos, expr, outdim)
blk = [sys '/' name];
libs = {'simulink/User-Defined Functions/Interpreted MATLAB Function', ...
        'simulink/User-Defined Functions/Interpreted MATLAB Fcn', ...
        'simulink/Functions & Tables/Interpreted MATLAB Fcn'};
ok = false;
for i = 1:numel(libs)
    try
        add_block(libs{i}, blk, 'Position', pos);
        ok = true;
        break;
    catch
    end
end
if ~ok, error('Interpreted MATLAB Function block not found in this Simulink release.'); end
try
    set_param(blk, 'MATLABFcn', expr);
    set_param(blk, 'OutputDimensions', num2str(outdim));
    set_param(blk, 'OutputSignalType', 'real');
catch ME
    warning('Could not set parameters of block %s (%s). Set MATLAB function = %s and output dimensions = %d by hand.', ...
        blk, ME.message, expr, outdim);
end
end

function colour(sys, name, rgb)
set_param([sys '/' name], 'BackgroundColor', mat2str(rgb));
end

function c = lighter(rgb)
c = min(1, rgb + 0.12);
end

%% ----------------------------------------------------------------------
%  Agent and environment
%% ----------------------------------------------------------------------
function [env, obsInfo, actInfo] = make_env(P)
if ~bdIsLoaded(P.mdl), load_system(P.mdl); end
obsInfo = rlNumericSpec([P.numObs 1]);
obsInfo.Name = 'obs';
actInfo = rlNumericSpec([P.numAct 1], 'LowerLimit', P.Vref_min, 'UpperLimit', P.Vref_max);
actInfo.Name = 'Vref';
env = rlSimulinkEnv(P.mdl, [P.mdl '/RL Agent'], obsInfo, actInfo);
env.ResetFcn = @(in) td3_ieee9_build('reset', in);
end

function in = reset_fcn(in)
P = nb9_data();
ls = P.ls_min + (P.ls_max - P.ls_min) * rand;
in = setVariable(in, 'loadScale', ls);
end

function agent = make_agent(P, obsInfo, actInfo)
% Creates the TD3 agent. Option names differ between MATLAB releases, so the options are applied in
% stages: the first stage that this release accepts is used (the Command Window says which one).
stages = {'full', 'no_decay', 'no_lr', 'basic'};
for s = 1:numel(stages)
    init  = rlAgentInitializationOptions('NumHiddenUnit', P.hidden);
    agent = rlTD3Agent(obsInfo, actInfo, init);          % fresh agent for every attempt
    try
        ws = warning('off', 'all');
        opt = fill_options(agent.AgentOptions, P, stages{s});
        agent.AgentOptions = opt;
        warning(ws);
        fprintf('Agent options applied (stage: %s).\n', stages{s});
        if ~strcmp(stages{s}, 'full')
            fprintf('  Note: some optional settings were skipped for this release (decay / learning rates).\n');
        end
        return
    catch ME
        warning(ws);
        fprintf('Agent option stage "%s" failed: %s\n', stages{s}, ME.message);
    end
end
error('Could not apply any agent options. Check: doc rlTD3AgentOptions');
end

function opt = fill_options(opt, P, stage)
opt.SampleTime             = P.Ts;
opt.DiscountFactor         = P.gamma;
opt.MiniBatchSize          = P.batch;
opt.ExperienceBufferLength = P.buf;
opt.TargetSmoothFactor     = P.tau;
opt.PolicyUpdateFrequency  = 2;
if strcmp(stage, 'basic'), return; end
span = P.Vref_max - P.Vref_min;
sdE = P.sigma_explore * span;  sdT = P.sigma_target * span;
try   % newer releases (Min first, so that the value is never below the minimum)
    opt.ExplorationModel.StandardDeviationMin = min(0.01, sdE);
    opt.ExplorationModel.StandardDeviation    = sdE;
    if strcmp(stage, 'full')
        opt.ExplorationModel.StandardDeviationDecayRate = 2e-5;   % noise decays during training
    end
    opt.TargetPolicySmoothModel.StandardDeviationMin = min(min(opt.TargetPolicySmoothModel.StandardDeviationMin), sdT);
    opt.TargetPolicySmoothModel.StandardDeviation    = sdT;
    opt.TargetPolicySmoothModel.LowerLimit = -P.clip_target * span;
    opt.TargetPolicySmoothModel.UpperLimit =  P.clip_target * span;
catch
    opt.ExplorationModel.Variance = sdE^2;               % older releases
    opt.TargetPolicySmoothModel.Variance = sdT^2;
end
if any(strcmp(stage, {'full', 'no_decay'}))
    for i = 1:numel(opt.ActorOptimizerOptions),  opt.ActorOptimizerOptions(i).LearnRate  = P.lr_actor;  end
    for i = 1:numel(opt.CriticOptimizerOptions), opt.CriticOptimizerOptions(i).LearnRate = P.lr_critic; end
end
end

%% ======================================================================
%  PART 2: FULL TRAINING AND TEST
%% ======================================================================
function train_full(nEp)
P = nb9_data();
if isempty(nEp), nEp = P.Nepisodes; end
push_vars(P);
if ~bdIsLoaded(P.mdl)
    if exist([P.mdl '.slx'], 'file'), load_system(P.mdl);
    else, error('Model %s.slx not found. Run td3_ieee9_build first.', P.mdl); end
end
[env, obsInfo, actInfo] = make_env(P);
if exist('td3_agent.mat', 'file')
    S = load('td3_agent.mat');
    agent = S.td3Agent;
    fprintf('Resuming from td3_agent.mat\n');
else
    agent = make_agent(P, obsInfo, actInfo);
end
assignin('base', 'td3Agent', agent);
try, set_param([P.mdl '/RL Agent'], 'Agent', 'td3Agent'); catch, end
opts = rlTrainingOptions('MaxEpisodes', nEp, 'MaxStepsPerEpisode', P.Nsteps, ...
    'ScoreAveragingWindowLength', 20, 'StopTrainingCriteria', 'AverageReward', ...
    'StopTrainingValue', P.stopValue, 'Plots', 'training-progress', 'Verbose', false);
fprintf('Training %d episodes ... (watch the Training Progress window; Stop button is safe)\n', nEp);
stats = train(agent, env, opts); %#ok<NASGU>
td3Agent = agent;
save('td3_agent.mat', 'td3Agent');
save('td3_train_stats.mat', 'stats');
assignin('base', 'td3Agent', agent);
fprintf('Saved td3_agent.mat. Running the test ...\n');
test_agent();
end

function test_agent()
P = nb9_data();
push_vars(P);
if ~bdIsLoaded(P.mdl), load_system(P.mdl); end
if evalin('base', 'exist(''td3Agent'',''var'')')
    agent = evalin('base', 'td3Agent');
elseif exist('td3_agent.mat', 'file')
    S = load('td3_agent.mat'); agent = S.td3Agent;
else
    error('No agent found. Run td3_ieee9_build first.');
end
assignin('base', 'td3Agent', agent);
[env, ~, ~] = make_env(P);
env.ResetFcn = @(in) in;            % nominal load for the test
exper = sim(env, agent, rlSimulationOptions('MaxSteps', P.Nsteps));
o  = exper.Observation; fo = fieldnames(o);
ob = squeeze(o.(fo{1}).Data);               % 18 x N
ac = exper.Action;      fa = fieldnames(ac);
A  = squeeze(ac.(fa{1}).Data);              % 2 x N
if size(A, 2) < P.Nsteps, A(:, end+1:P.Nsteps) = repmat(A(:, end), 1, P.Nsteps - size(A, 2)); end
A = A(:, 1:P.Nsteps);
nOut = 10;
RA = replay(P, A, nOut);                    % agent, fine time axis
RB = replay(P, [], nOut);                   % baseline, fixed Vref
nChk = min(size(ob, 2), P.Nsteps);
diffV = max(max(abs(ob(1:9, 1:nChk) - RA.V(:, 1:nOut:(nChk-1)*nOut+1))));
fprintf('Consistency Simulink vs replay: max |dV| = %.2e p.u. (should be tiny)\n', diffV);

figure('Name', 'TD3 voltage regulation, IEEE 9-bus', 'Color', 'w', 'Position', [80 60 1000 720]);
subplot(2, 2, 1); hold on; grid on;
plot(RB.t, RB.V(8, :), 'r--', 'LineWidth', 1.6);  plot(RA.t, RA.V(8, :), 'r-', 'LineWidth', 1.8);
plot(RB.t, RB.V(5, :), 'b--', 'LineWidth', 1.6);  plot(RA.t, RA.V(5, :), 'b-', 'LineWidth', 1.8);
yline(0.95, ':k'); yline(1.05, ':k'); xline(P.t_dist, ':m');
title('Weakest buses (dashed = fixed Vref, solid = TD3)'); xlabel('time (s)'); ylabel('V (p.u.)');
legend('Bus 8 fixed', 'Bus 8 TD3', 'Bus 5 fixed', 'Bus 5 TD3', 'Location', 'southeast');
subplot(2, 2, 2); hold on; grid on;
plot(RA.t, RA.V', 'LineWidth', 1.0); yline(0.95, ':k'); yline(1.05, ':k');
title('All 9 bus voltages with the TD3 agent'); xlabel('time (s)'); ylabel('V (p.u.)');
subplot(2, 2, 3); hold on; grid on;
plot(RB.t, RB.Va', '--', 'LineWidth', 1.4); plot(RA.t, RA.Va', '-', 'LineWidth', 1.8);
title('Vref of G2 and G3 (dashed = fixed, solid = TD3)'); xlabel('time (s)'); ylabel('Vref (p.u.)');
subplot(2, 2, 4); hold on; grid on;
plot(RB.t, RB.Qg(2:3, :)' * 100, '--', 'LineWidth', 1.4); plot(RA.t, RA.Qg(2:3, :)' * 100, '-', 'LineWidth', 1.8);
title('Reactive power of G2 and G3 (Mvar)'); xlabel('time (s)'); ylabel('Q (Mvar)');
try, exportgraphics(gcf, 'td3_ieee9_result.png', 'Resolution', 150); catch, end
fprintf('Plot saved as td3_ieee9_result.png\n');
end

function baseline_plot()
P = nb9_data();
R = replay(P, [], 10);
figure('Name', 'Fixed-Vref baseline, IEEE 9-bus', 'Color', 'w', 'Position', [100 100 900 420]);
subplot(1, 2, 1); plot(R.t, R.V', 'LineWidth', 1.2); grid on; hold on;
yline(0.95, ':k'); yline(1.05, ':k'); xline(P.t_dist, ':m');
title('Bus voltages, +90 MVar at Bus 8, t = 5 s'); xlabel('time (s)'); ylabel('V (p.u.)');
subplot(1, 2, 2); plot(R.t, R.Qg' * 100, 'LineWidth', 1.4); grid on; hold on; xline(P.t_dist, ':m');
title('Generator reactive power (Mvar)'); xlabel('time (s)'); ylabel('Q (Mvar)'); legend('G1', 'G2', 'G3');
fprintf('Bus 8: %.3f p.u. before the step, %.3f after (below 0.95 = problem the agent must fix).\n', ...
    R.V(8, find(R.t >= 4.99, 1)), R.V(8, end));
end

%% ----------------------------------------------------------------------
%  Standalone replay of the grid (same equations as the Simulink blocks)
%% ----------------------------------------------------------------------
function R = replay(P, A, nOut)
if isempty(A), A = repmat(P.Vref0(2:3), 1, P.Nsteps); end
M = P.Nsteps * nOut + 1;
R.t = zeros(1, M); R.V = zeros(9, M); R.Qg = zeros(3, M); R.Va = zeros(2, M);
x = P.x0; m = 1;
for k = 0:P.Nsteps-1
    tk = k * P.Ts;
    a = A(:, k + 1);
    if tk >= P.T_init - 1e-9, applied = a; else, applied = P.Vref0(2:3); end
    for j = 1:nOut
        y = blk_measure([x; tk; 1]);
        R.t(m) = tk + (j - 1) * P.Ts / nOut;
        R.V(:, m) = y(1:9); R.Qg(:, m) = y(10:12); R.Va(:, m) = applied;
        m = m + 1;
        x = nb9_advance(P, x, a, tk, 1, P.Ts / nOut, P.nsub / nOut);
    end
end
y = blk_measure([x; P.Nsteps * P.Ts; 1]);
R.t(m) = P.Nsteps * P.Ts; R.V(:, m) = y(1:9); R.Qg(:, m) = y(10:12); R.Va(:, m) = R.Va(:, m - 1);
end

%% ======================================================================
%  PART 3: THE GRID MODEL (called by the Simulink blocks)
%% ======================================================================
function y = blk_measure(u)
% input  u = [x(12); t; loadScale]    output y = [|V1..V9| (9); Qg1..Qg3 (3)]  (p.u.)
P = nb9_data();
u = u(:);
x = u(1:12); t = u(13); ls = u(14);
Z = nb9_zmat(P, ls, t >= P.t_dist - 1e-9);
[V, Ig, E] = nb9_solve(P, Z, x);
y = [abs(V); imag(V(1:3) .* conj(Ig))];   % Qg at the generator terminals (p.u.)
end

function xn = blk_step(u)
% input  u = [x(12); a(2); t; loadScale]      output xn = next state (after one control step Ts)
P = nb9_data();
u = u(:);
xn = nb9_advance(P, u(1:12), u(13:14), u(15), u(16), P.Ts, P.nsub);
end

function y = blk_reward(u)
% input  u = [V(9); dv(9); aprev(2); t]       output y = [reward; isDone]
P = nb9_data();
u = u(:);
V = u(1:9); dv = u(10:18); a = u(19:20); t = u(21);
done = any(V < P.V_collapse_low) || any(V > P.V_collapse_high);
if done
    r = P.crash_penalty;
elseif t < P.T_init + P.Ts - 1e-9
    r = 0;
else
    switch P.reward_mode
        case 'paper'        % distance from 1.0 p.u. everywhere, no dead band
            r = - P.c1 * sum(abs(V - 1)) - P.c2 * sum(abs(a - P.Vref0(2:3)));
        case 'paper_roc'    % + rate of change of the voltages
            r = - P.c1 * sum(abs(V - 1)) - P.c2 * sum(abs(a - P.Vref0(2:3))) ...
                - P.c4 * sum(abs(dv)) / P.Ts;
        case 'paper_hist'   % + rate of change + one-step voltage history (V - dv is the previous voltage)
            r = - P.c1 * sum(abs(V - 1)) - 0.5 * P.c1 * sum(abs(V - dv - 1)) ...
                - P.c2 * sum(abs(a - P.Vref0(2:3))) - P.c4 * sum(abs(dv)) / P.Ts;
        otherwise           % 'band': the reward of the first training run
            r = - P.c1 * sum(max(abs(V - 1) - P.band, 0)) ...
                - P.c2 * sum(abs(a - P.Vref0(2:3))) ...
                - P.c4 * sum(abs(dv)) / P.Ts;
    end
    r = P.r_step_min * tanh(r / P.r_step_min);   % smooth cap: always between 0 and r_step_min(<0), never flat
end
y = [r; double(done)];
end

function x = nb9_advance(P, x, a, t, ls, Tint, n)
% Runge-Kutta 4 over Tint seconds in n sub-steps. The agent action a (Vref of G2, G3) is applied
% only from t >= T_init; before that the baseline Vref0 is used.
Z  = nb9_zmat(P, ls, t >= P.t_dist - 1e-9);
Vr = P.Vref0;
if t >= P.T_init - 1e-9
    Vr(2:3) = a(:);
end
dt = Tint / n;
for i = 1:n
    k1 = nb9_deriv(P, Z, x, Vr);
    k2 = nb9_deriv(P, Z, x + dt/2 * k1, Vr);
    k3 = nb9_deriv(P, Z, x + dt/2 * k2, Vr);
    k4 = nb9_deriv(P, Z, x + dt * k3, Vr);
    x = x + dt/6 * (k1 + 2*k2 + 2*k3 + k4);
    x(10:12) = min(max(x(10:12), -P.Elim), P.Elim);
end
end

function Z = nb9_zmat(P, ls, qon)
% inverse of the network matrix: lines + transformers + load shunts + generator reactances
Ysh = P.Ysh;
Ysh([5 6 8]) = Ysh([5 6 8]) * ls;
Yn = P.Y + diag(Ysh);
Yn(1:3, 1:3) = Yn(1:3, 1:3) + diag(P.Yg);
if qon
    Yn(8, 8) = Yn(8, 8) - 1j * P.Qstep;      % +90 MVar inductive load at Bus 8
end
Z = inv(Yn);
end

function [V, Ig, E] = nb9_solve(P, Z, x)
d  = x(1:3);
Ep = x(7:9);
E  = Ep .* exp(1j * d);
rhs = complex(zeros(9, 1));
rhs(1:3) = P.Yg .* E;
V  = Z * rhs;
Ig = P.Yg .* (E - V(1:3));
end

function dx = nb9_deriv(P, Z, x, Vref)
d = x(1:3); w = x(4:6); Ep = x(7:9); Efd = x(10:12);
[V, Ig, E] = nb9_solve(P, Z, x);
Pe = real(E .* conj(Ig));
Id = -imag(Ig .* exp(-1j * d));
Vt = abs(V(1:3));
Kg = P.Pm / P.droop;
dd = P.ws * (w - 1);
dw = (P.Pm - Kg .* (w - 1) - Pe - P.D .* (w - 1)) ./ (2 * P.H);
dE = (Efd - Ep - (P.Xd - P.Xdp) .* Id) ./ P.Tdo;
df = (P.Ka * (Vref - Vt) - Efd) / P.TA;
df(Efd >= P.Elim  & df > 0) = 0;
df(Efd <= -P.Elim & df < 0) = 0;
dx = [dd; dw; dE; df];
end

%% ======================================================================
%  PART 4: ALL SETTINGS AND DATA (edit here)
%% ======================================================================
function P = nb9_data()
persistent C
if ~isempty(C), P = C; return; end

% ---- scenario and agent settings ----
P.mdl = 'TD3_IEEE9_Model';
P.fn = 50;  P.ws = 2*pi*P.fn;          % grid frequency (Hz, rad/s)
P.Ts = 1.0;                            % agent sample time (s)
P.T_init = 5;                          % s before the agent starts acting
P.t_dist = 5;                          % s, time of the load step
P.Nsteps = 55;                         % steps per episode (5 s initial + 50 control steps)
P.Tstop  = P.Nsteps * P.Ts;
P.nsub = 20;                           % RK4 sub-steps per control step (dt = 50 ms, error < 5e-6 p.u.)
P.Qstep = 0.9;                         % +90 MVar on a 100 MVA base
P.Vref_min = 0.95;  P.Vref_max = 1.15;  % action limits (p.u.); paper used 0.8-1.3 but that range collapses the grid at random
P.numObs = 18;  P.numAct = 2;
P.ls_min = 0.8;  P.ls_max = 1.2;       % random load scaling used in training episodes

% reward (band version of the source reward, see guide) -- [Beginner defaults]
P.c1 = 20;  P.c2 = 0.1;  P.c4 = 1;   % strong voltage term, weak action term (agent must be free to move Vref)
P.r_step_min = -10;                    % per-step reward floor: 55 steps >= -550, always better than a crash (-1000)
P.band = 0.05;                         % no penalty while 0.95 <= V <= 1.05
P.crash_penalty = -1000;
P.reward_mode = 'band';                % 'band' (default) | 'paper' | 'paper_roc' | 'paper_hist'  (see td3_configs.m)
P.V_collapse_low = 0.8;  P.V_collapse_high = 1.25;

% TD3 settings
P.hidden = 128;  P.gamma = 0.96;  P.lr = 1e-3;  P.lr_actor = 1e-4;  P.lr_critic = 1e-3;  P.batch = 128;  P.buf = 1e5;  P.tau = 0.005;
P.sigma_explore = 0.2;                 % fractions of the action range (0.5 p.u.)
P.sigma_target = 0.2;  P.clip_target = 0.5;
P.Nepisodes = 2000;
P.stopValue = -3;                      % stop early if the 20-episode average reward exceeds this

% ---- generator and exciter data (G1, G2, G3) ----
P.H   = [23.0; 6.4; 3.01];             % inertia constants (s)
P.D   = [2; 2; 2];                     % damping (p.u.)                         [Extra]
P.Xd  = [0.146; 0.8958; 1.3125];       % synchronous reactance (p.u.)
P.Xdp = [0.0608; 0.1198; 0.1813];      % transient reactance (p.u.)
P.Tdo = [8.96; 6.0; 5.89];             % open-circuit field time constant (s)
P.Ka  = 20;  P.TA = 0.314;  P.Elim = 3.0;   % exciter gain, time constant, field limit
P.droop = 0.05;                        % 5 % speed droop on each generator       [Extra]

% ---- network (100 MVA base) ----
lines = [4 5 0.0100 0.0850 0.176; 4 6 0.0170 0.0920 0.158; 5 7 0.0320 0.1610 0.306; ...
         6 9 0.0390 0.1700 0.358; 7 8 0.0085 0.0720 0.149; 8 9 0.0119 0.1008 0.209];
xf    = [1 4 0.0576; 2 7 0.0625; 3 9 0.0586];
Y = complex(zeros(9, 9));
for i = 1:size(lines, 1)
    f = lines(i, 1); t = lines(i, 2);
    y = 1 / (lines(i, 3) + 1j * lines(i, 4));
    b = 1j * lines(i, 5) / 2;
    Y(f, f) = Y(f, f) + y + b;  Y(t, t) = Y(t, t) + y + b;
    Y(f, t) = Y(f, t) - y;      Y(t, f) = Y(t, f) - y;
end
for i = 1:size(xf, 1)
    f = xf(i, 1); t = xf(i, 2);
    y = 1 / (1j * xf(i, 3));
    Y(f, f) = Y(f, f) + y;  Y(t, t) = Y(t, t) + y;
    Y(f, t) = Y(f, t) - y;  Y(t, f) = Y(t, f) - y;
end
P.Y = Y;

% ---- initial operating point: standard load-flow voltages of the 9-bus case ----
Vm = [1.04; 1.025; 1.025; 1.0258; 0.9956; 1.0127; 1.0258; 1.0159; 1.0324];
Va = deg2rad([0; 9.280; 4.665; -2.217; -3.989; -3.688; 3.720; 0.727; 1.967]);
P.V0 = Vm .* exp(1j * Va);

% loads as constant-impedance shunts, chosen so the start is an exact equilibrium [Derived]
I0 = Y * P.V0;
Ysh = complex(zeros(9, 1));
Ysh(4:9) = -I0(4:9) ./ P.V0(4:9);      % at buses 5, 6, 8 this is about 1.25+j0.5, 0.9+j0.3, 1.0+j0.35 pu
P.Ysh = Ysh;
P.Yg = 1 ./ (1j * P.Xdp);

% generator internal states at the start
Ig0 = I0(1:3);
E0  = P.V0(1:3) + 1j * P.Xdp .* Ig0;
d0  = angle(E0);
Ep0 = abs(E0);
Id0 = -imag(Ig0 .* exp(-1j * d0));
Efd0 = Ep0 + (P.Xd - P.Xdp) .* Id0;
P.Pm = real(E0 .* conj(Ig0));
P.Vref0 = abs(P.V0(1:3)) + Efd0 / P.Ka;       % baseline (fixed) voltage targets
P.x0 = [d0; ones(3, 1); Ep0; Efd0];

% ---- optional experiment overrides (used by td3_experiments.m; empty = original settings) ----
cfg = getenv('TD3_CFG');
if ~isempty(cfg) && exist('td3_configs', 'file') == 2
    O = td3_configs(cfg);
    fn = fieldnames(O);
    for i = 1:numel(fn), P.(fn{i}) = O.(fn{i}); end
end

C = P;
end
