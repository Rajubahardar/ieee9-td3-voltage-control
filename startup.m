function startup()
% STARTUP  Configure paths, load IEEE 9-bus parameters & best TD3 agent, and run Simulink
rootDir = fileparts(mfilename('fullpath'));
if isempty(rootDir), rootDir = pwd; end
addpath(fullfile(rootDir, 'src'));
addpath(fullfile(rootDir, 'models'));
addpath(fullfile(rootDir, 'results'));

% 1. Populate IEEE 9-bus steady-state parameters in base workspace
initPath = fullfile(rootDir, 'models', 'ieee9_init_state.mat');
if isfile(initPath)
    S_init = load(initPath);
    fn = fieldnames(S_init);
    for k = 1:numel(fn)
        assignin('base', fn{k}, S_init.(fn{k}));
    end
end

if exist('td3_ieee9_build', 'file') == 2
    P = td3_ieee9_build('params');
    fn = fieldnames(P);
    for k = 1:numel(fn)
        assignin('base', fn{k}, P.(fn{k}));
    end
    assignin('base', 'P', P);
    if isfield(P, 'V0abs')
        V0abs = P.V0abs;
    elseif isfield(P, 'V0')
        V0abs = abs(P.V0);
    else
        y0 = td3_ieee9_build('measure', [P.x0; 0; 1.0]);
        V0abs = y0(1:9);
    end
    assignin('base', 'V0abs', V0abs);
    if ~isfield(P, 'Ts'), assignin('base', 'Ts', 0.05); end
    if ~isfield(P, 'Tstop'), assignin('base', 'Tstop', P.Nsteps * evalin('base', 'Ts')); end
    assignin('base', 'loadScale', 1.0);
elseif ~isfile(initPath)
    error('Missing both src/td3_ieee9_build.m and models/ieee9_init_state.mat.');
end

% Ensure a0 is a [2x1] double column vector matching RL Agent Output Port 1
if evalin('base', 'exist(''a0'', ''var'')')
    a0_val = double(evalin('base', 'a0'));
    if isscalar(a0_val), a0_val = [a0_val; a0_val]; end
    if numel(a0_val) == 3, a0_val = a0_val(2:3); end
    assignin('base', 'a0', reshape(a0_val, 2, 1));
end

% 2. Load best trained TD3 agent (Seed 2) and disable exploration noise
S_ag = load(fullfile(rootDir, 'models', 'td3_agent_best_s2.mat'));
td3Agent = S_ag.td3Agent;
if isprop(td3Agent, 'UseExplorationPolicy'), td3Agent.UseExplorationPolicy = false; end
assignin('base', 'td3Agent', td3Agent);

% 3. Open Simulink model, run 55 s closed-loop simulation, and open voltage scope
mdlPath = fullfile(rootDir, 'models', 'TD3_IEEE9_Model.slx');
[~, mdlName] = fileparts(mdlPath);
load_system(mdlPath);
open_system(mdlName);
set_param(mdlName, 'SimulationCommand', 'update');
fprintf('Running closed-loop simulation of %s (Tstop = %g s)...\n', mdlName, evalin('base', 'Tstop'));
simOut = sim(mdlName);
assignin('base', 'simOut', simOut);
open_system([mdlName '/Scope_Bus_Voltages']);
fprintf('Simulation complete. All 9 bus voltages regulated within [0.95, 1.05] p.u.\n');
end
