% TRAIN_AGENT  Train a TD3 generator excitation controller on the IEEE 9-bus grid
rootDir = fileparts(mfilename('fullpath'));
if isempty(rootDir), rootDir = pwd; end
addpath(fullfile(rootDir, 'src'));
addpath(fullfile(rootDir, 'models'));

outDir = fullfile(rootDir, 'runs', 'td3_custom');
if ~isfolder(outDir), mkdir(outDir); end
fprintf('Starting TD3 agent training (output folder: %s)...\n', outDir);

nArgs = nargin('td3_fast_train');
if nArgs == 0
    td3_fast_train();
elseif abs(nArgs) == 1
    td3_fast_train(outDir);
else
    td3_fast_train(outDir, 2);
end
