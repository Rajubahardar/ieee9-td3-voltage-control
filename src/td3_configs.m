function O = td3_configs(name)
% TD3_CONFIGS  Parameter overrides for each experiment. Read by td3_ieee9_build (nb9_data)
%              through the environment variable TD3_CFG, which td3_experiments sets.
%              Only the listed fields change; everything else keeps the original value.
switch name
    case 'default'                                   % the setup of the first trained agent
        O = struct();
    case 'step150'                                   % bigger disturbance: +150 Mvar at Bus 8
        O = struct('Qstep', 1.5);
    case 'paper'                                     % paper-style reward: distance from 1.0 p.u., no dead band
        O = struct('reward_mode', 'paper', 'stopValue', 0);       % stopValue 0 = never stop early
    case 'paper_roc'                                 % + rate of change of voltages
        O = struct('reward_mode', 'paper_roc', 'stopValue', 0);
    case 'paper_hist'                                % + rate of change + one-step voltage history
        O = struct('reward_mode', 'paper_hist', 'stopValue', 0);
    case 'wide1'                                     % action range 0.90 .. 1.20 p.u.
        O = struct('Vref_min', 0.90, 'Vref_max', 1.20);
    case 'wide2'                                     % action range 0.80 .. 1.30 p.u. (the papers' range)
        O = struct('Vref_min', 0.80, 'Vref_max', 1.30);
    otherwise
        error('td3_configs: unknown configuration "%s"', name);
end
end
