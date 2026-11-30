# TD3-Based Voltage Regulation of the IEEE 9-Bus Power System using Generator Excitation Control

[![View on File Exchange](https://www.mathworks.com/matlabcentral/images/matlab-file-exchange.svg)](https://www.mathworks.com/matlabcentral/fileexchange/185327-td3-based-voltage-regulation-of-the-ieee-9-bus-power-system-using-generator-excitation-control) [![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=Rajubahardar/ieee9-td3-voltage-control)
![Release](https://img.shields.io/badge/Release-v1.0.1%20(Nov%202026)-1E3A5F?style=flat)
![Grid Model](https://img.shields.io/badge/Grid%20Model-WSCC%209--Bus%20%7C%203%20Gen%20%7C%2060%20Hz-2E7D32?style=flat)<br>
![RL Controller](https://img.shields.io/badge/RL%20Controller-TD3%20Actor--Critic%20(Vref)-6A1B9A?style=flat)
[![Report](https://img.shields.io/badge/Report-Technical%20Report%20(.pdf)-1565C0?style=flat)](docs/technical_report.pdf)
[![License](https://img.shields.io/badge/License-MIT-D4AC0D?style=flat)](LICENSE)

Continuous Twin Delayed Deep Deterministic Policy Gradient (TD3) generator excitation regulation (`Vref` on Generators G2 and G3) for real-time voltage recovery on the WSCC / IEEE 9-bus transmission system in MATLAB & Simulink.

---

## System Architecture

- **Plant Model (`models/TD3_IEEE9_Model.slx`):** Standard 60 Hz WSCC 3-generator, 9-bus network. Generator G1 (Bus 1) operates as the slack bus (`1.04 p.u.`), while Generators G2 and G3 receive continuous AVR reference commands bounded to `[0.95, 1.15] p.u.`
- **Disturbance & Reward:** A `+90 MVar` reactive load step is applied at Bus 8 at `t = 5 s`. A symmetric band-violation reward penalizes deviations outside `[0.95, 1.05] p.u.` and high-frequency `Vref` chatter.

![Simulink Closed-Loop RL Environment](results/figures/model.png)

---

## Quick Start

> **Requirements:** MATLAB `R2023b+`, Simulink, and Reinforcement Learning Toolbox.

Clone the repository and run any of the three root-level entry points in MATLAB:

```matlab
git clone https://github.com/Rajubahardar/ieee9-td3-voltage-control.git
cd('ieee9-td3-voltage-control');

startup           % Configure paths, load IEEE 9-bus state & best agent, and run Simulink
generate_charts   % Run 9-point validation & regenerate figures in results/figures/
train_agent       % Train a new TD3 excitation control policy from scratch
```

---

## Benchmark Summary (11-Run Evaluation)

Across three independent random seeds (`td3_s1`–`td3_s3`), TD3 restores all nine bus voltages inside `0.95–1.05 p.u.` within **`2.0–3.0 s`** (mean `2.3 s`) with **`0` grid collapses** across 300 randomized load tests (`Uniform(0.80, 1.20) × S_load`), outperforming both Fixed-`Vref` and single-critic DDPG baselines.

| Run ID | Algorithm | Variant / Setting | Nominal | Settle (s) | Post-Step `[Min V, Max V]` | ΔQ (G2+G3) | Random Load Recovery | Collapses |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`td3_s2`** | **TD3** | **Default (`+90 MVar`, `[0.95, 1.15]`)** | **Pass** | **2.0** | **`[0.949, 1.046] p.u.`** | **+73.2 MVar** | **67 / 100** | **0** |
| **`td3_s1`** | TD3 | Default (`+90 MVar`, `[0.95, 1.15]`) | **Pass** | 2.0 | `[0.948, 1.047] p.u.` | +70.5 MVar | 44 / 100 | 0 |
| **`td3_s3`** | TD3 | Default (`+90 MVar`, `[0.95, 1.15]`) | **Pass** | 3.0 | `[0.952, 1.052] p.u.` | +74.2 MVar | 36 / 100 | 0 |
| **`Fixed-Vref`** | Baseline | Uncontrolled AVR (`+90 MVar`) | Fail | `NaN` | `[0.924, 1.040] p.u.` | +51.4 MVar | 35 / 100 | 0 |
| **`ddpg_s1`** | DDPG | Default (`+90 MVar`, `[0.95, 1.15]`) | Fail | `NaN` | `[0.952, 1.057] p.u.` | +71.9 MVar | 0 / 100 | 0 |
| **`td3_step150`** | TD3 | Heavy Shock (`+150 MVar`, retrained) | Fail | `NaN` | `[0.946, 1.064] p.u.` | +140.2 MVar | 0 / 100 | 0 |
| **`td3_wide`** | TD3 | Wide Action Bounds (`[0.80, 1.30] p.u.`) | Fail | `NaN` | `[1.042, 1.200] p.u.` | +182.6 MVar | 0 / 100 | 0 |
| **`td3_paper`** | TD3 | Paper-style `\|V - 1.0\|` Reward (3 variants) | Fail | `NaN` | `[0.970, 1.074] p.u.` | +98.1 MVar | 0 / 100 | 0 |

*Full 11-run dataset available in [`results/experiments_summary.csv`](results/experiments_summary.csv) and [`docs/technical_report.pdf`](docs/technical_report.pdf).*

---

## Dynamic Validation & Multi-Seed Performance

### 1. Closed-Loop Time-Domain Response (`td3_s2` vs. Fixed-`Vref`)
![Closed-Loop Dynamic Validation](results/figures/td3_validation.png)

### 2. Multi-Seed Voltage Recovery (Bus 8 & Bus 5)
![Multi-Seed Bus Voltage Recovery](results/figures/td3_time_response.png)

### 3. Complete 11-Run Benchmark Comparison
![11-Run Benchmark Summary](results/figures/experiments_summary.png)

---

## Repository Structure

```text
ieee9-td3-voltage-control/
├── docs/
│   └── technical_report.pdf        # Complete mathematical formulation & 11-run analysis
├── models/
│   ├── TD3_IEEE9_Model.slx         # WSCC 9-bus Simulink plant & TD3 RL Agent block
│   ├── td3_agent_best_s2.mat       # Pre-trained best TD3 policy (Seed 2)
│   └── ieee9_init_state.mat        # Cached steady-state grid operating point (x0, V0abs, P)
├── src/
│   ├── td3_ieee9_build.m           # IEEE 9-bus power flow, ODE dynamics & reward logic
│   ├── td3_configs.m               # Experiment & ablation configuration overrides
│   ├── td3_fast_train.m            # TD3 / DDPG training pipeline
│   ├── td3_validate.m              # 9-point validation suite & 100-load stress tests
│   └── td3_experiments.m           # Automated 11-run benchmark driver
├── results/
│   ├── experiments_summary.csv     # Complete 11-run benchmark table
│   └── figures/                    # Publication-grade 300-DPI figures
├── startup.m                       # Configures paths, initializes grid state & runs Simulink
├── generate_charts.m               # Runs validation & regenerates figures
├── train_agent.m                   # Trains a new TD3 agent from scratch
├── LICENSE                         # MIT License
└── README.md                       # Project documentation
```

---

## License

Released under the [MIT License](LICENSE).