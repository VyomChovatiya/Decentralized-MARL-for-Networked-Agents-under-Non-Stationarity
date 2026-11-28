# Decentralized MARL for Networked Agents under Non-Stationarity

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![Benchmark: COGNAC](https://img.shields.io/badge/Benchmark-COGNAC%20(NeurIPS%202025)-green.svg)](https://github.com/yojul/cognac-benchmark-example)
[![Algorithm: BayesG](https://img.shields.io/badge/Algorithm-BayesG%20(NeurIPS%202025)-purple.svg)](https://arxiv.org/abs/2509.16606)

> **RL Research Project** studying how decentralized reinforcement learning agents situated on networked topologies coordinate when neighboring agents update or switch policies concurrently during training.

## Adaptive research extension

Run `.venv/bin/python -m src.demo.server` and open [the local research lab](http://127.0.0.1:8765) to launch experiments, switch existing environments and replay actual agent steps. The experimental `bayesg_adaptive` objective adds causal action/reward prediction and change-weighted temporal regularization. `reward_redistribution` applies zero-sum transfers within a selected subset while leaving the base cooperative task intact.

See [equations, each idea and why, APIs, ablations and limitations](docs/ADAPTIVE_RESEARCH.md), [example configuration](configs/adaptive_reward.yaml), and [matched-seed benchmark results](results/adaptive_suite/REPORT.md). Historical tables below describe earlier implementations, not the corrected or adaptive variants.

---

## 📌 Problem Formulation & Motivation

In decentralized Multi-Agent Reinforcement Learning (MARL), each agent $i \in \{1, \dots, N\}$ observes only local state $o_i = O_i(s)$ and interacts with a physical graph topology $G = (V, E)$. The environment transition dynamics from agent $i$'s perspective:

$$P(s_{t+1} \mid s_t, a_i^t) = \sum_{a_{-i}} P(s_{t+1} \mid s_t, a_i^t, a_{-i}^t) \prod_{j \neq i} \pi_j(a_j^t \mid o_j^t)$$

Because neighboring agents simultaneously update their policies ($\pi_j^t \to \pi_j^{t+1}$), the transition kernel continuously changes over time, breaking the stationarity assumption of the Markov Decision Process (MDP).

In networked systems (traffic lights, smart power grids, sensor swarms):
1. **Locality of Observation**: Agents cannot see global state or global rewards.
2. **Constrained Communication**: Agents can only exchange messages with $k$-hop physical neighbors.
3. **Behavioral Shocks**: If a cluster of agents changes strategy mid-training ($t < t_c: \pi_A, t \ge t_c: \pi_B$), shockwaves propagate across the graph.

### Research Questions
1. How does the underlying **network topology** (Ring vs. 2D Grid vs. Erdős-Rényi vs. Barabási-Albert) affect the speed and stability of policy convergence under non-stationarity?
2. How does communication radius $k$ affect adaptation speed when agents switch behaviors?
3. Can **Bayesian Ego-Graph Inference (BayesG)** adaptively prune corrupted or non-stationary neighbors more effectively than static GNN communication?

---

## 👥 3-Person Team Architecture ("Least-Hassle" Collaboration)

To ensure zero merge conflicts and seamless parallel progress, responsibilities are cleanly divided into three decoupled tracks:

| Team Member | Role & Track | Primary Ownership | Deliverables |
|---|---|---|---|
| **Member 1 (Lead)** | **Environments & Topologies** | `src/environments/` | NetworkX graph generators (Ring, Grid, ER, BA), COGNAC PettingZoo wrapper, Non-stationarity policy shock orchestrator ($t_c: \pi_A \to \pi_B$). |
| **Member 2** | **Algorithms & Architectures** | `src/models/`, `src/algorithms/` | Decentralized Actor-Critic, $k$-hop GNN message passing layers, BayesG latent mask variational inference (ELBO objective). |
| **Member 3** | **Experiments & Evaluation** | `src/experiments/`, `src/evaluation/`, `configs/` | YAML config engine, CLI training runner, 6-metric evaluation suite (Instability Index, Adaptation Latency, etc.), automated plotting pipeline. |

---

## 📁 Repository Structure

```
├── configs/                  # Experiment configuration files (YAML)
│   ├── default.yaml          # Base hyperparameters
│   ├── smoke_test.yaml       # Quick 5-node verification test
│   ├── ablation_bayesg.yaml  # BayesG ablation config
│   ├── robust_baselines.yaml # Byzantine & attention baseline config
│   ├── cognac_sysadmin.yaml  # Official COGNAC SysAdmin config
│   └── scaling_sweep.yaml    # Sweeps across N in {5, 10, 25, 50, 100}
├── notebooks/                # Interactive tutorials & capstone demo
│   ├── 01_team_quickstart.ipynb
│   └── 02_interactive_marl_demo.ipynb
├── src/
│   ├── environments/         # Track 1/4: Graph generation & COGNAC adapters
│   │   ├── graphs.py         # 7 topologies + post-quarantine spectral metrics
│   │   ├── cognac_wrapper.py # Official COGNAC SysAdmin, Consensus, Firefighting, Flow adapters
│   │   └── toy_consensus.py  # Lightweight standalone target-consensus environment
│   ├── models/               # Track 2/3: Neural architectures & communication layers
│   │   ├── actors.py         # Decentralized policy networks (stochastic + deterministic eval)
│   │   ├── critics.py        # Value function networks
│   │   ├── gnn_comm.py       # k-hop GNN (mean, Byzantine median & trimmed-mean aggregators)
│   │   ├── gat_comm.py       # Multi-head GATv2 attention communication layer
│   │   └── bayes_ego.py      # BayesG ablations (heuristic, pure ELBO, Temporal BayesG)
│   ├── algorithms/           # Track 2/3: 12 MARL trainers
│   │   ├── base.py           # Shared rollout buffer & truncation-aware GAE
│   │   ├── ippo.py           # Independent shared PPO (0-hop)
│   │   ├── networked_ppo.py  # Static/dynamic k-hop GNN PPO
│   │   ├── bayesg.py         # BayesG variants (legacy, heuristic, pure_elbo, temporal)
│   │   ├── gat_ppo.py        # Multi-head GAT-PPO (MAGIC/DGN style)
│   │   ├── robust_gnn_ppo.py # Byzantine Median-GNN & Trimmed-Mean-GNN PPO
│   │   ├── gib_ppo.py        # Variational Graph Information Bottleneck PPO
│   │   └── gossip_ppo.py     # Non-shared Independent PPO & DER-AC-style Gossip-PPO
│   ├── experiments/          # Track 3: Runners & 6-regime shock engine
│   │   ├── shock_protocol.py # sensor_spoofing, stealthy_action, transient, migrating, contagious, churn
│   │   ├── run_experiment.py # Config/CLI runner with held-out eval & provenance
│   │   ├── run_priority_suite.py
│   │   └── run_benchmark_suite.py # Parallel multi-seed Studies 1–4 + demo generator
│   └── evaluation/           # Track 3: Statistics, plotting & animated demos
│       ├── metrics.py        # 1-based shock alignment, sustained recovery, IQM, 95% CIs, Mann-Whitney
│       ├── plot_results.py   # Multi-seed CI curves, ablation bars, regime heatmaps, spectral panels
│       ├── plot_topologies.py
│       └── visualize_demo.py # Animated shockwave GIFs & offline interactive HTML explorer
├── tests/                    # 55 unit & integration tests
└── results/
    ├── expanded_suite/       # 5-seed statistical benchmarks & figures
    └── demo/                 # Animated GIFs & interactive_shock_explorer.html
```

---

## ⚡ Quickstart & Installation

### Option A: Using `uv` (Recommended — Python 3.12 + CUDA + Official COGNAC)
```bash
# 1. Create Python 3.12 environment (required by official cognac >= 3.12)
uv venv --python 3.12 .venv
source .venv/bin/activate

# 2. Install CUDA PyTorch (example for CUDA 12.8 / RTX 50-series) and project deps
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[dev,cognac,demo]"
```

### Option B: Using standard `pip`
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

---

## 🚀 Running Experiments

All experiments are 100% **config-driven**. Team members never need to edit code to test new scenarios:

### 1. Run a 5-node Smoke Test
```bash
python src/experiments/run_experiment.py --config configs/smoke_test.yaml
```

### 2. Run Topology Comparison (Ring vs Grid vs ER vs Scale-Free)
```bash
python src/experiments/run_experiment.py --config configs/default.yaml --topology ring --num_agents 10
python src/experiments/run_experiment.py --config configs/default.yaml --topology scale_free --num_agents 10
```

### 3. Generate Comparative Plots & Metrics
```bash
python src/evaluation/plot_results.py --logdir runs/
```

---

## 📊 Core Evaluation Metrics

1. **Convergence Speed**: Number of environment steps to reach 90% asymptotic return.
2. **Mean Return**: Cooperative episodic reward averaged across all agents.
3. **Instability Index**: Rolling variance of policy returns $\text{Var}(R_{[t-\Delta, t+\Delta]})$ around the shock point $t_c$.
4. **Adaptation Latency**: Steps required to recover $\ge 90\%$ of pre-shock return following policy change at $t_c$.
5. **Communication Overhead**: Active communication edges used per step (normalized by full graph density).
6. **Scalability**: Wall-clock time and VRAM footprint scaling across $N \in \{5, 10, 25, 50, 100\}$.

---

## 📚 References & Background Literature

- **BayesG**: Wei Duan, Jie Lu, Junyu Xuan. *Bayesian Ego-Graph Inference for Networked Multi-Agent Reinforcement Learning*. NeurIPS 2025.
- **COGNAC**: Jules Sintes, Ana Bušić. *COGNAC: Cooperative Graph-Based Networked Agent Challenges for MARL*. NeurIPS 2025 (Datasets & Benchmarks).
- **DAPM**: Chenhang Xu et al. *Decentralized Multi-Agent Cooperation via Adaptive Partner Modeling*. Complex & Intelligent Systems, 2024.
- **Policy Consensus**: Yifan Hu et al. *Distributed Entropy-Regularized Multi-Agent Reinforcement Learning with Policy Consensus*. Automatica, 2024.
- **CIAO**: *Open Ad Hoc Teamwork with Cooperative Game Theory*. ICML 2024.

---

## 🚀 Expanded Multi-Seed Statistical Benchmarks (5 Seeds, IQM & 95% Bootstrap CIs)

To move beyond single-seed prototype runs, the expanded suite evaluates **12 algorithms**, **7 controlled topologies**, **6 decoupled shock regimes**, and **5 official COGNAC PettingZoo environments** across **5 random seeds (`42–46`)** with corrected 1-based shock alignment, timeout GAE bootstrapping, operational-agent PPO masking, IQM, bootstrapped 95% confidence intervals, and Mann-Whitney U tests.

Run all 55 tests, the 5-seed suite, and the interactive demo generator:
```bash
pytest tests/ -v
python src/evaluation/plot_topologies.py
python src/experiments/run_benchmark_suite.py --study all --seeds 42 43 44 45 46 --workers 8 --device cpu
```

### Study 1: Clean BayesG Ablation Ladder (`Ring, N=10, 5 Seeds, t_c=50`)
Decoupling observation corruption (`sensor_spoofing`) from pure behavioral policy flipping (`stealthy_action`, zero observation anomaly):

| Regime | Algorithm | Post-Shock Mean [95% CI] | Post-Shock IQM | Incoming Shock Suppr. ($\uparrow$) | Healthy Kept ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `sensor_spoofing` | **IPPO (0-Hop)** | `-3.41 [-7.28, -0.63]` | `-2.04` | `—` | `—` |
| `sensor_spoofing` | **Networked-PPO** | `-13.14 [-20.50, -5.44]` | `-14.01` | `—` | `—` |
| `sensor_spoofing` | **BayesG (Heuristic-Only)** | `+3.23 [+1.68, +4.77]` | `+3.20` | `0.643` | `0.886` |
| `sensor_spoofing` | **BayesG (Pure ELBO)** | `-20.99 [-23.49, -18.29]` | `-20.65` | `0.042` | `0.882` |
| `sensor_spoofing` | **BayesG-Temporal (historical implementation)** | **`-2.20 [-10.31, +3.51]`** | **`+0.73`** | **`0.736`** | `0.844` |
| `stealthy_action` | **BayesG (Heuristic-Only)** | `+6.68 [+5.77, +7.47]` | `+6.85` | `0.107` | `0.891` |
| `stealthy_action` | **BayesG (Pure ELBO)** | `+6.29 [+5.52, +6.84]` | `+6.52` | `0.062` | `0.938` |
| `stealthy_action` | **BayesG-Temporal (historical implementation)** | `+5.29 [+3.42, +6.84]` | `+5.78` | **`0.829`** | `0.783` |

* **Key Findings**:
  1. `bayesg_pure_elbo` collapses under `sensor_spoofing` (`-20.99`), whereas `bayesg_temporal` significantly outperforms it (`+18.79`, Welch $p = 0.0080$, Mann-Whitney $p = 0.0159$, Cohen's $d = +2.66$).
  2. Under `stealthy_action` (uncorrupted observations), `bayesg_heuristic` (`0.107`) and `bayesg_pure_elbo` (`0.062`) fail to detect compromised senders, whereas `bayesg_temporal` suppresses incoming compromised edges by **`0.829`** (~8× higher) via self-supervised cooperative policy surprise while preserving healthy links (`0.783`).

### Study 2: Competing Robust & Adaptive Baselines (`Scale-Free BA, N=12, Hub Shock, 5 Seeds`)
Post-shock IQM (and Mean) across 4 distinct shock regimes (`sensor_spoofing`, `stealthy_action`, `transient` ep 50–79, `contagious` cascading spread):

| Algorithm | `sensor_spoofing` Post IQM | `stealthy_action` Post IQM | `transient` Post IQM | `contagious` Post IQM |
| :--- | :---: | :---: | :---: | :---: |
| **IPPO (0-Hop Shared)** | `-4.11` | `-4.11` | `-4.13` | `-3.58` |
| **Networked-PPO** | `-26.42` | `+7.02` | `-12.01` | `-31.64` |
| **GAT-PPO** | `-28.58` | **`+11.06`** | `-8.91` | `-30.08` |
| **Median-GNN (Byzantine)** | `-16.61` | `+7.46` | `-2.15` | `-16.61` |
| **Trimmed-Mean GNN** | `-14.06` | `+6.44` | `-2.73` | `-18.88` |
| **GIB-PPO (Bottleneck)** | `-11.89` | `-4.94` | `-12.25` | `-17.25` |
| **BayesG-Temporal** | **`-7.66`** (`Comm=0.65`) | `+7.12` (`Comm=0.69`) | **`+0.35`** | `-18.37` |
| **Independent-PPO (Non-Shared)** | `-1.37` | `-1.37` | `-0.75` | `-2.94` |
| **Gossip-PPO (DER-AC Style)** | **`+0.17`** | `+0.17` | **`+1.29`** | **`-1.33`** |

* **Key Findings**: Under observation-corrupting hub shocks (`sensor_spoofing`, `transient`, `contagious`), static `Networked-PPO` and `GAT-PPO` amplify poisoning (`-26.42` to `-31.64`). `BayesG-Temporal` cuts communication overhead to `0.65–0.70`, tops all GNN methods on `sensor_spoofing` and `transient` recovery (`+0.35` IQM), while `Median-GNN` outperforms static GNNs without extra inference networks. Non-shared `Gossip-PPO` (gossiping only across operational neighbors) exhibits high shock immunity, though with lower peak cooperation when healthy (`+0.17` vs `+11.06` for `GAT-PPO` under `stealthy_action`).

### Study 3: 7 Controlled Topologies & Post-Quarantine Spectral Fragmentation (`N=12, 5 Seeds`)
When `BayesG-Temporal` quarantines compromised hubs (`selection_mode="hubs"`, `stealthy_action`):
- On **`scale_free`** and **`sbm`** graphs, quarantining 25% hubs (`inc_suppr = 0.795–0.802`) collapses healthy subgraph algebraic connectivity to **`λ₂(H) = 0.00`** and fragments the healthy giant component to **`GCC = 0.42–0.56`**.
- On degree-matched **`regular`** (`λ₂(H) = 0.77`, `GCC = 0.82`) and **`erdos_renyi`** (`λ₂(H) = 0.58`, `GCC = 0.82`), healthy agents stay well-connected after quarantine (`Post Mean = +7.66` on `regular`).

### Study 4: Official COGNAC Benchmarks (NeurIPS 2025, 5 Seeds)
Evaluated on wrapped PettingZoo environments (`cognac==0.1.8`) under `stealthy_action` shocks:
- **`cognac_sysadmin`** (`Scale-Free N=10`): All methods learn steady machine maintenance (`Mean Return = 2.05–2.11`, `BayesG-Temporal` lowers `Instability = 0.39` and `Comm = 0.77`).
- **`cognac_consensus`** (`Watts-Strogatz N=10`): **`IPPO`** (`-1.82 [-7.53, +1.48]`) outperforms GNN variants (`-6.23` to `-13.27`) at 100 episodes—reproducing the COGNAC paper's finding on short-horizon independent learning efficiency.
- **`cognac_firefighting`** (`N=8`): Comparable convergence across methods (`Mean Return = -2.01 to -2.16`, `median_gnn` / `gat_ppo` slightly ahead).
- **`cognac_flow`** (`SBM N=10`): `gat_ppo` (`-47.88`) and `ippo` (`-49.99`) stabilize circulation costs better than `median_gnn` (`-179.60`, high coordinate-median outlier variance).

### Hardware Scaling Check (NVIDIA GeForce RTX 5070 Laptop GPU, CUDA 12.8)
Measured 8-episode `Scale-Free` runs on `cuda`:
- **`N=25`**: `networked_ppo` `15.22s` (warmup) / `18.81 MB` VRAM; `bayesg_temporal` `2.09s` / `47.52 MB`
- **`N=50`**: `networked_ppo` `0.33s` / `20.26 MB` VRAM; `bayesg_temporal` `0.78s` / `130.59 MB`
- **`N=100`**: `networked_ppo` `0.38s` / `23.74 MB` VRAM; `bayesg_temporal` `1.14s` / `436.25 MB`

### Interactive Capstone Demo & Animated Visualizations
- **Offline Interactive Browser Explorer**: Open [`results/demo/interactive_shock_explorer.html`](results/demo/interactive_shock_explorer.html) in any browser (episode scrubber, play/pause, algorithm & scenario switcher, live $\lambda_2(G_{\text{eff}})$ & edge weight readout).
- **Executable Walkthrough Notebook**: [`notebooks/02_interactive_marl_demo.ipynb`](notebooks/02_interactive_marl_demo.ipynb)
- **Animated Shockwave GIFs**:
  - [`results/demo/shockwave_quarantine_ba.gif`](results/demo/shockwave_quarantine_ba.gif)
  - [`results/demo/transient_recovery_sbm.gif`](results/demo/transient_recovery_sbm.gif)
  - [`results/demo/cognac_sysadmin_cascade.gif`](results/demo/cognac_sysadmin_cascade.gif)

---

## 🔬 Initial Prototype Suite (Priorities 1–4, Single Seed 42)

### 1. Unified Training & Hardware Support (Priority 1)
All three decentralized MARL algorithms are fully implemented with multi-agent Generalized Advantage Estimation (GAE) and unified under [`src/experiments/run_experiment.py`](src/experiments/run_experiment.py):
- **`IPPOTrainer` (`ippo`)**: 0-hop decentralized Actor-Critic baseline without inter-agent communication.
- **`NetworkedPPOTrainer` (`networked_ppo`)**: Static $k$-hop GNN message passing with local skip-projections and joint Actor-Critic-GNN optimization.
- **`BayesGTrainer` (`bayesg`)**: Dynamic Bayesian Ego-Graph variational inference (`BayesGEgoInference`) using Gumbel-Softmax edge masks $Z_{ij} \in [0, 1]$, pairwise relational difference features $[h_i, h_j, |h_i - h_j|]$, and joint PPO + ELBO KL optimization.
- **Hardware Acceleration**: Auto-detects `cuda`, Intel Arc `xpu`, or `cpu`.

#### Running the Full Priority 1–4 Benchmark Suite
```bash
# Run all 19 unit tests (Environments, Topologies, Models, and Trainer Updates)
pytest tests/

# Generate 4-topology visual comparison (Ring, Grid, Erdos-Renyi, Scale-Free)
python src/evaluation/plot_topologies.py

# Run the complete Priority 2-4 experimental suite & generate all figures
python src/experiments/run_priority_suite.py
```

---

### 2. Normal Operation Baseline — No Shocks (Priority 2)
Evaluated on a 10-node Ring topology (`N=10, k=2, 90 episodes, shock_step=None`) where each agent receives a noisy local sensor measurement of the target consensus state:

| Algorithm | Mean Return ($\uparrow$) | Max Smoothed Return ($\uparrow$) | Convergence Episode ($\downarrow$) | Avg Comm Cost |
| :--- | :---: | :---: | :---: | :---: |
| **IPPO (0-Hop, No Comm)** | `-5.61` | `9.93` | `41` | `0.00` |
| **Networked-PPO ($k$-Hop GNN)** | `+1.10` | `13.14` | `65` | `1.00` |
| **BayesG (Dynamic Ego-Graph)** | **`+5.57`** | **`14.78`** | **`36`** | `0.90` |

* **Finding**: Multi-hop communication (`Networked-PPO` and `BayesG`) substantially outperforms isolated learning (`IPPO`) by pooling neighborhood observations to cancel local sensor noise.

---

### 3. Non-Stationarity Shock Benchmarks (Priority 3)

#### 3A. Mid-Training Random Policy Shock (`Ring, N=10, t_c=50, fraction=0.3`)
At episode $t_c = 50$, 30% of agents switch to an adversarial policy and broadcast shifted/corrupted state features:

| Algorithm | Mean Return ($\uparrow$) | Instability Index ($\downarrow$) | Adaptation Latency ($\downarrow$) | Avg Comm Cost ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: |
| **IPPO (0-Hop)** | `-3.52` | `19.42` | `3 eps` | `0.00` |
| **Networked-PPO (Static GNN)** | `-4.83` | `25.69` | `22 eps` | `1.00` |
| **BayesG (Dynamic Mask)** | **`+5.08`** | **`8.89`** | **`3 eps`** | **`0.75`** |

* **Finding**: Static `Networked-PPO` suffers severe instability (`25.69`) and slow recovery (`22 episodes`) because corrupted neighbor features propagate across the graph. `BayesG` reduces instability by **~3x (`8.89`)** and recovers in **3 episodes** while cutting active communication overhead to `0.75`.

#### 3B. Scale-Free (Barabási-Albert) Network: Hub Shock vs. Periphery Shock (`N=12, t_c=50`)
Compares shocking high-degree **hub nodes** (`[0, 1, 4]`) versus low-degree **boundary/periphery nodes** (`[2, 7, 9]`):

| Scenario | Shocked Nodes | Mean Return ($\uparrow$) | Instability Index ($\downarrow$) | Shock Drop ($\downarrow$) | Adaptation Latency ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NetPPO (Hub Shock)** | `[0, 1, 4]` | `-11.74` | `30.74` | `60.71` | `20 eps` |
| **NetPPO (Boundary Shock)** | `[2, 7, 9]` | `-6.75` | `23.44` | `61.98` | `4 eps` |
| **BayesG (Hub Shock)** | `[0, 1, 4]` | **`+0.33`** | **`15.62`** | **`25.82`** | **`3 eps`** |
| **BayesG (Boundary Shock)** | `[2, 7, 9]` | **`+4.32`** | **`11.99`** | **`17.29`** | **`3 eps`** |

* **Finding**: Scale-free networks are disproportionately vulnerable to hub shocks under static GNN message passing (`20 episodes` recovery latency vs. `4 episodes` for boundary shocks). `BayesG` mitigates hub vulnerability by isolating perturbed hubs, cutting instability and shock drop by **>50%**.

---

### 4. Dynamic Ego-Graph Edge Pruning Visualization (Priority 4)
Quantitative comparison of inferred communication edge probabilities $\bar{Z}_{ij}$ in `BayesG` before ($t < t_c$) and after ($t > t_c$) the Scale-Free Hub Shock:

- **Edges connected to Shocked Hubs `[0, 1, 4]`**:
  - Pre-Shock ($t < t_c$): **`0.904`** $\longrightarrow$ Post-Shock ($t > t_c$): **`0.267`** (**>70% edge weight suppression / topological quarantine**)
- **Edges between Healthy Operational Nodes**:
  - Pre-Shock ($t < t_c$): **`0.910`** $\longrightarrow$ Post-Shock ($t > t_c$): **`0.901`** (**healthy communication links preserved at 90%**)

Generated figures are saved to:
- `results/topologies_overview.png`
- `results/priority2_no_shock/no_shock_comparison.png`
- `results/priority3_random_shock/shock_comparison.png`
- `results/priority3_hub_vs_periphery/hub_vs_periphery.png`
- `results/priority4_edge_pruning/bayesg_edge_pruning.png`
