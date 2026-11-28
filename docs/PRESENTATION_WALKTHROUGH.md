# Understanding the project: theory, code, and presentation notes

Prepared from the checked-out source, the five supplied papers, the project topic, and saved experiment data on 22 October 2026. Design rationales below are interpretations of the implementation unless explicitly documented; they are not claims about the authors' original intent. No training code was changed.

**Reproduction update (23 October 2026):** A fresh execution of all ten priority-suite experiments completed successfully, but none reproduced the original saved return array in the current environment. The original tables remain internally consistent with their saved data. Numeric tables below describe those original artifacts; see the [saved-versus-fresh comparison](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/verification/2026-10-22T20-25-07Z/README.md) before using them in a presentation.

## 1. The argument your presentation should make

> We study how communication topology affects cooperation when some agents change behavior. Communication can improve decisions by pooling noisy local information, but it can also spread corrupted information. We compare no communication, fixed communication, and adaptive communication on a controlled consensus task.

The present implementation supports a **small empirical study using shared policies and a BayesG-inspired communication module**. Official COGNAC integration, independent distributed training, unseen teammate evaluation, and comprehensive scaling experiments remain extensions.

Three questions organize the code:

1. Does sharing local information help agents cooperate? Compare IPPO and Networked-PPO without shocks.
2. Can the same communication spread a disturbance? Add a controlled shock and compare hub and low-degree targets.
3. Can adaptive edge weights reduce that disturbance? Compare Networked-PPO with the project's BayesG variant and inspect its masks.

## 2. Why multi-agent learning becomes non-stationary

An MDP has a fixed transition rule P(s' | s, a). A learning agent in a multi-agent system does not control the other agents' actions. Marginalizing them gives an effective transition:

\[
P_t(s'\mid s,a_i)=\sum_{a_{-i}}P(s'\mid s,a_i,a_{-i})\prod_{j\ne i}\pi_{j,t}(a_j\mid o_j).
\]

If another agent updates its policy, the effective transition can change even when agent i repeats the same action. The effective reward distribution can change too. A useful analogy is learning how to merge into traffic while the other drivers are changing their driving habits.

The physical environment can remain stationary conditional on the full joint state and action; non-stationarity arises from the individual learner's perspective. Partial observations introduce an additional difficulty: a local observation need not be a Markov state.

This repository has two sources of changing behavior:

- **Learning:** the shared policy changes after each episode.
- **An imposed shock:** from episode t_c onward, a subset of observations and executed actions are modified by the controller.

Because one policy is shared by all agents, this is a simplified model of simultaneously changing neighbors. It does not train N unrelated policies with independently evolving parameters.

## 3. Where the five papers enter

| Paper | Main idea relevant here | Actual connection to this repository | Implementation status |
|---|---|---|---|
| BayesG, NeurIPS 2025 | Infer a distribution over communication subgraphs constrained by the physical graph; optimize graph inference and control together | [bayes_ego.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/models/bayes_ego.py:12), [bayesg.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/algorithms/bayesg.py:18), and masked [GNN communication](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/models/gnn_comm.py:42) | Direct methodological inspiration, adapted substantially |
| COGNAC, NeurIPS 2025 | Configurable graph-structured cooperative benchmarks | [graph generators](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/environments/graphs.py:12), [custom consensus task](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/environments/toy_consensus.py:11), planned [wrapper](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/environments/cognac_wrapper.py:11) | Benchmark and task inspiration; official environments are not called |
| Distributed Entropy-Regularized MARL with Policy Consensus, Automatica 2024 | Entropy encourages exploration; neighbor averaging of actor and critic parameters supports distributed learning | Entropy terms in the three PPO trainers and homogeneous parameter sharing | Related theory; DER-AC and neighbor parameter consensus are absent |
| Decentralized Multi-Agent Cooperation via Adaptive Partner Modeling, 2024 | Learn models of other agents; balance using predicted partner actions against requesting real actions as model quality changes | Motivation for adapting to changing teammates and measuring communication/stability | DAPM is not implemented |
| Open Ad Hoc Teamwork with Cooperative Game Theory / CIAO, ICML 2024 | Cooperate with unknown teammates and changing team membership; reason about types, affinities, and joint values | Motivation for a future unseen-teammate or changing-team experiment | CIAO is not implemented |

### BayesG: the direct algorithmic connection

Read supplied BayesG Sections 3-4, especially Equations 6-12, then Sections 5.1 and 5.1.2. Its central idea is:

\[
G^*=A\odot Z,\quad q_\phi(Z\mid D,A)\approx p(Z\mid D,A).
\]

A is the available physical graph; Z selects which available connections to use. The posterior is approximated because exact inference over possible subgraphs is expensive. The ELBO balances task feedback with a KL penalty toward a graph prior. This is Bayesian inference over **communication structure**, not a Bayesian prediction of a teammate's policy.

The paper uses a decentralized A2C framework for traffic control, including state, policy, and trajectory channels. This repository uses PPO, three instantaneous observation features, a shared global mask array constrained by A, and a hand-designed anomaly mechanism. It has no trajectory RNN, neighbor policy fingerprint channel, or agent-specific parameter sets. Describe the implemented method as a BayesG-inspired PPO variant.

The supplied BayesG PDF identifies itself as arXiv v5, revised 10 April 2026, although the conference is NeurIPS 2025. The [author's arXiv record](https://arxiv.org/abs/2509.16606) notes an ELBO derivation correction. Use a versioned citation when discussing exact equations.

### COGNAC: a task family, not an algorithm

Read supplied COGNAC Section 2 and binary consensus Section 2.1.2. The standard consensus task observes neighboring votes, uses keep/flip actions, and allows either unanimous value as a solution. Its graph also affects agent interactions. The paper discusses a harder target-consensus alternative.

Here actions directly set a vote to 0 or 1; a fresh hidden target is sampled each episode; each agent gets a noisy target measurement; and success requires the target value. The task is adapted to make information aggregation useful and prevent a constant all-zero policy from solving every episode.

[cognac_wrapper.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/environments/cognac_wrapper.py:29) contains commented future integration code and always returns NetworkedConsensusEnv. The active runner imports that custom environment directly. The [official COGNAC repository](https://github.com/yojul/cognac) is a future integration source.

### Policy consensus: distinguish three different meanings of consensus

- **Task consensus:** agents agree on the correct vote. Implemented in the environment.
- **Feature aggregation:** agents average messages through a GNN. Implemented in communication.
- **Parameter consensus:** agents have separate actor/critic parameters and average them with neighbors. This is part of Hu et al.'s method; it is absent here.

The entropy bonus in PPO is consistent with the paper's exploration motivation. One shared policy is also compatible with homogeneous agents as a modeling choice. Neither fact makes this an implementation of DER-AC. Its stochastic-approximation convergence theorem assumes conditions including a linear critic; it does not establish convergence of these nonlinear PPO/GNN models under interventions. See the [published abstract and convergence discussion](https://www.sciencedirect.com/science/article/pii/S0005109824001456).

### DAPM and CIAO: explain the missing mechanisms precisely

DAPM's abstract and partner-modeling sections describe fictitious self-play, partner action prediction, model bias, and adaptive use of modeled versus real partners. There are no partner-action prediction networks, supervised partner losses, or adaptive model rollouts here. Suppressing an observation channel is a different operation from predicting its sender's actions.

CIAO's Sections 2-4 introduce type inference, joint action values over a coordination/affinity graph, and cooperative-game concepts for open teams. This code has fixed team membership within each run, no teammate-type inference, no coalition objective, and no CIAO joint Q-function. Training separate experiments at different N does not demonstrate open-team generalization. See the [ICML paper record](https://proceedings.mlr.press/v235/wang24an.html).

## 4. Trace one experiment through the code

Start with [run_experiment.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/run_experiment.py:116). This is the main integration point.

```mermaid
flowchart TD
    C["YAML and CLI settings"] --> G["Physical graph and environment"]
    G --> O["Reset: local observations (N, 3)"]
    O --> S["Shock observation transform, if active"]
    S --> M["IPPO: local features; Networked-PPO: GNN; BayesG: mask then GNN"]
    M --> A["Actor samples actions; critic predicts values"]
    A --> X["Shock action override, if active"]
    X --> E["Environment: votes, rewards, done"]
    E --> B["Store per-agent rollout"]
    B --> D{"Episode complete?"}
    D -->|No| S
    D -->|Yes| U["GAE and PPO update"]
    U --> R["Next episode; finally metrics and plots"]
```

| Stage | Location | What to understand |
|---|---|---|
| Configuration | [main](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/run_experiment.py:334) | CLI overrides YAML; IPPO ignores the communication radius |
| Graph | [setup](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/run_experiment.py:157) | A+I is passed to models; the graph is fixed during the run |
| Algorithm choice | [build_trainer](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/run_experiment.py:60) | All three variants use the same environment and runner |
| Rollout | [training loop](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/run_experiment.py:218) | Observations become an (N,3) tensor; actions, log probabilities, values each have shape (N,) |
| Intervention | [action override](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/run_experiment.py:241) | The environment receives modified actions after policy sampling |
| Data | [buffer storage](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/run_experiment.py:258) | Rewards remain per agent; stored actions are the original sampled actions |
| Learning | [episode update](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/run_experiment.py:278) | One rollout and one multi-epoch PPO update per episode |
| Results | [metric/output stage](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/run_experiment.py:286) | Training returns and mask averages are saved; there is no separate held-out evaluation phase |

3
## 5. The environment and why these choices matter

Read [reset](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/environments/toy_consensus.py:60), [observations](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/environments/toy_consensus.py:87), and [step](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/environments/toy_consensus.py:103).

For each episode:

\[
c\in\{0,1\},\quad y=2c-1,\quad x_i=y+\epsilon_i,\quad \epsilon_i\sim\mathcal N(0,1.2^2).
\]

Agent i observes o_i = [2v_i-1, x_i, degree(i)/(N-1)]. Its action is its next vote. Its sensor measurement stays fixed throughout the episode.

The three features give the policy its current decision, imperfect evidence about the target, and local structural context. With Gaussian noise standard deviation 1.2, the sign of a single measurement is wrong about 20.2% of the time; the source comment's approximate 30% is inaccurate. Averaging m independent measurements would reduce variance from 1.44 to 1.44/m. This explains why communication can help, but a nonlinear multi-hop GNN is not exactly an independent sample mean: reused messages can be correlated.

For a concrete example, suppose the target is 1 and three neighboring sensor readings are [1.6, -0.3, 0.9]. The middle agent would make the wrong decision from its sensor sign alone, but their equal-weight average is about 0.73 and points to the correct target. If one message is replaced by -7.1, the average can point the wrong way. Weighting down an abnormal message can restore useful evidence. This illustrates the hypothesis; the learned nonlinear GNN does not literally implement this scalar averaging rule.

Keeping the sensor fixed prevents an isolated agent from collecting fresh independent evidence just by waiting. A feedforward policy also has no explicit memory. The known degree makes hub/periphery roles observable, although it can complicate interpreting topology effects as communication effects alone.

Let U be the active agents, q their fraction voting for the target, and m their mean vote. The common reward is:

\[
r_{common}=-2.5m(1-m)+2(q-0.5)+
\begin{cases}12&\text{all active votes equal }c\\-0.4&\text{otherwise.}\end{cases}
\]

An agent additionally receives +0.6 for a correct vote or -0.6 otherwise.

| Decision | Plausible reason | Tradeoff |
|---|---|---|
| Binary hidden target | Simple task with a measurable correct outcome | Less realistic than traffic or power control |
| Dense alignment reward | Supplies learning signal before unanimity | Uses a global target-derived reward |
| Disagreement penalty | Encourages coordination | Agreement alone can be wrong; alignment and success terms disambiguate |
| Large success bonus and failure cost | Rewards reaching agreement quickly | Return combines accuracy, speed, and episode length |
| Exclude shocked agents from success after t_c | Lets operational agents succeed despite persistently faulty participants | Changes the team objective at the shock; the controller knows which agents are shocked |

The actors cannot directly see the target, but training rewards contain global information. Thus the README claim that agents have no global rewards does not describe this environment.

The physical graph determines communication and the degree observation. Vote transitions are direct action assignments, and rewards/termination depend on the whole active team. There is no graph-local transition coupling comparable to a traffic network or SysAdmin system. Present topology effects as effects on communication in this task.

## 6. The three algorithms, from simple to adaptive

### IPPO: what can be learned with no messages?

[IPPOTrainer](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/algorithms/ippo.py:34) uses an [MLP actor](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/models/actors.py:10) to map o_i to a categorical distribution over two actions. Its [MLP critic](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/models/critics.py:8) predicts V(o_i). There is one shared actor and one shared critic, applied independently to every observation.

The actor answers, "Which vote should I choose?" The critic answers, "How much return should I expect from what I currently observe?" An advantage compares the observed outcome with that expectation and determines whether the action should become more likely.

This baseline measures the value of communication. Sharing parameters pools experience among homogeneous agents and keeps parameter count independent of N; separate observations can still produce different actions. Training pools all agents' samples in one process. Execution uses local information, but training is not a simulation of separate machines performing neighbor-only optimization.

### Networked-PPO: use every permitted neighbor

[NetworkedPPOTrainer](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/algorithms/networked_ppo.py:16) first sends observations through [GNNCommunicationLayer](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/models/gnn_comm.py:11), then applies actor and critic heads to each node embedding.

For each layer, the active implementation computes:

\[
H^{(0)}=O,\quad \bar A=D^{-1}(A+I),\quad
H^{(l+1)}=\tanh\left(\bar A H^{(l)}W_l+S_l(H^{(l)})\right).
\]

S_l is a learned local linear projection including a bias. k layers allow information to travel at most k graph edges in one action computation. k=2 means two rounds of local message passing, not unconstrained global observation. The physical graph remains fixed, while GNN weights are learned.

Row normalization reduces degree-driven changes in message magnitude. Self-loops and the separate local projection preserve local evidence when messages are noisy. The skip path does not guarantee immunity to oversmoothing. Increasing k increases access to evidence but can also spread corruption, mix repeated information, and add model capacity and computation.

The separate [adjacency utility](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/environments/graphs.py:72) supports symmetric D^(-1/2)(A+I)D^(-1/2) normalization. The runner requests unnormalized adjacency, adds I, and the GNN row-normalizes it. The formula used in the active experiment is therefore the one above, not the symmetric utility's formula.

This is related to graph convolution/message-passing theory, with a custom local projection. The [GCN paper](https://arxiv.org/abs/1609.02907) is background, not an exact architecture specification for this implementation.

### BayesG variant: weight neighbors using their current features

[BayesGTrainer](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/algorithms/bayesg.py:18) inserts [BayesGEgoInference](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/models/bayes_ego.py:12) before the same GNN. For an ordered pair (i,j), the input is [o_i,o_j,|o_i-o_j|]. Here the variables called h in comments are actually raw observation features.

Define d_ij as the mean absolute difference across the three features. The exact scoring rule is:

\[
\ell_{ij}=MLP_\phi([o_i,o_j,|o_i-o_j|])-4.5\max(d_{ij}-1.75,0),\quad p_{ij}=\sigma(\ell_{ij}).
\]

This gives an explicit anomaly bias: very different observations get lower edge weights. The model scores all N^2 pairs, then zeros nonphysical connections. Directed scores need not be equal even though the physical graph is undirected. Self-connections are preserved.

During training, the implementation uses a differentiable relaxation:

\[
\tilde z_{ij}=\sigma\left(\frac{\ell_{ij}+0.2[\log u-\log(1-u)]}{0.8}\right),\quad u\sim Uniform(0,1).
\]

Discrete graph choices would block ordinary backpropagation; soft choices let policy and value gradients train the edge network. This is inspired by [Concrete](https://arxiv.org/abs/1611.00712) / [Gumbel-Softmax](https://arxiv.org/abs/1611.01144), with a custom 0.2 noise multiplier. It is a modified relaxation, not an exact sample from the Bernoulli distribution used in the KL expression. Temperature is fixed; no annealing schedule is implemented.

The GNN uses A*Z, preserves the diagonal, and row-normalizes after weighting. Training and deterministic logging use different masks: actions use stochastic relaxed masks, whereas visualizations and communication cost use sigmoid probabilities. In eval_mode the mask is thresholded, but the actor still samples actions.

## 7. PPO, GAE, entropy, and the actual graph loss

Read [IPPO update](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/algorithms/ippo.py:94) first. The other two trainers repeat the same main steps with different encoders.

GAE computes per-agent temporal-difference residuals and discounted sums:

\[
\delta_{t,i}=r_{t,i}+\gamma(1-done_t)V_{t+1,i}-V_{t,i},\quad
\hat A_{t,i}=\delta_{t,i}+\gamma\lambda(1-done_t)\hat A_{t+1,i}.
\]

The value target is V+advantage. Advantages are normalized across the time-agent batch with a minimum denominator of 0.5. [GAE](https://arxiv.org/abs/1506.02438) balances variance reduction against bias; gamma controls future reward weight, while lambda controls how far residuals propagate.

PPO compares action probabilities under the current and rollout policies:

\[
r_t(\theta)=\exp(\log\pi_\theta(a_t\mid x_t)-\log\pi_{old}(a_t\mid x_t)),
\]

\[
L_{clip}=-E\left[\min(r_t\hat A_t,clip(r_t,1-\epsilon,1+\epsilon)\hat A_t)\right].
\]

[PPO](https://arxiv.org/abs/1707.06347) discourages excessively large policy changes while permitting several passes over fresh on-policy data. It is a practical common backbone for comparing communication designs, not a proof that non-stationarity is solved. The repository uses full episode batches rather than minibatch shuffling.

The Networked-PPO loss is policy loss + 0.5*value loss - 0.01*action entropy, where the value loss itself is half the mean squared error. Entropy encourages continued exploration; gradient norm clipping at 0.5 limits extreme updates. Joint optimization lets both policy and value feedback shape the shared GNN representation. IPPO uses separate actor and critic optimizers; its stored value_coef is not applied to its critic loss.

For the BayesG variant, [the training loss](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/algorithms/bayesg.py:170) adds 0.08 times the following average over physical off-diagonal directed edges and rollout samples:

\[
R_{edge}=E\left[KL(Bern(p_{ij})\|Bern(0.75))+3p_{ij}\max(d_{ij}-1.75,0)\right].
\]

The Bernoulli KL has the standard form p*log(p/p0)+(1-p)*log((1-p)/(1-p0)). It discourages arbitrary departures from the chosen prior. Since p0=0.75, the prior favors retaining most edges; it is not a strong preference for sparse graphs. The returned variable named kl_loss contains both KL and an additional anomaly penalty. The overall loss is best described as **PPO with variational-style edge regularization and anomaly penalties**.

The final edge-network bias is initialized to 2.2, making sigmoid(2.2) approximately 0.900. Healthy links therefore start mostly open. As an illustration, ignoring the small random contribution of the MLP weights, an untrained edge with feature distance 2.5 already has probability sigmoid(2.2-4.5*(2.5-1.75)) approximately 0.236. At distance 3.5 it is approximately 0.0034. Strong suppression can occur before task learning.

This is why the edge heatmap alone cannot establish that variational inference learned which agents are unreliable. A threshold-only baseline and a frozen mask-network baseline would help separate the contributions of learning and the anomaly rule.

## 8. Topologies and the reasons for comparing them

Read [graphs.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/environments/graphs.py:12) and [graph measurements](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/environments/graphs.py:97).

| Topology | Structural question | Implementation detail |
|---|---|---|
| Ring | How does limited local reach constrain information flow? | Cycle; degree 2 for ordinary sizes |
| Grid | How does spatial neighborhood structure differ from a ring? | Closest factor rectangle with exactly N nodes, without wraparound |
| Erdos-Renyi | How do random connections and shorter paths change coordination? | Default p=max(0.15,2*log(N)/N); retry for connectivity, then bridge if necessary |
| Barabasi-Albert | Do highly connected hubs help healthy communication but spread disturbances? | Preferential attachment, normally m=2 |

The grid with N=5 is a 1x5 path, not a square grid. Connectivity enforcement also means the random graph is not simply an unconditional G(N,p) sample. Edge densities differ across these graph families; an uncontrolled topology comparison can partly be a comparison of communication budgets.

Diameter measures the longest shortest path. Degree statistics quantify connectivity and heterogeneity. Algebraic connectivity is the second-smallest eigenvalue of the unnormalized Laplacian L=D-A. It is useful descriptive graph theory, but it is not directly the spectral gap of every row-normalized learned communication operator. Faster mixing in linear consensus does not prove faster convergence of this nonlinear learning system. Graph statistics are logged; a fitted causal relation between them and recovery is not implemented.

## 9. What the shock actually does

Read [node selection](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/shock_protocol.py:33), [observation corruption](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/shock_protocol.py:64), and [action overrides](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/shock_protocol.py:95).

The parameter named shock_step is an **episode number** in the runner. Once ep>=t_c, the intervention persists. About round(fraction*N) nodes are selected, with at least one if a positive fraction is enabled. Hubs are highest-degree nodes; boundary means lowest-degree nodes, not geometric boundary or graph eccentricity.

For adversarial behavior, the signed vote feature is multiplied by -3.5 and the sensor feature becomes -4*x-3.5. The sampled action is inverted. Random and stubborn behaviors are also available. Corrupted observations feed the node's own policy as well as outgoing messages. This is not a separate channel that only corrupts a transmitted message.

The Priority 3A experiment chooses targets randomly but uses **adversarial** behavior. Its name "random shock" describes which nodes are selected, not the action-corruption mechanism.

The protocol combines three changes at t_c: modified behavior, out-of-distribution observations, and removal of shocked nodes from the success criterion and reported return average. That creates a clear resilience demonstration, but does not isolate pure teammate-policy non-stationarity. An action-only shock with unchanged observations and a separately reported fixed-team objective would provide a stronger diagnostic.

The algorithm does not receive a shocked-node flag for its masks. The environment/controller does know the set, and uses it in defining operational-agent success. Make that information distinction explicit.

## 10. What the saved results establish

[run_priority_suite.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/run_priority_suite.py:23) runs ten training experiments with seed 42: three no-shock runs, three ring shock runs, and four scale-free hub/periphery runs. It hardcodes CPU. The ordinary runner can select CUDA, XPU, or CPU.

The existing summaries were recomputed using the actual metric function and matched for every stored metric. These are checks of saved-data consistency, not fresh training reproductions.

| Ring, N=10 | IPPO | Networked-PPO | BayesG variant |
|---|---:|---:|---:|
| No shock: mean training return | -5.61 | 1.10 | 5.57 |
| Shock: mean training return | -3.52 | -4.83 | 5.08 |
| Shock: instability as implemented | 19.42 | 25.69 | 8.89 |
| Shock: recovery index as implemented | 3 | 22 | 3 |
| Shock: average soft communication ratio | 0.00 | 1.00 | 0.748 |

Sources: [no-shock summary](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/priority2_no_shock/summary.json), [ring-shock summary](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/priority3_random_shock/summary.json).

The no-shock setting has 90 episodes; the ring-shock setting has 110 with a shock at episode 50. Those whole-run means should not be interpreted as a paired estimate of the effect of introducing a shock. Within each experiment, the algorithms use the same nominal settings, but different architectures consume randomness differently and may experience different episode lengths.

On the saved scale-free N=12 experiment, Networked-PPO's recovery index is 20 for hub shocks and 4 for periphery shocks; the BayesG variant reports 3 for both. In its hub run, average weights on physical edges incident to shocked nodes decline from 0.904 to 0.267; healthy-to-healthy edges remain about 0.910 to 0.901. Source: [hub/periphery summary](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/priority3_hub_vs_periphery/summary.json).

Use these as **single-seed observations** supporting a hypothesis, not statistical evidence that the ranking generalizes. Curves are training returns with raw traces and smoothing, not means and confidence intervals across seeds. Different model sizes and the BayesG-specific anomaly mechanism also complicate causal attribution.

Suggested figures, in teaching order:

1. [Topology overview](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/topologies_overview.png): explain physical communication constraints.
2. [No-shock comparison](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/priority2_no_shock/no_shock_comparison.png): explain the benefit of aggregating evidence.
3. [Ring shock comparison](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/priority3_random_shock/shock_comparison.png): show the disturbance and observed recovery.
4. [Hub/periphery comparison](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/priority3_hub_vs_periphery/hub_vs_periphery.png): introduce structural vulnerability.
5. [Edge weights](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/priority4_edge_pruning/bayesg_edge_pruning.png): show suppression, then explain the anomaly rule and needed ablation.

## 11. Metric definitions you should say accurately

[metrics.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/evaluation/metrics.py:9) is authoritative for the numbers; README descriptions differ.

| Label | Actual computation | Interpretation limit |
|---|---|---|
| Mean return | Mean of all training episode returns | Mixes early learning, pre-shock, and post-shock phases |
| Max return | Maximum of a moving average, normally width 10 | Not maximum raw episode return or asymptotic return |
| Convergence episode | First smoothed-array index reaching 90% of its positive maximum; a different rule for a nonpositive maximum | Zero-based window-start index; lacks smoothing endpoint offset and persistence requirement |
| Instability index | Population standard deviation in a window around the shock | Not variance; naturally includes both noise and any mean shift |
| Adaptation latency | First four-episode rolling mean reaching 85% of positive pre-shock mean; negative case uses pre_mean-1.5 | Not 90% recovery; index has a floor of 3 when a full four-episode window is used |
| Shock drop | Pre-window mean minus minimum of first 15 post-window episodes | Measures a worst observed drop rather than an average causal effect |
| Communication | BayesG: mean deterministic probability over existing directed nonself edges; fixed GNN=1; IPPO=0 | Weight/retention proxy, not bytes, latency, or measured network messages |

The runner numbers episodes from 1; the metric function slices a zero-based array directly at shock_step. For t_c=50, its pre-shock slice includes episode 50 and its post-shock slice begins at 51, although the intervention begins at 50. This one-episode alignment issue should be corrected before making precise recovery claims.

Soft masks usually do not remove an edge from computation or eliminate a real transmission. The logged ratio also does not count k rounds, feature width, or graph density. A value 0.75 means average retained probability/weight relative to available edges, not demonstrated 25% bandwidth savings.

## 12. Implementation limits to understand before questions

These are review findings, not changes made during this walkthrough.

1. **Central training process:** shared parameters and pooled trajectories approximate decentralized execution with constrained inputs; there is no implemented distributed optimizer or neighbor parameter consensus.
2. **Dense computation:** pairwise scoring and dense adjacency use N-by-N arrays even on sparse graphs. Do not transfer the original paper's scalability claim to this code.
3. **Strong anomaly inductive bias:** fixed feature thresholds, penalties, and initialization contribute to edge suppression. Genuine but unusual healthy measurements can also be suppressed.
4. **PPO with latent masks:** masks are resampled during updates, while stored log probabilities were conditional on rollout masks. The ratio omits mask-distribution probabilities and is not an exact joint (mask,action) ratio or an explicitly marginalized action ratio. A faithful stochastic-policy treatment needs further care.
5. **Intervened action data:** sampled actions are stored while overridden actions are executed, including data from shocked agents. This can be interpreted as optimizing a policy through an intervention/composition, but it is not ordinary PPO on the executed action distribution. Separating operational-agent training samples would make the intended learning question clearer.
6. **Timeouts:** termination and truncation are merged into one done flag, and the final value is zero. If the horizon is an artificial time limit on a continuing task, appropriate bootstrapping is missing; a finite-horizon episodic interpretation should be stated instead.
7. **Incomplete sweep:** [scaling_sweep.yaml](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/configs/scaling_sweep.yaml) describes a proposed matrix; the runner does not iterate over it. Saved priority results use N=10 or 12, not the full 5-to-100 scaling study. No wall-time/VRAM scaling metrics are recorded.
8. **Reproducibility metadata:** metrics JSON lacks a complete resolved configuration, checkpoints, and software/device versions. The suite source supplies many settings but is not a full reproducibility record.

The README and the existing guide-generation script include stronger claims in several of these areas. Use source behavior and the definitions above when preparing slides.

## 13. Why the main decisions are reasonable, and what they cost

| Choice | Reason it fits this project | Cost or alternative |
|---|---|---|
| One simple consensus environment | Keeps the communication mechanism inspectable | Validate later on official COGNAC or realistic control |
| Same PPO family across variants | Reduces changes to the optimizer when comparing encoders | Backbones are similar, but model capacities and priors still differ |
| Parameter sharing | Efficient for homogeneous agents; pools experience | Less suitable for independently evolving heterogeneous teammates |
| Tanh MLPs and small hidden width | Adequate starting point for a three-feature binary task | Width and activation choices are engineering defaults, not theory-derived optima |
| Fixed physical graph with adaptive weights | Respects which links physically exist | Adaptive weights cannot create new physical reachability |
| Multiple hops | Increases access to target evidence | Extra rounds, repeated information, and disturbance spread |
| Self-loops plus local projection | Retains local information alongside neighbors | Local evidence is also noisy; preservation is not enough by itself |
| Joint graph/actor/critic optimization | Makes communication responsive to task utility | Critic and policy gradients can influence the graph differently |
| Mostly-open initialization and prior | Makes useful communication available early | Initial 90% weights are engineered, and prior 75% is not aggressive sparsity |
| Controlled persistent shock | Gives a visible change point for adaptation analysis | Bundles sensor, action, and objective changes |
| Hub/periphery comparison | Tests how degree concentration affects propagation | Degree selection and unequal edge budgets need controls |
| YAML configuration | Makes settings easier to vary and review | Several mask constants are hardcoded and not exposed in the runner |

Do not claim every hyperparameter was theoretically derived or experimentally optimized. The checked-out evidence does not establish that.

## 14. A presentation sequence with speaker notes

| Slide | Main point | Suggested explanation or evidence |
|---|---|---|
| 1. Question | Can locally informed agents remain cooperative when neighbors change? | Give a traffic-light or sensor-network analogy; state that experiments here use a toy task |
| 2. Non-stationarity | Neighbor policies enter each agent's effective environment | Show the marginalized transition equation |
| 3. Network constraint | Agents cannot use arbitrary distant information | Topology overview; define N and k |
| 4. Literature map | The papers play different roles | BayesG=method; COGNAC=benchmark inspiration; Hu=related theory; DAPM/CIAO=motivation/extensions |
| 5. Actual task | Noisy local evidence about a shared hidden target | Show o_i and one episode; distinguish correct agreement from arbitrary agreement |
| 6. No communication | Shared IPPO acts on each observation separately | Actor, critic, and zero-message baseline |
| 7. Fixed communication | GNN aggregates neighbors for k rounds | One message-passing equation and local skip path |
| 8. Adaptive communication | Select useful available links | A*Z, edge features, KL prior, and explicit anomaly bias |
| 9. Learning | All methods use advantage-based PPO updates | Explain advantage, clipping, entropy in plain language |
| 10. Experiment | A persistent intervention starts at episode 50 | Distinguish random target selection from adversarial behavior; disclose operational-agent objective |
| 11. Healthy baseline | Communication helps in the saved runs | No-shock curves and single-seed qualification |
| 12. Shock and topology | Fixed communication can propagate corrupted evidence | Ring curve and hub/periphery results |
| 13. Mechanism | Masks suppress abnormal connections | Edge-weight figure; explain that a heuristic contributes |
| 14. Limits and next experiment | Isolate why it works and check generalization | Multi-seed experiments, heuristic-only control, action-only shocks, official COGNAC |

Suggested opening script:

> Each agent has incomplete information and can communicate only with nearby agents. Sharing information should help, but if some neighbors change behavior, the same network can spread misleading information. We compare three communication choices on a controlled consensus task and examine how graph structure changes the observed response to a disturbance.

Suggested results wording:

> In our saved seed-42 runs, the adaptive variant achieved higher mean training return and lower return fluctuation than fixed GNN communication under the combined shock. Its inferred weights decreased around perturbed nodes. Because the module includes an explicit anomaly rule and the experiment uses one seed, these results motivate ablations rather than establishing a general superiority claim.

## 15. Questions you are likely to be asked

**What is the project's contribution beyond implementing BayesG?** The intended contribution is an empirical study of topology, communication reach, and shock location. Current evidence is an initial controlled demonstration; the full scaling and statistical study remains unfinished. Do not claim a literature-wide novelty result without a broader review.

**Why use IPPO if the problem is cooperative?** Independent local decisions can learn from a shared cooperative reward. IPPO provides a reference for how much communication adds.

**Does parameter sharing make all actions identical?** No. A common function receives different local inputs and samples actions separately. It does couple training and reduces the diversity of policy parameters.

**Is the critic centralized?** Its input is local for IPPO and a k-hop embedding for the communication variants. There is no all-state critic, but the training process centrally pools samples and rewards include a global component.

**Why not use all available communication?** More messages can improve evidence under healthy conditions but also spread misleading signals. Which effect dominates is empirical and depends on the task and graph.

**Is the graph changing?** The physical graph stays fixed. The adaptive method changes weights over existing links; soft suppression is not necessarily a physically removed edge.

**Is this learned trust in teammates?** It is feature-conditioned weighting of communication channels. There is no explicit trust state, identity model, or partner-policy prediction.

**Can the agents identify every bad actor?** No such guarantee exists. Corruption that remains in the healthy feature range may evade the anomaly mechanism, while unusual healthy features may be suppressed.

**Does a recovery value of 3 mean exactly three episodes to relearn?** It is the earliest index allowed by the four-episode recovery window in these runs, with an additional shock alignment issue. It does not establish a precise relearning time or sustained recovery.

**Do you inherit the Automatica convergence guarantee?** No. That result concerns a specified distributed actor-critic procedure under assumptions that do not describe this deep PPO implementation.

**Did you reproduce BayesG's 167-agent traffic result?** No. That is a result of the original paper; the saved project suite uses a different task and smaller teams.

**Are these COGNAC benchmark results?** These are results on a custom consensus task inspired by graph-based benchmarks. The wrapper has not integrated the official package.

**What would you do next?** First correct metric alignment and report success rate and episode length separately. Then compare learned-plus-heuristic, heuristic-only, learned-only, and frozen-mask variants across multiple seeds; separate action and observation shocks. Finally use official COGNAC, vary N/k/topology with matched communication budgets, and measure real runtime, memory, and message counts.

## 16. Code reading and a small demo plan

Read these in order: [toy_consensus.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/environments/toy_consensus.py), [run_experiment.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/run_experiment.py), [actors.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/models/actors.py), [critics.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/models/critics.py), [ippo.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/algorithms/ippo.py), [gnn_comm.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/models/gnn_comm.py), [networked_ppo.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/algorithms/networked_ppo.py), [bayes_ego.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/models/bayes_ego.py), [bayesg.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/algorithms/bayesg.py), [shock_protocol.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/experiments/shock_protocol.py), then [metrics.py](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/evaluation/metrics.py).

With the project's dependencies installed, these short commands exercise the main training path. They are demonstrations, not substitutes for the longer saved experiments:

```bash
python src/experiments/run_experiment.py --config configs/smoke_test.yaml --algorithm ippo --shock_step -1 --output_dir /tmp/marl_demo/ippo
python src/experiments/run_experiment.py --config configs/smoke_test.yaml --algorithm networked_ppo --k_hops 2 --output_dir /tmp/marl_demo/networked
python src/experiments/run_experiment.py --config configs/smoke_test.yaml --algorithm bayesg --k_hops 2 --output_dir /tmp/marl_demo/bayesg
```

For matched shock comparisons, use the same config and shock flags for all three. For the saved study's exact nominal experiment settings, inspect the priority suite; configs/default.yaml uses different settings. The full suite writes into the existing results directories, so preserve existing artifacts before rerunning it.

## 17. Verification and source reading

The walkthrough was checked against all main environment, model, trainer, runner, shock, metric, suite, and test modules. All 27 Python source/test files parsed successfully. All seven metric fields matched in each of the ten saved suite summaries; the hub edge statistics were recomputed from stored masks. This verifies internal consistency of existing artifacts, not the provenance or repeatability of the original training runs.

The source contains 19 pytest cases after parametrization. On 2026-10-23T01:52:15.318514+05:30, a full pytest run passed all 19 tests, including the environment, graph generators/metrics, model shapes, and updates for all three trainers. Pytest reported 2.45 seconds; total process wall time was 3.35 seconds. The interpreter at /run/media/goldfinger/DevDrive/Projects/RL/.venv/bin/python was reused from the neighboring RL project, with imports verified against this checkout. [Saved test report](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/test_runs/2026-10-22T20-22-15Z/README.md), [full output](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/test_runs/2026-10-22T20-22-15Z/pytest_output.txt), and [JUnit XML](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/test_runs/2026-10-22T20-22-15Z/junit.xml) record the run; run_summary.json includes dependency versions, the revision, and source hashes. A subsequent verification executed all ten priority-suite training experiments on CPU into an isolated directory; fresh numerical outputs differ from the original saved runs. [Reproduction report](/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/verification/2026-10-22T20-25-07Z/README.md). Markdown code links and referenced source/result files were checked for existence and valid line numbers where supplied.

### Supplied primary papers

- [BayesG PDF](/run/media/goldfinger/DevDrive/Projects/RL/papers/BayesG_NeurIPS_2025.pdf): Sections 3-4 and 5.1.2; latent graph, variational objective, and original architecture.
- [COGNAC PDF](/run/media/goldfinger/DevDrive/Projects/RL/papers/COGNAC_NeurIPS_2025.pdf): Sections 2 and 2.1.2; benchmark and original consensus formulation.
- [Policy Consensus PDF](/run/media/goldfinger/DevDrive/Projects/RL/papers/Distributed_Entropy_Policy_Consensus_2024.pdf): abstract and Sections 3-6; objective, parameter consensus, assumptions, practical method.
- [Adaptive Partner Modeling PDF](/run/media/goldfinger/DevDrive/Projects/RL/papers/Adaptive_Partner_Modeling_2024.pdf): abstract and partner-model/adaptive-rollout sections; DAPM mechanisms.
- [CIAO PDF](/run/media/goldfinger/DevDrive/Projects/RL/papers/Open_Ad_Hoc_Teamwork_CIAO_ICML_2024.pdf): Sections 1-4; open teams, type inference, affinity graphs, cooperative-game theory.
- [Project topic](/run/media/goldfinger/DevDrive/Projects/RL/Project Topic): the proposed research direction and planned N/topology/k sweeps.

Additional primary background: [PPO](https://arxiv.org/abs/1707.06347), [GAE](https://arxiv.org/abs/1506.02438), [GCN](https://arxiv.org/abs/1609.02907), [Concrete](https://arxiv.org/abs/1611.00712), and [Gumbel-Softmax](https://arxiv.org/abs/1611.01144).
