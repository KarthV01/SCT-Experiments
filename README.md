# SCT-Experiments

These notebooks outline experiments based on [Self-Confirming Transformer for Belief-Conditioned Adaptation in Offline Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2310.04579v2) by Tao Li, Juan Guevara, Xinhong Xie, and Quanyan Zhu. They follow [Section 5 of the revised paper](https://arxiv.org/html/2310.04579v2#S5).

SCT learns offline to predict an opponent’s next action and uses that prediction when choosing its own action during online evaluation. The notebooks cover repeated-game behavior, performance under opponent policy shifts, and the contribution of belief conditioning.

- [Iterated Prisoner’s Dilemma](notebooks/01_iterated_prisoners_dilemma.ipynb) evaluates belief accuracy and payoff against familiar and unseen scripted opponents.
- [Particle environment benchmarks](notebooks/02_particle_environment_benchmarks.ipynb) compares SCT with offline baselines in simple-tag and simple-world across training dataset qualities and prey policies.
- [Belief conditioning ablation](notebooks/03_belief_conditioning_ablation.ipynb) uses the benchmark runs to compare SCT, MADT, and RMADT and relate opponent prediction accuracy to return.

Each notebook contains the experiment plan and intended outputs. Implementation and experiment runs are pending.
