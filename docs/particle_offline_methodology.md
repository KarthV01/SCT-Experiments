# Particle offline methodology

## Research fit and evaluation commands

The offline worker accepts a scenario, quality and method subset. Set `SCT_ARTIFACT_ROOT` to the directory containing `research/seed-2025` when running in a separate worktree. The expert run used CUDA for all six methods. For a fresh expert run with the same setup, run these commands in order.

```powershell
python -m training.run_particle_offline fit --device cuda --qualities expert
python -m training.run_particle_offline evaluate --device cuda --qualities expert
```

On the RTX 4070 laptop, the timed baseline updates favored single-thread CPU execution for OMAR. MA-BCQ had similar timings on both devices. The medium and random fits use the same PyTorch build and update counts, with both baselines on the CPU so their fits can overlap transformer work. Start each command in a separate shell against the same artifact directory. One evaluation worker writes the shared reports after each dataset's fits finish.

```powershell
python -m training.run_particle_offline fit --device cuda --qualities medium random --methods SCT MADT RMADT BC
python -m training.run_particle_offline fit --device cpu --threads 1 --qualities medium random --methods MA-BCQ OMAR
python -m training.run_particle_offline evaluate --device cuda --qualities medium random --wait-hours 6
```

The recorded CUDA fits continued with separate Tag and World workers after the Tag medium SCT checkpoint. CPU baseline fits used the same scenario split after completing Tag medium MA-BCQ. To run either split, add `--scenarios simple_tag` to one fit command and `--scenarios simple_world` to a second. A timed spot check during another fit measured 0.273 seconds per World SCT update across 24 updates. The scenario split leaves the data, model initialization and optimizer budgets unchanged.

Fit workers write each model's optimizer checkpoint, learning curve, and training summary in `research/seed-2025/<scenario>/offline/<quality>`. The evaluator records raw and normalized returns by seed, and its `--wait-hours` option lets it start before the fit workers finish. Restart the same fit command on the same device to use the periodic optimizer checkpoint.

The research profile trains a fresh model and optimizer for each environment, dataset quality, and algorithm. Models only sample the respective frozen MATD3 trajectories. Predator observations are inputs. Logged prey actions supervise the two belief heads. MADDPG, Random, Still, and Blend produce no training records. The same scenario-level MATD3 prey is used in the final benchmark across dataset qualities. It comes from the selected high-performing checkpoint and also generated the expert-candidate dataset. The random and medium datasets use their corresponding MATD3 checkpoints. This keeps opponent identity fixed when comparing collection quality. [SCT paper, sections 3–5](https://arxiv.org/html/2310.04579v2)

## Transformer implementation

The research-profile SCT uses a causal observation, belief, and action sequence for each predator. The three local streams share an attention backbone. Their observation states are concatenated to predict one prey action, which then conditions all three local action predictions. As in the paper's first-order approximation, gradients do not propagate through generated action and belief values. Continuous SCT and RMADT each minimize predator-action MSE plus unweighted prey-action MSE. MADT uses only the predator-action loss. MADT and RMADT share the same local observation/action architecture and settings. RMADT predicts prey actions from concatenated observation states. Its predator heads operate directly on their local states. The research transformers all use zero dropout. The older profiles keep their original single stream for the predator team and their original dropout values. [SCT paper, sections 4–5 and Figure 4](https://arxiv.org/html/2310.04579v2)

All three research transformers use the same normalized team return-to-go feature appended to each predator observation. The paper's trajectory notation uses separate return tokens. This implementation reuses the repository's feature representation. The initial evaluation target is the 90th percentile of the training dataset's episode returns, divided by 100 at the input. The observed team reward reduces the remaining target after each action. The paper refers to a return-target grid search and omits its grid and chosen values. The training-only quantile is fixed for each dataset before validation and testing. SCT uses generated previous actions during offline training. MADT and RMADT use recorded previous actions during training and generated actions during rollout. Their causal masks hide the action being predicted. [SCT paper, sections 3, 4 and 6](https://arxiv.org/html/2310.04579v2)

## Offline baselines

BC uses the flattened, padded joint predator observation history and minimizes the MSE of the next joint action. It uses three ReLU hidden layers and 0.1 dropout. The local MA-BCQ baseline uses one conditional action VAE and perturbation actor per predator, twin sets of local critics, and a separate monotonic mixer for each set. It blends the mixed twin values for action selection and bootstrapping. The paper describes a QMixer taking all six values. The local OMAR baseline uses per-agent twin critics, a conservative log-sum-exp penalty, and a cross-entropy-method action search for actor rectification. The paper used the official OMAR implementation. The local implementation shares the intended mechanism and differs in its Q architecture, conservative samples, and optimizer. Both baselines use the repository's team reward, shared AdamW optimizer, and the reduced update budgets. Comparisons with the paper's baseline scores are approximate. [SCT paper, section 5](https://arxiv.org/html/2310.04579v2)

## Validation and evaluation

Offline validation runs frozen rollouts on 16 matched initialization seeds against the same frozen MATD3 checkpoint that collected each dataset. These seeds are disjoint from collection, online model validation, and the final benchmark. The training loss and validation returns are recorded at periodic optimizer checkpoints. SCT and RMADT also record validation prey-action MSE. The benchmark evaluates each policy on 100 matched seeds per opponent and initializes a fresh per-episode history. Blend coins and the random prey action draws are matched by seed across algorithms and blend probabilities. Each seed provides an episode return from one set of trained weights. Its standard deviation measures evaluation variability across initializations and stochastic prey draws.

The paper's belief accuracy uses a relative error threshold of 10%. For a zero prey action, the comparison uses absolute tolerance 0.001. The paper does not specify this case. Belief MSE and mean action norms are also recorded, so an almost stationary prey or a collapsed prediction can be identified separately. Raw returns sum the undiscounted predator rewards. Normalization uses uniform-random and high-performing MATD3 predators against the same frozen high-performing MATD3 prey. The research results report the paired bootstrap 95% interval for the difference of anchor means. Normalized scores are undefined when this interval includes zero or lies below zero. The raw scores and anchor returns remain available. [SCT paper, section 5](https://arxiv.org/html/2310.04579v2)
