# SCT-Experiments

These notebooks reproduce experiments from [Self-Confirming Transformer for Belief-Conditioned Adaptation in Offline Multi-Agent Reinforcement Learning](https://arxiv.org/html/2310.04579v2#S5) by Tao Li, Juan Guevara, Xinhong Xie, and Quanyan Zhu. SCT learns offline to predict an opponent’s next action and uses that prediction to choose its own action during frozen evaluation.

Run the notebooks in order. Notebook 03 uses the per-seed results from notebook 02, with the same profile and seed.

- [Iterated Prisoner’s Dilemma](notebooks/01_iterated_prisoners_dilemma.ipynb) reports payoff, forecast accuracy, and action traces against familiar and held-out opponents.
- [Particle environment benchmarks](notebooks/02_particle_environment_benchmarks.ipynb) trains online MATD3 and MADDPG, builds the three offline datasets per environment, and compares SCT, MADT, RMADT, BC, MA-BCQ, and OMAR across five prey policies and a blend sweep.
- [Belief conditioning ablation](notebooks/03_belief_conditioning_ablation.ipynb) compares prediction accuracy, return, and seed-matched return differences for SCT, RMADT, and MADT.

## Run on Windows with CUDA

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"
.venv\Scripts\python -m training.run_notebooks --profile debug --device cuda --seed 2025
.venv\Scripts\python -m training.run_notebooks --profile paper --device cuda --seed 2025
```

You can also select the matching Python kernel and set `PROFILE`, `DEVICE`, and `SEED` in each notebook’s first code cell. The `debug` profile runs the whole grid with 100 online steps per scenario and algorithm, 100 transitions per dataset, and three evaluation seeds. Its outputs validate the pipeline. The `paper` profile starts from one million online steps per scenario and algorithm, collects one million transitions per quality and scenario, and evaluates with 100 seeds per condition. The full run entails four million online steps and six million offline collection steps before all offline training and evaluation finish.

The runner writes rendered notebooks, online validation curves, checkpoints, dataset shards, and per-seed scores under `artifacts/<profile>/seed-<seed>/`. Set `SCT_ARTIFACT_ROOT` to store them elsewhere. Rerun the same command to resume from saved progress. The notebooks in GitHub show the profile and device associated with their saved outputs.

The paper omits the online training budget, medium checkpoint cutoff, chosen return-conditioning targets, and treatment of zero prey actions. The notebooks document the settings used here and surface raw scores when the normalization anchors do not define a valid scale. The particle scenarios and offline baselines are local implementations of the cited methods.
