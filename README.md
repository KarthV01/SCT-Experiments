# SCT-Experiments

These notebooks reproduce experiments from [Self-Confirming Transformer for Belief-Conditioned Adaptation in Offline Multi-Agent Reinforcement Learning](https://arxiv.org/html/2310.04579v2#S5) by Tao Li, Juan Guevara, Xinhong Xie, and Quanyan Zhu. SCT learns offline to predict an opponent’s next action and uses that prediction to choose its own action during frozen evaluation.

Run the notebooks in order. Notebook 03 uses the per-seed results from notebook 02, with the same profile and seed.

- [Iterated Prisoner’s Dilemma](notebooks/01_iterated_prisoners_dilemma.ipynb) reports payoff, forecast accuracy, and action traces against familiar and held-out opponents.
- [Particle environment benchmarks](notebooks/02_particle_environment_benchmarks.ipynb) trains online MATD3 and MADDPG, builds the three offline datasets per environment, and compares SCT, MADT, RMADT, BC, MA-BCQ, and OMAR across five prey policies and a blend sweep.
- [Belief conditioning ablation](notebooks/03_belief_conditioning_ablation.ipynb) compares prediction accuracy, return, and seed-matched return differences for SCT, RMADT, and MADT.

## Run on Windows with CUDA

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
New-Item -ItemType Directory -Force artifacts/research | Out-Null
$env:PYTHONUTF8 = '1'
.venv\Scripts\python -u -m training.run_notebooks --profile research --device cuda --seed 2025 2>&1 | Tee-Object -FilePath artifacts/research/notebooks.log -Append
```

The research runner executes the IPD sensitivity analysis, the particle benchmark, the paired belief ablation, and the consolidated report. Particle online training uses CPU because the small actor and critic networks ran faster there in the hardware benchmark. IPD and particle offline fitting use the selected device. For the priority run, add `--qualities expert` to the command. Omit that flag or select additional qualities to extend a completed priority run. Add `--notebooks 01`, `--notebooks 02 03`, or `--notebooks 04` to run those stages separately. A rerun with the same seed, profile, device and artifact directory reuses saved progress. Use a fresh artifact directory when changing the algorithm, budget, or split.

The recorded run used Python 3.13.3, PyTorch `2.16.0+cpu` for online training and particle collection, and PyTorch `2.11.0+cu128` for offline work. To reproduce the split configuration, run the collectors with the CPU wheel first. Each scenario uses one CPU thread and can run in a separate PowerShell session against the same artifact directory.

```powershell
python -m venv .venv-cpu
.venv-cpu\Scripts\python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.venv-cpu\Scripts\python -m pip install -r requirements.txt
.venv-cpu\Scripts\python -u -m training.particle_online_research --scenarios simple_tag simple_world --seed 2025 --device cpu --threads 1
```

After the collectors finish, run the expert fits and frozen evaluation in the CUDA environment.

```powershell
.venv\Scripts\python -u -m training.run_particle_offline fit --device cuda --qualities expert
.venv\Scripts\python -u -m training.run_particle_offline evaluate --device cuda --qualities expert
```

Run the CUDA notebook command with `--notebooks 01 02 03 --qualities expert` to fit IPD and render the expert results. IPD uses three consecutive training seeds and runs each seed with and without Pavlov in the training tournament. The notebook seed sets the start of that triplet. For the recorded medium and random runs, use the split commands in the [particle offline methodology](docs/particle_offline_methodology.md). Once those finish, run the CUDA notebook command with `--notebooks 02 03 04` and omit `--qualities` to render the full reports from saved results.

## Profiles and results

| Setting | Debug | Research | Paper profile |
| --- | ---: | ---: | ---: |
| Online steps per algorithm and environment | 100 | 100,000 | 1,000,000 |
| Transitions per dataset | 100 | 100,000 | 1,000,000 |
| Transformer context / batch size | 4 / 8 | 20 / 64 | 20 / 64 |
| Transformer hidden dimension / layers / heads | 32 / 1 / 1 | 128 / 3 / 1 | 128 / 3 / 1 |
| Steps per offline epoch | 4 | 1,000 | 10,000 |
| Medium and expert transformer epochs | 1 | 1 | 1 |
| Random transformer epochs | 2 | 10 | 10 |
| Behavior cloning epochs | 1 | 15 | 15 |
| MA-BCQ and OMAR updates per method | 4 | 10,000 | 100,000 |
| IPD updates per model | 30 | 2,000 | 2,000 |
| Particle evaluation seeds per configuration | 3 | 100 | 100 |

The three offline transformer architectures use AdamW with learning rate and weight decay both `1e-4`. The research particle online budget is a local compute choice. The original paper specifies dataset sizes and offline hyperparameters, and leaves the online budget and stage cutoff open. [Li et al., Table 1 and Section 5](https://arxiv.org/html/2310.04579v2#S5).

- [Research results notebook](notebooks/04_results.ipynb)
- [Research findings](docs/research_findings.md)
- [Implementation audit and deviations](docs/reproduction_audit.md)
- [Research run evidence and artifact checksums](docs/results/research/README.md)
- [Saved debug results](notebooks/04_results_debug.ipynb)

For historical runs use `python -m training.run_notebooks --profile debug --device cpu --seed 2025` or `python -m training.run_notebooks --profile paper --device cuda --seed 2025`. The `paper` profile retains the historical implementation and is provided as a reproduction configuration. The research notebooks and results are separate from the original notebooks.

The runner writes rendered notebooks, checkpoints, dataset shards, training curves, and per-seed scores under `artifacts/<profile>/seed-<seed>/`. The research IPD variants share tournament datasets under `artifacts/research/ipd-datasets/`, with weights and scores under each training seed. Set `SCT_ARTIFACT_ROOT` to an absolute path to choose another output directory. Bulk trajectory and checkpoint files are stored locally. The repository contains the rendered evidence and the code and commands that generated it.
