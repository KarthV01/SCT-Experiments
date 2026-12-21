# Validation-selected expert OMAR follow-up

The expert OMAR validation return peaked before the end of the 10,000-update research budget in both environments. This exploratory follow-up selects the earliest checkpoint with the highest mean return on the original 16 validation seeds. It recreates the training prefix with the same seed, expert dataset, CUDA build, and optimizer, and verifies that its recorded losses and validation returns match the original prefix.

Run from the CUDA environment with the completed expert research artifacts available.

```powershell
python -u -m training.omar_validation --seed 2025
```

The benchmark evaluates the reproduced checkpoint on the same 100 seeds and five prey policies as the existing 10,000-update expert OMAR model. The paired output reports raw return differences on each seed, with normalized return from the same reference anchors. Reported standard deviations describe variation across evaluation episodes from one fit per scenario. Checkpoints, validation curves, and comparisons are saved under `artifacts/research/seed-2025/supplemental/omar-validation`.
