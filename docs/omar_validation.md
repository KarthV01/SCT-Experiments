# Validation-selected expert OMAR follow-up

The expert OMAR validation return peaked before the end of the 10,000-update research budget in both environments. This exploratory follow-up selects the earliest checkpoint with the highest mean return on the original 16 validation seeds. It recreates the training prefix with the same seed, expert dataset, CUDA build, and optimizer, and verifies that its recorded losses and validation returns match the original prefix.

Run from the CUDA environment with the completed expert research artifacts available.

```powershell
python -u -m training.omar_validation --seed 2025
```

The benchmark evaluates the reproduced checkpoint on the same 100 seeds and five prey policies as the existing 10,000-update expert OMAR model. The paired output reports raw return differences on each seed, with normalized return from the same reference anchors. Reported standard deviations describe variation across evaluation episodes from one fit per scenario. Checkpoints, validation curves, and comparisons are saved under `artifacts/research/seed-2025/supplemental/omar-validation`.

## Observed results

Both CUDA reruns matched every logged training loss and validation return through the selected update. Simple Tag's validation return was −167.76 at 1,250 updates and −207.95 at 10,000. Simple World's was −151.21 at 1,750 updates and −221.71 at 10,000.

| Environment | Prey | Selected raw mean | 10,000-update raw mean | Paired gain |
| --- | --- | ---: | ---: | ---: |
| Simple Tag | MATD3 | −172.00 | −209.60 | +37.60 |
| Simple Tag | MADDPG | −139.77 | −175.82 | +36.06 |
| Simple Tag | Random | −93.17 | −129.94 | +36.77 |
| Simple Tag | Still | −92.10 | −131.70 | +39.59 |
| Simple Tag | Blend | −141.07 | −180.33 | +39.27 |
| Simple World | MATD3 | −136.68 | −187.52 | +50.83 |
| Simple World | MADDPG | −147.63 | −197.20 | +49.57 |
| Simple World | Random | −88.21 | −129.18 | +40.97 |
| Simple World | Still | −85.75 | −131.79 | +46.03 |
| Simple World | Blend | −114.21 | −167.37 | +53.16 |

The validation-selected checkpoint improved mean return against all five prey policies in each environment. It still fell 37–67 raw points below the best model in every expert cell. The results show sensitivity to the update budget for these two fits. Training-seed variability in that sensitivity remains unmeasured.
