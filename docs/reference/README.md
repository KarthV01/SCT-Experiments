# Published particle benchmark

`particle_tables.csv` transcribes the normalized return mean and standard deviation from Table 2 and the opponent prediction accuracy from Table 3. The 180 rows use the repository's environment, dataset, algorithm, and opponent names. Prediction accuracy is populated for the 60 SCT and RMADT rows. The published `Blend` results use a 50% blend. The paper reports 100 evaluation runs for Table 2. [Li et al., 2025, §5, Tables 2–3](https://arxiv.org/html/2310.04579v2#S5) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Join the paper columns to the output of `benchmark_summary()` to compare matching configurations. The raw return and the fitted normalization anchors are measured in the research runs. The normalized values from the paper use the authors' experimental setup and normalization anchors so direct numerical differences also reflect changes in scale.

```python
import pandas as pd

paper = pd.read_csv(root / "docs/reference/particle_tables.csv")
keys = ["environment", "dataset", "algorithm", "opponent"]
comparison = research_summary.merge(paper, on=keys, how="left", validate="one_to_one")
```
