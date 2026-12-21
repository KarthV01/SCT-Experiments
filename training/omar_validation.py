"""Reproduce the expert OMAR checkpoint selected using the validation curve."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import torch

from environments.particles import SCENARIOS
from .experiment import Run, atomic_write, make_run
from .particle_data import ParticleDataset
from .particle_experiment import OPPONENTS, evaluate_particles, fit_particle_dataset


@dataclass(frozen=True)
class ValidationSelectedRun(Run):
    updates: int

    @property
    def profile(self):
        return replace(super().profile, baseline_updates=self.updates)


def reproduce(base, scenario):
    original = base.path / scenario
    original_curve = pd.read_csv(original / "offline" / "expert" / "OMAR.csv").sort_values("step")
    if original_curve.step.iloc[-1] != base.profile.baseline_updates:
        raise ValueError(f"The original expert OMAR fit is incomplete for {scenario}.")
    best = original_curve.loc[original_curve.validation_return.idxmax()]
    updates = int(best.step)
    destination = base.path / "supplemental" / "omar-validation"
    run = ValidationSelectedRun(base.name, base.seed, base.device, destination, updates)
    output = destination / scenario
    for source in (
        "online/MATD3-expert.pt",
        "online/MADDPG-expert.pt",
        "evaluation/normalization.csv",
        "evaluation/normalization_per_seed.csv",
    ):
        path = output / source
        if not path.is_file():
            atomic_write(path, lambda temporary: copyfile(original / source, temporary))

    print(f"{scenario}: selected update {updates:,} by validation return {best.validation_return:.5f}.", flush=True)
    dataset = ParticleDataset(original / "datasets" / "expert", scenario, run.profile.transitions)
    training = fit_particle_dataset(run, scenario, "expert", dataset, methods=("OMAR",))
    curve = pd.read_csv(output / "offline" / "expert" / "OMAR.csv")
    expected = original_curve.loc[original_curve.step.le(updates)]
    np.testing.assert_array_equal(curve.step, expected.step)
    metrics = ["training_loss", "validation_return"]
    np.testing.assert_allclose(curve[metrics], expected[metrics], rtol=0, atol=1e-10)
    atomic_write(output / "training_summary.csv", lambda path: training.to_csv(path, index=False))

    early, anchors = evaluate_particles(run, scenario, qualities=("expert",), methods=("OMAR",))
    reference = pd.concat([
        pd.read_csv(original / "evaluation" / "expert" / "OMAR" / f"{opponent}.csv").assign(opponent=opponent)
        for opponent in OPPONENTS
    ], ignore_index=True)
    selected = early[["opponent", "seed", "raw_return", "normalized_return"]].rename(columns={
        "raw_return": "raw_return_selected", "normalized_return": "normalized_return_selected",
    })
    fixed = reference[["opponent", "seed", "raw_return"]].rename(columns={"raw_return": "raw_return_fixed"})
    paired = selected.merge(fixed, on=["opponent", "seed"], how="outer", validate="one_to_one", indicator=True)
    if len(paired) != len(OPPONENTS) * base.profile.evaluation_runs or not paired["_merge"].eq("both").all():
        raise ValueError(f"The frozen evaluations do not share the expected seeds for {scenario}.")
    paired = paired.drop(columns="_merge")
    scale = anchors["expert"] - anchors["random"]
    paired["normalized_return_fixed"] = (
        100 * (paired.raw_return_fixed - anchors["random"]) / scale if anchors["gap_ci_low"] > 0 else np.nan
    )
    paired["raw_difference"] = paired.raw_return_selected - paired.raw_return_fixed
    paired.insert(0, "environment", scenario)
    paired.insert(1, "selected_updates", updates)
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2025)
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    base = make_run(root, "research", options.seed, "cuda")
    print(f"PyTorch {torch.__version__}, {base.device}, seed {base.seed}", flush=True)
    destination = base.path / "supplemental" / "omar-validation"
    comparisons = pd.concat([reproduce(base, scenario) for scenario in SCENARIOS], ignore_index=True)
    atomic_write(destination / "comparison_per_seed.csv", lambda path: comparisons.to_csv(path, index=False))
    grouping = ["environment", "selected_updates", "opponent"]
    summary = comparisons.groupby(grouping, sort=False).agg(
        seeds=("seed", "count"),
        selected_raw_mean=("raw_return_selected", "mean"), selected_raw_sd=("raw_return_selected", "std"),
        fixed_raw_mean=("raw_return_fixed", "mean"), fixed_raw_sd=("raw_return_fixed", "std"),
        selected_normalized_mean=("normalized_return_selected", "mean"),
        fixed_normalized_mean=("normalized_return_fixed", "mean"),
        paired_raw_difference_mean=("raw_difference", "mean"),
        paired_raw_difference_sd=("raw_difference", "std"),
    ).reset_index()
    atomic_write(destination / "comparison_summary.csv", lambda path: summary.to_csv(path, index=False))
    print(summary.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
