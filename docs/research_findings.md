# Reduced-scale Self-Confirming Transformer reproduction

## Scope

We evaluated whether an offline-trained SCT can forecast opponent actions and change its own behavior when the opponent changes. The study uses the published IPD tournament design and a smaller particle benchmark with the paper’s transformer dimensions. The particle datasets contain 100,000 transitions each and use the initial 100,000-step online collector budget. The implementation and metric differences are documented in the [reproduction audit](reproduction_audit.md).

## Iterated Prisoner’s Dilemma

| Training roster | Table 5 roster payoff | Prediction accuracy | Memory roster payoff | Prediction accuracy |
| --- | ---: | ---: | ---: | ---: |
| Pavlov included | 3,964.7 ± 452.5 | 98.08 ± 1.61% | 2,823.0 ± 121.4 | 93.57 ± 1.81% |
| Paper’s explicit list | 4,328.3 ± 242.2 | 98.65 ± 0.33% | 1,234.7 ± 1,354.8 | 92.90 ± 4.44% |
| Published SCT | 4,840 | 97.82% | 2,752 | 90.9% |

Reproduction values are means and sample standard deviations across three independently trained models per roster. Evaluations are deterministic. The common 17-strategy roster includes Pavlov, which the paper’s text omits from the training list while its Table 5 includes it. The two reproduced rosters gave different held-out payoffs and similarly high forecast accuracy. The paper-list seed-2025 fit scored zero across the memory roster despite forecasting 98.0% of moves correctly. [Li et al., Tables 5–6](https://arxiv.org/html/2310.04579v2#S5).

All six fits completed 2,000 updates. Held-back matchup loss fell from 0.242–0.297 at the first logged checkpoint to 0.138–0.152 at the end. Frozen validation payoff varied more sharply between checkpoints. The supervised losses show improved prediction and imitation on familiar matchups, while the game traces reveal weaker evidence for learning a best response.

Five of six fits cooperated on every round against Always Cooperate, Tit for Tat, and Pavlov. The sixth defected 50 times against Always Cooperate and earned 400 points. It repeatedly provoked Pavlov and scored 249, without reaching lasting mutual cooperation. Against Always Defect, five fits defected on at least 50 rounds, compared with zero in the archived debug run. The paper reports exploitation of Always Cooperate and a stable cooperative recovery after Pavlov retaliation. The exploitation was rare and the recovery did not reproduce in these runs. [Li et al., Table 7 and accompanying discussion](https://arxiv.org/html/2310.04579v2#S5).

In the added switches, sustained forecast recovery took 6–14 rounds for cooperation to defection and 5–18 for defection to cooperation. Cooperation rates never changed after the first type of switch, and no fit increased cooperation after the reverse switch. Across the two training rosters, all 18,018 demonstrated ego actions following ten consecutive rounds of mutual cooperation were cooperative. That label distribution gives the imitation objective little signal to exploit a cooperative history, even when its forecast is accurate.

## Particle results on the expert datasets

SCT had the highest mean raw return in five of the ten expert comparisons across the two environments and five core opponents. The paper reports first place in all ten. In our runs, MA-BCQ led against Random and Still in both environments, and MADT led against MATD3 in Simple Tag. SCT led against MADDPG and Blend in both environments, and against MATD3 in Simple World. Each mean uses 100 matched episodes from one independently fitted policy per method, environment and quality. [Li et al., Table 2](https://arxiv.org/html/2310.04579v2#S5).

Against the 50% Blend prey, the paired SCT gain over RMADT was 6.84 raw points in Tag and 3.76 in World. The gains over MADT were smaller at 2.37 and 2.03 points. Against Still, SCT trailed MADT by 8.08 and 9.19 points. These are comparisons of individual fitted models under paired initial states and prey draws.

Expert SCT predicted the selected MATD3 prey’s move accurately in roughly nine out of ten steps. Both SCT and RMADT achieved zero accuracy on Still and below 0.8% on Random. SCT’s mean squared error against Still was 0.446 in Tag and 0.490 in World, confirming nonzero forecasts beyond the choice of zero-action threshold. About 79% of Tag collection episodes and 84% of World episodes held the same saturated prey action corner in at least 23 of 25 steps. Prey direction varied across initial states. This persistence helps explain why high MATD3 prediction accuracy did not translate to the other opponents. [Li et al., Table 3](https://arxiv.org/html/2310.04579v2#S5).

Expert SCT's validation return improved from −117.74 to −110.93 in Tag and −123.72 to −100.41 in World as imitation loss decreased. OMAR's validation return deteriorated from an early peak in both environments, reaching −207.95 in Tag and −221.71 in World at the final checkpoint. The fixed budgets provide an equal protocol across the runs, while the validation curves show that several policies had yet to stabilize. The paired normalization gap was positive in both environments, about 83 points, and both anchor returns were negative. Read the raw rewards alongside the normalized results.

In a separate OMAR follow-up, selection used the original validation curves and chose 1,250 updates in Tag and 1,750 in World. Those checkpoints reproduced the original training and validation metrics up to the selected update. On the same frozen 100-seed test, mean raw returns improved by 36–40 points across the five Tag opponents and 41–53 points in World. They still trailed the leading expert policy in every condition. The main benchmark keeps the 10,000-update comparisons. [Supplementary OMAR results](omar_validation.md).

## Completion status

All four particle online fits reached 100,000 live steps and all six 100,000-transition datasets are saved. MATD3 stages were selected at 0, 15,000 and 95,000 steps in Tag, and at 0, 15,000 and 100,000 in World. On 64 additional matched starts against the same frozen expert prey, the expert-versus-medium raw return gap was 14.27 in Tag (95% paired bootstrap interval 10.72–18.36) and 12.67 in World (7.38–18.99). Both expert datasets had fewer than one catch per episode on average and over 77% of joint action coordinates at magnitude above 0.99. Both expert offline grids and their blend and belief ablations have finished. The medium and random offline grids are in progress.
