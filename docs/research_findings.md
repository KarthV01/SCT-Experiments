# Reduced-scale Self-Confirming Transformer reproduction

## Scope

We evaluated whether an offline-trained SCT can forecast opponent actions and change its own behavior when the opponent changes. The study uses the published IPD tournament design and a smaller particle benchmark with the paper’s transformer dimensions. The particle datasets contain 100,000 transitions each and use the initial 100,000-step online collector budget. The implementation and metric differences are documented in the [reproduction audit](reproduction_audit.md).

## IPD preliminary result

The first completed fit used seed 2025 with Pavlov in the tournament. SCT earned 4,399 points against the 17-strategy Table 5 roster and predicted 99.18% of moves correctly. The paper reports 4,840 points and 97.82% accuracy. Against the ten memory challengers, the local fit earned 2,683 points and forecast 91.9% of moves correctly. [Li et al., Tables 5–6](https://arxiv.org/html/2310.04579v2#S5).

The model cooperated throughout its matches with Always Cooperate, Tit for Tat, and Pavlov, earning 300 each. It defected in 97 rounds against Always Defect, up from zero in the archived debug run. The paper reports exploiting Always Cooperate and recovering after a round of Pavlov retaliation. This fit never initiated the defection that would test Pavlov retaliation. [Li et al., Table 7 and accompanying discussion](https://arxiv.org/html/2310.04579v2#S5).

In the added cooperation-to-defection switch, SCT forecast the new action after nine rounds and continued cooperating through round 100. In the reverse switch it forecast cooperation after twelve rounds and defected for all fifty post-switch rounds, earning 250 points in that phase. These traces show that the learned belief and the learned action can respond differently to a shift. Among 9,864 training labels following ten rounds of mutual cooperation in this fit’s split, all labels were cooperative. This is consistent with imitation maintaining cooperation under a familiar history.

## Completion status

The Pavlov-inclusive seed-2025 IPD fit and frozen evaluations have finished. The other IPD fits and the particle benchmark are in progress. This interim summary describes the completed fit only.
