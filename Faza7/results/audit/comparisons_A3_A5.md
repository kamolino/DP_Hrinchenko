Primary comparisons (declared in Phase 7 before these statistics were computed; the Phase 6 success rates were already known): validated success S, paired by training seed offset and scene, hierarchical bootstrap (seed pairs, then scenes, 10 000 resamples), Holm correction over the three tests.

| Comparison | Δ S per seed pair 0 / 10000 / 20000 [pp] | Mean Δ [pp] | 95 % CI (seed+scene bootstrap) | bootstrap p | Holm p |
|---|---|---|---|---|---|
| A3: mixed − single | +0.0 / +4.6 / +3.4 | +2.7 | -1.2 … +6.4 | 0.156 | 0.469 |
| A4: with − without disturbance penalty | -4.8 / +2.6 / -2.6 | -1.6 | -6.1 … +3.1 | 0.471 | 0.942 |
| A5: with − without one-hot ID | -0.4 / -1.0 / -0.6 | -0.7 | -3.5 … +2.2 | 0.660 | 0.942 |

Exploratory: A3 mixed − single on the other metrics (same pairing and bootstrap; no correction).

| Metric (mixed − single) | Per seed pair 0 / 10000 / 20000 | Mean Δ | 95 % CI (seed+scene bootstrap) |
|---|---|---|---|
| steps per scene | -238.95 / -47.67 / -179.57 | -155.40 | -286.21 … -16.19 |
| repair phases per scene | -0.24 / -0.01 / -0.30 | -0.19 | -0.36 … +0.00 |
| scenes with disturbance [pp] | -3.20 / +0.40 / -9.60 | -4.13 | -10.00 … +1.47 |
| disturbance events per scene | -0.14 / -0.05 / -0.35 | -0.18 | -0.36 … -0.00 |

Three training seeds per arm: the seed level of the bootstrap has only 3 values, so the intervals understate the training variance; 3 × 500 evaluations are not independent trainings.
