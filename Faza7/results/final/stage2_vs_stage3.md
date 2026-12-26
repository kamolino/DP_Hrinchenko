Same 500 final Phase 6 scenes (seed 1202000), validated success S (Phase 7 audit). Stage 2 = three letter policies, Stage 3 = one shared policy with one-hot ID; manager, scenes and protocol identical within each row. Paired difference Stage 3 − Stage 2 with the Newcombe 95 % interval; exact McNemar test on the discordant scenes; steps / repairs: paired bootstrap of the mean difference (10 000 resamples).

| Protocol | Phase 6 S_pose st2 / st3 | Stage 2 S (Wilson 95 %) | Stage 3 S (Wilson 95 %) | both / only st2 / only st3 / neither | Δ st3 − st2 [pp] (95 % CI) | McNemar p | records complete, same conditions |
|---|---|---|---|---|---|---|---|
| A1-4: original coordinator, 4 repair passes (primary) | 421 / 422 | 421/500 (84.2 %; 80.7–87.1) | 421/500 (84.2 %; 80.7–87.1) | 378 / 43 / 43 / 36 | +0.0 [-3.7, +3.7] | 1.000 | yes |
| A2-12: 12 cm pieces, attempt budget 1600 | 422 / 424 | 422/500 (84.4 %; 81.0–87.3) | 423/500 (84.6 %; 81.2–87.5) | 379 / 43 / 44 / 34 | +0.2 [-3.5, +3.9] | 1.000 | yes |
| A2-6: 6 cm pieces, attempt budget 1600 (best tried, not a confirmed optimum) | 430 / 435 | 430/500 (86.0 %; 82.7–88.8) | 435/500 (87.0 %; 83.8–89.7) | 393 / 37 / 42 / 28 | +1.0 [-2.5, +4.5] | 0.653 | yes |

Cost per scene (all 500 scenes; Δ = Stage 3 − Stage 2, paired bootstrap 95 % CI):

| Protocol | Metric | Stage 2 mean / median | Stage 3 mean / median | Δ mean (95 % CI) |
|---|---|---|---|---|
| A1-4 | control steps | 1964.96 / 1584 | 1965.66 / 1586 | +0.70 [-120.33, +125.99] |
| A1-4 | repair phases | 1.26 / 1 | 1.26 / 1 | -0.01 [-0.14, +0.13] |
| A1-4 | disturbed scene (0/1) | 0.59 / 1 | 0.59 / 1 | -0.01 [-0.05, +0.04] |
| A1-4 | control steps, scenes solved by both (n = 378) |  |  | +31.4 [-35.5, +98.9] |
| A2-12 | control steps | 2016.24 / 1584 | 2030.35 / 1586 | +14.11 [-118.16, +152.61] |
| A2-12 | repair phases | 1.25 / 1 | 1.26 / 1 | +0.00 [-0.12, +0.13] |
| A2-12 | disturbed scene (0/1) | 0.60 / 1 | 0.59 / 1 | -0.00 [-0.04, +0.04] |
| A2-12 | control steps, scenes solved by both (n = 379) |  |  | +55.5 [-23.9, +136.4] |
| A2-6 | control steps | 1876.33 / 1584 | 1889.75 / 1571 | +13.42 [-115.41, +145.39] |
| A2-6 | repair phases | 1.07 / 1 | 1.12 / 1 | +0.05 [-0.08, +0.18] |
| A2-6 | disturbed scene (0/1) | 0.56 / 1 | 0.58 / 1 | +0.02 [-0.02, +0.06] |
| A2-6 | control steps, scenes solved by both (n = 393) |  |  | -1.2 [-74.3, +72.3] |

Deployed actors (critic and optimizer state not counted; latency = one `predict` call, 1 CPU thread, batch 1, the same machine):

| Stage | Networks | Inputs | Actor parameters | Critic parameters (training only) | Actor weights file | Saved SB3 models (actor+critic+optimizer) | Latency median / P90 |
|---|---|---|---|---|---|---|---|
| stage2 | 3 | 30 | 223,506 (74,502 + 74,502 + 74,502) | 221,955 | 881 KiB | 5324 KiB | 52 / 54 µs |
| stage3 | 1 | 33 | 75,270 | 74,753 | 297 KiB | 1792 KiB | 53 / 54 µs |

Stage 2 deploys 2.97× more actor parameters. The number of networks is not the number of parameters, and neither says anything about the total training time (see the training cost table). A non-significant difference is not evidence of equivalence; both results come from one fixed model per stage, not from independent replications of the whole training.
