# Phase 7: Finalising the experiments

Phases 5 and 6 produced a Franka FR3 in MuJoCo that pushes a block and the letters A, R and M into poses and
assembles the word ARM: PPO letter policies (three separate ones in Stage 2, one shared policy with a one-hot letter
ID in Stage 3), transfer from the block policy, DAgger, a scripted word manager and the ablation study A1–A5.
Phase 7 closes the practical part. The Phase 6 results are audited, one new training experiment is run (A6:
does the block policy speed up learning the letter R?), and all results are collected into one set of tables,
plots and architecture schemes with reproducible commands.

| Task | Output | Result in one line |
|---|---|---|
| F7.1 audit | [AUDIT.md](AUDIT.md) | 13 scenes counted as success had a recorded physical failure (0–2 per set); validated success changes by at most 2 scenes, no conclusion changes |
| F7.2 A6 | [PROTOCOL_A6.md](PROTOCOL_A6.md), [results/A6](results/A6) | transfer from the block policy: AUC 0.83 vs 0.00, final 263–272/300 vs 0/300; from random weights the letter is never moved within the same budget |
| F7.3 consolidation | [results/final/TABLES.md](results/final/TABLES.md) | Stage 2 and Stage 3: 421/500 both (A1-4), Δ 0.0 pp [−3.7, +3.7]; the shared policy deploys 3× fewer actor parameters |
| F7.4 architecture | [plots/](plots), section [Why these experiments](#why-these-experiments) | schemes of the word manager, the policies and the training pipeline; question → experiment → answer |
| F7.5 hand-over | this README, [configs/](configs), [run_faza7.sh](run_faza7.sh) | commands, versions, seeds, checksums, reproduction check |

## What is new and what is taken over

- Taken over unchanged: the Phase 5 models (`Faza5/models`, commit `278d2cd`), the Phase 6 models and per-scene
  results (`Faza6/`, commit `6eea413`). They are read, never modified.
- New in Phase 7: the validated per-scene export and audit tables (`results/audit`), the A2 control runs, the six A6
  training runs and their evaluations (`results/A6`, `models/A6`), the paired Stage 2 / Stage 3 analysis, the final
  tables and plots, the architecture schemes.
- Code: `Faza7/code` is a copy of the Phase 6 code with one new manager option (`--attempt-total`, a limit on all
  control steps of a placement attempt) and a record of the scripted steps per phase; with default options it
  gives the same results as Phase 6 (150/150 identical dev scenes). The Phase 7 scripts are in `code/faza7/`.

## Audit of Phase 6 (F7.1)

Details and evidence: [AUDIT.md](AUDIT.md). In short:

- Success. The Phase 6 word success was taken from the final poses only. In 13 of the 16 600 stored scenes the
  letters were in place but the scene had ended with a physical failure (always a too-high hand contact during the
  scripted move to the next start point). Phase 7 uses the validated success S = all letters < 2 cm and < 10°
  at the end ∧ no recorded physical failure ∧ ≤ 9000 steps. The largest changes: Stage 3 A1-4 84.4 → 84.2 %,
  Phase 5 Stage 3 word 81.3 → 81.0 %.
- Step limit. 64 scenes end slightly above 9000 steps (max 9289), because a scripted move that starts below the limit
  is completed. None of them was a success, so no number changes.
- Disturbance is now called "disturbance detected at the end of a manipulation phase" (it is not the maximum
  displacement and not a number of collisions). In A4 only the dense penalty was removed; the termination when a
  placed letter moves stayed active in both arms.
- A2 compared the segmentations at the same policy budget per attempt (1600 steps), not at the same total budget.
  The scripted part of an attempt is the same in all variants (293 steps), and a control run with one limit on all
  control steps per attempt confirmed the result: with 1900 control steps per attempt (1600 + the 293 scripted steps, chosen on the dev set) Stage 3 gives 46.0 % without pieces and 84.8 % with 12 cm pieces (Phase 6 protocol: 46.8 % and 84.6 %), Δ +38.8 pp [+34.0, +43.3].
- The missing A3–A5 metrics (medians, P90 errors per letter, failure reasons, repairs) were computed from the stored
  data, and the trained variants were compared again, paired by training seed and scene, with the Holm correction.
  None of A3, A4, A5 has a significant effect on the word success, as in Phase 6.

## A6: transfer from the block to the letter R (F7.2)

The question, the fixed settings and the analysis were written down before the training, in
[PROTOCOL_A6.md](PROTOCOL_A6.md). Both arms use the same network (30 → 256 → 256 → 3 actor and critic), the Phase 5
letter fine-tuning PPO settings, 12 environments, a critic-only warm-up and the same budget: 307 200 warm-up +
3 010 560 PPO = 3 317 760 interactions with the letter-R environment per run. The only difference is the start:
random weights (scratch) or all weights of the Phase 5 block policy (transfer). Dev = 200 new R tasks
(seed 1302000), evaluated at 8 points per run; final = 300 new R tasks (seed 1402000), last checkpoint only, once.

| Variant | Seed | AUC_norm (dev) | Dev success: start / after warm-up / last | Interactions to 80 % (dev) | Final success | Wilson 95 % CI | Final error median / P90 | Time per run (without eval) |
|---|---|---|---|---|---|---|---|---|
| A6-scratch | 0 | 0.000 | 0 / 0 / 0 % | not reached | 0/300 | 0.0–1.3 % | 7.03 / 13.22 cm, 88.5 / 161.7° | 30 min |
| A6-scratch | 10000 | 0.000 | 0 / 0 / 0 % | not reached | 0/300 | 0.0–1.3 % | 7.03 / 13.22 cm, 88.5 / 161.7° | 30 min |
| A6-scratch | 20000 | 0.000 | 0 / 0 / 0 % | not reached | 0/300 | 0.0–1.3 % | 7.03 / 13.22 cm, 88.5 / 161.7° | 30 min |
| A6-transfer | 0 | 0.834 | 74.0 / 74.0 / 90.0 % | 1.31 M | 272/300 (90.7 %) | 86.8–93.5 % | 1.31 / 1.98 cm, 2.9 / 9.3° | 32 min |
| A6-transfer | 10000 | 0.827 | 74.0 / 74.0 / 89.0 % | 1.31 M | 263/300 (87.7 %) | 83.5–90.9 % | 1.37 / 6.70 cm, 2.8 / 25.9° | 33 min |
| A6-transfer | 20000 | 0.839 | 74.0 / 74.0 / 91.5 % | 1.31 M | 264/300 (88.0 %) | 83.8–91.2 % | 1.38 / 5.43 cm, 3.0 / 15.9° | 33 min |

ΔAUC_norm (transfer − scratch) per seed pair: +0.834, +0.827, +0.839; mean +0.833 (range 0.827–0.839).
Final success transfer − scratch: +88.8 pp [+85.0, +92.3] (paired seed + task bootstrap); every seed pair
McNemar p < 10⁻⁷⁸. All numbers: [results/A6/A6_results.md](results/A6/A6_results.md).

![A6 learning curves](plots/A6_learning_curves.png)

What happened in the scratch arm: the policy parameters did change (approximate KL ≈ 0.001 and clip fraction 0.03–0.04 per
update, [training logs](results/A6/curves)), but not one training episode ended with success, and the
deterministic policy never moves the letter: on all 300 final tasks the final position error equals the start
distance to within 0.005 cm, every episode ends by the 1000-step timeout. A pushing task gives reward only after
contact, and a random policy with these settings almost never produces a useful push, so there is nearly nothing
to learn from. The block policy brings the approach-and-push behaviour with it: without any training on R it
already solves 74 % of the dev tasks, and PPO raises this to 89–91.5 %.

How far this goes:

- It answers the question for the fixed protocol: the same budget and the same settings. The settings are the
  fine-tuning settings of Phase 5 (learning rate 3·10⁻⁵, no entropy bonus); they were not tuned for training from
  scratch, on purpose. The result does not show that the letter R cannot be learned from random weights with
  other settings, a larger budget or a curriculum.
- It is one letter, chosen in advance as the hardest one (259/300 in Phase 5), not evidence for every geometry.
- Three seeds per arm. Here the seeds agree closely (AUC 0.827–0.839 vs 0.000), but with three seeds the
  between-seed variance is only roughly known.
- The gain is in interactions with the target environment, not in the cost of the whole pipeline. The transferred
  block policy itself cost a rotation policy (10.0 M PPO steps), a pushing policy trained from random weights and
  fine-tuned in 19 further runs (27.0 M PPO steps on the lineage of the final model, 33.0 M in these runs),
  DAgger with 500 807 labelled states and 6.0 M PPO steps (table
  "Training stages and costs" in [TABLES.md](results/final/TABLES.md)). This cost is shared by all three letters,
  which all start from the same block policy.
- The same difficulty was seen once before. The Phase 5 pushing policy for the block was also started from random
  weights (experiment 01, its own PPO settings): after 3.0 M steps it solved 2 of 100 validation tasks, and only
  curricula over 19 further runs made it usable. This is a different task and setting, so it is context, not part
  of the A6 comparison.

## Stage 2 vs Stage 3 (F7.3)

Same 500 final scenes of Phase 6 (seed 1202000), the same manager, validated success, paired by scene:

| Protocol | Stage 2 | Stage 3 | both / only St 2 / only St 3 / neither | Δ St 3 − St 2 [pp], 95 % CI | McNemar p |
|---|---|---|---|---|---|
| A1-4: original coordinator, 4 repairs (primary) | 421/500 (84.2 %) | 421/500 (84.2 %) | 378 / 43 / 43 / 36 | 0.0 [−3.7, +3.7] | 1.00 |
| A2-12: 12 cm pieces | 422/500 (84.4 %) | 423/500 (84.6 %) | 379 / 43 / 44 / 34 | +0.2 [−3.5, +3.9] | 1.00 |
| A2-6: 6 cm pieces (best tried, not a confirmed optimum) | 430/500 (86.0 %) | 435/500 (87.0 %) | 393 / 37 / 42 / 28 | +1.0 [−2.5, +4.5] | 0.65 |

| | Stage 2 | Stage 3 |
|---|---|---|
| Networks deployed | 3 | 1 |
| Actor parameters | 223 506 (3 × 74 502) | 75 270 |
| Actor weights / saved SB3 models | 881 KiB / 5.2 MiB | 297 KiB / 1.8 MiB |
| Inference, one call, 1 CPU thread | 53 µs | 53 µs |
| Steps per scene, mean / median (A1-4) | 1965 / 1584 | 1966 / 1586 (Δ +0.7 [−120, +126]) |
| Repair phases per scene (A1-4) | 1.26 | 1.26 (Δ −0.01 [−0.14, +0.13]) |

The two stages show a similar success rate in every protocol; the differences are well inside the intervals.
This is not a proof of equivalence: the intervals still allow differences of about ±4 pp, and each stage is one
fixed trained model, not a set of independent trainings. What the shared policy saves is the number of deployed
parameters (3×), not inference time per step (one network of the same size is evaluated per step in both cases)
and not training time (it was trained by DAgger from the three Stage 2 policies, so its cost adds to theirs).
Full table with costs: [results/final/stage2_vs_stage3.md](results/final/stage2_vs_stage3.md).

![Stage 2 vs Stage 3](plots/final_stage2_vs_stage3.png)

## Final tables and plots

[results/final/TABLES.md](results/final/TABLES.md) contains, each with the number of scenes, models, protocol,
units and intervals: (1) block and letter success, (2) Stage 2 vs Stage 3, (3) A1 and A2 success and cost,
(4) A3–A5 per training seed, (5) A6 learning curves and AUC, (6) the existing Phase 5 robustness tests,
(7) causes of failure, and an overview of all training stages with their interactions, seeds, environments and
time where known. Phase 5 and Phase 6 results are listed as separate protocols, never pooled.

![A1 and A2, validated](plots/final_A1_A2_validated.png)

![A3 to A5 per training seed](plots/final_A3_A5_seeds.png)

![Causes of failure](plots/final_failure_causes.png)

![Phase 5 robustness](plots/phase5_robustness.png)

## Why these experiments

| Question | Experiment | Answer (this repository) |
|---|---|---|
| What do the repairs and the decomposition of the motion bring? | A1, A2 | the most of all: repairs +50.6 pp (A1-0 33.6 % → A1-4 84.2 %), path pieces +38.6 pp (direct 45.8 % → 12 cm 84.4 %), also under one limit on all control steps |
| What does adapting the policies to word states bring? | A3 | +4.9 pp against no fine-tuning (78.0 → 82.9 %), +2.7 pp [−1.2, +6.4] against the same amount of single-letter training (not significant); fewer steps (−155 per scene) |
| Do the dense disturbance penalty and the object identity help? | A4, A5 | no measurable effect on the word success; with the ID about 5 pp fewer disturbed scenes |
| What does consolidating three policies into one give? | Stage 2 vs Stage 3 | similar success (Δ 0.0 pp [−3.7, +3.7]), 3× fewer deployed parameters |
| Does weight transfer speed up learning the letter R? | A6 | yes, for this protocol: from the block policy 74 % without any training and about 90 % after 3.3 M interactions (AUC 0.83); from random weights no success at all within the same budget and settings (AUC 0.00). Case study for one letter; the pretraining cost comes on top |
| How does the system react to changed conditions? | Phase 5 robustness | friction, mass and observation noise within the normal spread; changed letter order and goal row cost a few points; a one-step action delay is the largest weakness |

## Architecture

![Word manager](plots/architecture_word_manager.png)

![Policies](plots/architecture_policies.png)

![Training pipeline](plots/architecture_training.png)

## Videos

Both from the final configuration (Stage 2, three letter policies, A1-4 manager), Phase 6 final scene set
(seed 1202000), rendered with `python -m faza7.replay`:

- success: [scene 0](plots/videos/success_stage2_A1-4_scene0.gif) ([MP4](plots/videos/success_stage2_A1-4_scene0.mp4)) – all three letters placed in the first pass, 1327 steps;
- failure: [scene 4](plots/videos/failure_stage2_A1-4_scene4.gif) ([MP4](plots/videos/failure_stage2_A1-4_scene4.mp4)) – `letter_outside`: M turns while it is pushed and leaves the table area (the most common failure, see table 7).

Further failure replays of Phase 6: `Faza6/plots/failures/`.

## Running it

Everything runs from the repository root with the Phase 5 environment (`bash Faza5/setup.sh`). Finished parts are
skipped, so the script can be started again.

```bash
bash Faza7/run_faza7.sh control      # Phase 7 code on the Phase 6 dev set (compare with Faza6/results/control)
bash Faza7/run_faza7.sh audit        # results/audit from the stored Phase 6 records, < 1 min
bash Faza7/run_faza7.sh A2-control   # 2 × 150 dev + 2 × 500 final scenes, Stage 3, about 30 min
bash Faza7/run_faza7.sh A6           # 6 trainings, two at a time, about 2 h
bash Faza7/run_faza7.sh A6-final     # once: last checkpoints on the 300 final R tasks
bash Faza7/run_faza7.sh report       # all tables, plots and schemes from the raw results
```

Single steps (from `Faza7/code`, with `../../Faza5/.venv/bin/python`):

| Step | Command |
|---|---|
| audit | `python -m faza7.audit` |
| A2 control run | `python -m stage2_letters.word_manager --scenes 500 --seed 1202000 --segment-length 0 --attempt-total 1900 --shared ../../Faza5/models/stage3_shared.zip --out ...` |
| A6 task sets | `python -m faza7.a6_tasks` (writes `configs/A6_tasks.json`, prints the disjointness checks) |
| one A6 run | `python -m faza7.train_a6 --arm transfer --seed 10000` (`--arm scratch` = random initialisation) |
| A6 final test / report | `python -m faza7.a6_final`, `python -m faza7.a6_report` |
| Stage 2 vs Stage 3 | `python -m faza7.stage_compare` |
| final tables / schemes | `python -m faza7.final_tables`, `python -m faza7.diagrams` |
| replay | `python -m faza7.replay --index 0 --gif ../plots/videos/success.gif` (Stage 2, A1-4; `--shared ...` for Stage 3) |

Seeds: Phase 6 scenes dev 1102000 (150), final 1202000 (500); A6 R tasks dev 1302000 (200), final 1402000 (300);
A6 training offsets 0, 10000, 20000 (model seed = offset, environment i: 722000 + offset + i). All lists:
[configs/A6_tasks.json](configs/A6_tasks.json), [configs/A2_control.json](configs/A2_control.json).

Software and hardware: Python 3.12.3, MuJoCo 3.3.7, Stable-Baselines3 2.7.0, PyTorch 2.8.0 (CPU), AMD Ryzen 5 9600X
(12 threads), 30 GB RAM, no GPU used ([configs/environment_info.txt](configs/environment_info.txt),
[configs/environment.txt](configs/environment.txt)). Checksums of all models used:
[configs/models_sha256_used.txt](configs/models_sha256_used.txt), A6 models: [results/A6/models_sha256.json](results/A6/models_sha256.json).

Reproduction check: the final configuration (A1-4) re-run with the Phase 7 code on the first 50 final scenes gives 50/50 identical scenes for Stage 2 and for Stage 3 ([results/audit/reproduction.md](results/audit/reproduction.md)); `bash Faza7/run_faza7.sh report` regenerates every table and plot of this README from the raw per-scene and per-task files.

## What is in this folder

```
Faza7/
  README.md            this file
  AUDIT.md             audit of Phase 6: findings, corrections, effect on the results
  PROTOCOL_A6.md       A6 protocol, fixed before the training (hashes in configs/A6_protocol_fixed.txt)
  run_faza7.sh         all steps
  code/                Phase 6 code with the new option, and faza7/ (audit, A6, statistics, tables, schemes)
  configs/             task lists, seeds, A2 control limit, environment, checksums
  results/audit/       original vs validated results, A2 budget and control, A3-A5 metrics and comparisons
  results/A6/          dev curves, configs and training logs per run, final per-task CSVs, summary
  results/final/       unified tables (TABLES.md), Stage 2 vs Stage 3
  models/A6/           last checkpoints of the six A6 runs
  plots/               final plots, A6 learning curves, architecture schemes, videos
  runs/                (local only, not in git) intermediate A6 checkpoints and per-evaluation dev rows
```

## Completion checklist

- [x] Audit of success, disturbance, A2 and the missing metrics closed and documented ([AUDIT.md](AUDIT.md)).
- [x] A6 run in the agreed budget (6 runs × 3 317 760 interactions); learning curves, AUC and final tests stored in [results/A6](results/A6).
- [x] Paired Stage 2 / Stage 3 comparison with parameters, model sizes and the available training costs.
- [x] Final tables, plots, architecture schemes and failure analysis ready for the thesis.
- [x] Code, models (A6 in `models/A6`, the others referenced by checksum in `Faza5/models`, `Faza6/models`), data, configurations and commands are in the repository.
