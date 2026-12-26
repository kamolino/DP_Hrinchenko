# Audit of the Phase 6 results (F7.1)

All checks were run on the stored per-scene records (`Faza6/results/**/episodes.json`, Phase 6 commit `6eea413`,
and the Phase 5 final word records `Faza5/results/stage{2,3}_word_episodes.json`) by `python -m faza7.audit`.
None of the models A1–A5 was retrained. The only new simulations of the audit are the A2 control
(section 3) and a 150-scene control showing that the Phase 7 code reproduces Phase 6 exactly.
The Phase 6 files are not modified; corrected values are kept separately in `results/audit/`.

## Summary table

| Checked item | Finding and evidence | Correction / justification | Effect on the results |
|---|---|---|---|
| Word success vs. physical failure (2.1) | `word_success` is computed from the final poses and `failure_category()` tests it before the failure ([word_manager.py](code/stage2_letters/word_manager.py), `run_scene`, `failure_category`). Raw `failure` field checked in all 34 per-scene sets (A1–A5, Phase 5 final): 13 scenes have S_pose = 1 and a recorded physical failure. All 13 are `high_contact` during the scripted move to the start point (`failure_mode = move`) after the letters were already in place: scene 475 (Stage 3 A1-0/1/2/4, A2-12, A4-bez seeds 0 and 10000, A5-id seed 10000), 225 (A3-start), 255 (A4-bez seed 20000), 299 (A5-id seed 10000), 89 (A5-noid seed 10000), 104 (Phase 5 Stage 3). Counts per variant: [success_validation.md](results/audit/success_validation.md). | Export now has S_pose (geometric) and S = S_pose ∧ ¬F_phys ∧ steps ≤ 9000 (validated) for every scene ([scenes_validated/](results/audit/scenes_validated)); the category gives the physical failure priority. All Phase 7 tables use S. | 0–2 scenes per set. Stage 3 A1-4 422 → 421 (84.4 → 84.2 %), A1-0 176 → 175, A1-1 319 → 318, A1-2 388 → 387, A2-12 424 → 423; A3-start 391 → 390; A4-bez 427/414/430 → 426/413/429 (84.7 → 84.5 %); A5-id 409/407/412 → 409/405/412 (81.9 → 81.7 %); A5-noid 411/411/415 → 411/410/415 (82.5 → 82.4 %); Phase 5 Stage 3 word 244 → 243 (81.3 → 81.0 %). Stage 2 sets: no change. No conclusion of Phase 6 changes. |
| Angle error periodicity | `WordSim.errors` uses `abs(wrap(goal − yaw))` with `wrap = atan2(sin, cos)`; stored final angle errors are all in [0°, 180°] (max 180.0°). | none needed | none |
| Global limit of 9000 control steps | 64 scenes end with more than 9000 steps (max 9289; A2-direct and A2-24 most often). The limit is checked before every phase and every policy step, but a scripted move + descent started below 9000 is completed (≤ 293 steps). After the limit no policy step is taken. None of the 64 scenes has S_pose = 1; scenes that end exactly at 9000 are allowed. | Kept as a documented property of the manager (changing it would change the protocol of all variants). S requires steps ≤ 9000, which excludes nothing. | none on success; mean steps of the affected variants include the overshoot (≤ 0.3 % of their total steps) |
| Records that cannot be checked | Phase 5 robustness tests stored only summaries (`Faza5/results/robustness.json`). | Marked unverifiable for the conflict check; not re-run (not required, evaluation-only results of Phase 5). | unknown, expected 0–2 scenes per 100 judging by the other sets |
| Disturbance metric (2.2) | Phase 6 compares the pose of every placed letter with its pose at its successful placement, only at the end of each manipulation phase (> 1 cm or > 5°). Temporary displacements during the phase are not seen. After a disturbance the letter is removed from the list of tracked placed letters until it is placed successfully again. | Renamed in all Phase 7 tables and text: "disturbance detected at the end of a manipulation phase". Not presented as the maximum displacement during the episode or as the number of contacts. No continuous measurement added (no stored trajectories; not required). | none on numbers; wording only |
| A4: penalty vs. termination | In training (`WordStateEnv.step`) the placed letters are checked every step. A4 sets only the dense reward terms to 0 (`--disturb-position 0 --disturb-angle 0`); the termination with the −20 failure penalty when a placed letter moves > 1 cm / 5° stays active in both arms. | Stated in the A4 description: A4 tests the dense penalty, not the termination. | none on numbers; interpretation: A4 does not show that disturbances are irrelevant for training |
| A2 step budget (2.3) | Deviation from the Phase 6 assignment: the Phase 6 protocol uses one budget of 1600 policy steps per placement attempt (intermediate piece ≤ 500), not a limit on all control steps. The scripted move and descent count only in the scene total (global limit 9000). Stored records give the split per scene: [A2_budget.md](results/audit/A2_budget.md). Scripted steps per attempt are the same in all variants (mean 282–284; on the dev set median = P95 = max = 293), because move and descent do not depend on the segmentation. | Budgets listed separately (below). Because the scripted part per attempt is constant, the same policy budget is also the same total budget per attempt (≈ 1600 + 293). This was confirmed by the targeted control evaluation of Stage 3 with one limit on all control steps per attempt, chosen on the dev set: 1900 control steps per attempt (1600 + max 293 scripted steps on the dev set, rounded up; [configs/A2_control.json](configs/A2_control.json)), global limit 9000, 4 repair passes, the same 500 final scenes ([A2_control.md](results/audit/A2_control.md)). | Stage 3, validated S: Phase 6 protocol direct 234/500 (46.8 %), 12 cm 423/500 (84.6 %); control protocol direct 230/500 (46.0 %), 12 cm 424/500 (84.8 %). Δ 12 cm − direct: +37.8 pp [+33.0, +42.3] vs +38.8 pp [+34.0, +43.3]. The main conclusion of A2 holds under both protocols; the comparison is made at the same policy budget and, equivalently here, the same total budget per attempt. |
| Missing metrics A3–A5 (2.4) | Phase 6 reported mean steps and errors only for some variants. | From the stored data, all scenes: median steps, median and P90 position/angle error of every letter, failure reasons (physical first), number of repair phases, per training seed and pooled: [metrics_A3_A5.md](results/audit/metrics_A3_A5.md). Nothing was unavailable. | new numbers, no change of the Phase 6 conclusions |
| Statistics of trained variants (2.4) | Phase 6 compared A3/A4/A5 with an unpaired seed bootstrap. | Now paired by training seed offset and scene, hierarchical bootstrap (seed pairs, then scenes), three primary comparisons with Holm correction, other metrics exploratory: [comparisons_A3_A5.md](results/audit/comparisons_A3_A5.md). The primary comparisons were declared in Phase 7, after the Phase 6 success rates were known (stated in the file). | A3 mixed − single +2.7 pp [−1.2, +6.4], Holm p = 0.47; A4 with − without penalty −1.6 pp [−6.1, +3.1]; A5 with − without ID −0.7 pp [−3.5, +2.2]: none significant, as in Phase 6. Exploratory: word states need 155 fewer steps per scene [−286, −16] and fewer disturbance events. |
| Training history in the Phase 5 README | The Phase 5 README calls the pushing policy of the task manager "a chain of earlier fine-tuning runs from the Phase 4 model". The stored configs show that the chain starts with experiment 01 (`Faza5/stage1_rectangle/runs/pose_01`), which used the Phase 4 code but created the PPO model from random weights (`train.py`: `PPO('MlpPolicy', …)`, no resume); experiments 02–18, 23, 31, 32 each resume the selected checkpoint of the previous one. | Phase 5 files are left unchanged; the correct history is used in the Phase 7 cost table and the training-pipeline scheme (27.0 M PPO steps on the lineage of model 32). | none on results; documentation of the training cost |
| Reproducibility of the Phase 7 code | Phase 7 code (copy of Phase 6 + options whose defaults keep the Phase 6 behaviour) on the 150 Phase 6 dev scenes: 150/150 scenes identical to `Faza6/results/control/stage2` (success, steps, repairs, disturbances, final errors). | – | evaluation is deterministic; new runs are comparable with Phase 6 |

## 1. Success definitions

S_pose = ⋀_{i ∈ {A,R,M}} (e_p,i < 0.02 m ∧ e_θ,i < 10°) at the end of the scene, S = S_pose ∧ ¬F_phys (and ≤ 9000 steps).
F_phys is a failure recorded by the simulator (letter outside the table area, fallen, lifted, tilted, hand contact
too high or from above, forbidden contact, joint limit). For the word only the final pose is required, not 0.3 s of
stable holding of all letters (the 0.3 s hold is part of each phase's success during the policy pushes).

## 2. Disturbance

"Disturbance detected at the end of a manipulation phase": at the end of every phase (first pass and repairs) each
letter that was successfully placed earlier is compared with its pose at that placement; > 1 cm or > 5° counts as
one disturbance event, the scene counts as disturbed, and the letter leaves the list of placed letters until its next
successful placement. It is not a maximum displacement during the episode and not a count of collisions.

## 3. A2 budgets and the control evaluation

| Budget | Phase 6 A2 protocol |
|---|---|
| Policy steps per placement attempt | 1600 for all pieces together; an intermediate piece at most 500, the last piece gets the rest |
| Scripted moves per attempt | lift, move to the start point and safe descent next to the letter; not part of the 1600; on average 283 steps per attempt (293 when the attempt is completed) |
| Limit of an intermediate piece | 500 policy steps, or earlier when the letter is within 3 cm / 15° of the piece goal |
| Global limit | 9000 control steps per scene (all steps: scripted, policy, repairs) |
| Same in all variants | scenes, models, manager, repair passes (4), descent, success test; only the segmentation and its direct consequences differ |

Total cost per scene from the stored records (policy and scripted steps separated): [A2_budget.md](results/audit/A2_budget.md).

Control (Stage 3, straight path vs 12 cm, 4 repair passes, the same 500 scenes): limit chosen on the dev set (seed 1102000, 150 scenes, both variants, Phase 6 protocol) before the final control runs:
scripted steps per attempt median 293, P95 293, max 293 (1350 attempts) → 1900 control steps per attempt
(move, descent and policy together; the policy gets what is left), global limit 9000 unchanged.

| Protocol (Stage 3, 4 repairs, 500 final scenes) | Variant | S (Wilson 95 %) | Steps mean / median | Policy steps mean | Attempts per scene |
|---|---|---|---|---|---|
| Phase 6: 1600 policy steps per attempt | direct | 234/500 (46.8 %; 42.5–51.2) | 4190 / 2251 | 2831 | 4.79 |
| Phase 6: 1600 policy steps per attempt | 12 cm | 423/500 (84.6 %; 81.2–87.5) | 2030 / 1586 | 840 | 4.21 |
| Phase 7 control: 1900 control steps per attempt | direct | 230/500 (46.0 %; 41.7–50.4) | 4249 / 2254 | 2885 | 4.80 |
| Phase 7 control: 1900 control steps per attempt | 12 cm | 424/500 (84.8 %; 81.4–87.7) | 2041 / 1586 | 851 | 4.21 |

Paired 12 cm − direct: Phase 6 protocol +37.8 pp [+33.0, +42.3], control +38.8 pp [+34.0, +43.3] (exact McNemar
p < 10⁻⁴⁴ in both). The main conclusion does not change, so only the Phase 6 A2 results are kept as the main
A2 table and the control is reported here; a full repetition of A2 was not needed.

## 4. Files

- [results/audit/success_validation.md](results/audit/success_validation.md) – S_pose, F_phys, conflicts, limit checks per variant
- [results/audit/scenes_validated/](results/audit/scenes_validated) – per-scene export with S_pose, F_phys, S, policy / scripted steps
- [results/audit/A2_budget.md](results/audit/A2_budget.md), [results/audit/A2_control.md](results/audit/A2_control.md)
- [results/audit/metrics_A3_A5.md](results/audit/metrics_A3_A5.md) (+ `.csv`), [results/audit/comparisons_A3_A5.md](results/audit/comparisons_A3_A5.md)
- [results/audit/control/stage2](results/audit/control/stage2) – Phase 7 code on the Phase 6 dev set
