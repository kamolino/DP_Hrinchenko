# A6 protocol: weight transfer from the block to the letter R

Fixed on 26.12.2026, before any A6 training run. Changes after this point are listed at the end with their date.

## Question

Does initialising the policy with the pretrained block model speed up learning to push a geometrically different
object, compared with random initialisation, at the same number of interactions with the target environment?

The letter R was chosen in advance: in the final Phase 5 single-letter tests it had the lowest success rate (259/300).
A6 is a case study for one letter, not evidence that the transfer works for every geometry. Only the single letter is
trained: no word-state fine-tuning, no DAgger, no ARM assembly.

## Arms

| | A6-scratch | A6-transfer |
|---|---|---|
| Initialisation | random parameters (SB3 default orthogonal initialisation, log-std = log 0.2) | all parameters of the Phase 5 block policy `Faza5/models/stage1_cube_policy.zip` (Stage 1 after DAgger and PPO, sha256 `5893197eb9adff2c…`) |
| Training | PPO on the single letter R | PPO on the single letter R |
| Architecture | identical (below) | identical |
| Training seeds | offsets 0, 10000, 20000 | the same offsets |
| Budget | 300 k critic warm-up + 3 M PPO steps | the same |

Transferred tensors: actor (`mlp_extractor.policy_net.*`, `action_net.*`), critic (`mlp_extractor.value_net.*`,
`value_net.*`) and `log_std` (13 tensors, loaded with `policy.load_state_dict`). Both arms are built by the same code:
a new PPO model with the same seed and settings; the transfer arm then receives the block parameters. The Adam
optimizer, the step counters, the reward normalisation statistics and the rollout buffer are new in both arms;
no rollout data and no optimizer state are transferred.

## Fixed settings (both arms)

- Environment: the final Phase 5 environment (v2), the same one that produced the Phase 6 results: letters 6 × 6 cm
  (`step1_objects_small`), TCP box x 0.32–0.72 m, y ±0.32 m, MuJoCo 3.3.7, physics step 0.002 s, 25 sub-steps per
  control step (20 Hz). Phase 5 trained its early letter models with a smaller TCP box (x 0.30–0.65, y ±0.21) and
  8 × 8 letters; that setting is not used here.
- Task: `stage2_letters.letter_env.LetterEnv("R")`; tasks from `make_tasks` (half end in the R slot of the word, half
  at a random pose; move 0–15 cm, any turn); episode limit 1000 control steps.
- Observation 30 values, action 3 values (x, y, z of the TCP target, wrist yaw fixed); reward
  100 · Δdistance + 10 · Δangle + 50 on success − 20 on a physical failure (unchanged Phase 5 reward).
- Policy `BoundedMeanPolicy`: actor 30 → 256 → 256 → 3 (tanh, tanh-bounded mean, state-independent log-std clamped
  to std 0.05–0.5), critic 30 → 256 → 256 → 1; 74 502 actor and 73 985 critic parameters. The keyword arguments are
  copied from the block model at run time, so the two arms cannot differ.
- PPO (the Phase 5 letter fine-tuning setting `FINETUNE`): learning rate 3·10⁻⁵, n_steps 1024 × 12 environments =
  12 288 steps per rollout, batch 2048, 10 epochs, clip 0.1, entropy 0, target KL 0.02, γ 0.99, λ 0.95,
  value coefficient 0.5, gradient norm 0.5; rewards normalised (`VecNormalize`, observations not normalised).
  These settings were tuned for fine-tuning, not for training from scratch; they are kept identical on purpose and
  the scratch arm is not tuned separately (limitation, see interpretation).
- Critic warm-up: 300 000 requested steps with the actor and log-std frozen, then PPO on all parameters.
  The behaviour-cloning term is off in both arms (plain SB3 PPO).
- Interactions are counted in whole rollouts: warm-up 25 rollouts = 307 200, PPO 245 rollouts = 3 010 560,
  total 3 317 760 interactions with the target environment per run.
- Seeds: offset o ∈ {0, 10000, 20000}; model seed = o (`set_random_seed`: Python, NumPy, PyTorch);
  environment i ∈ {0 … 11} draws its tasks from `default_rng(722000 + o + i)` (passed with `VecEnv.seed` at the
  first reset). The same offset in both arms does not mean identical trajectories, because the policies differ.

## Evaluation

- Dev set: 200 new R tasks, seed 1302000. Final set: 300 new R tasks, seed 1402000. Both lists are stored in
  `configs/A6_tasks.json`. Checked: no task in common between dev, final and the Phase 5/6 R sets (dev 522000,
  test 971000, Phase 6 1311000); none of the first 276 024 training task seeds of any of the 36 training
  environments equals 1302000 or 1402000 (a training task can repeat an evaluation task only through the same seed).
- Dev evaluation (deterministic policy, every point saved as a checkpoint): before the warm-up (0 interactions),
  after the warm-up (307 200), then at the first rollout boundary after every 500 000 PPO steps
  (PPO 503 808, 1 007 616, …) and the last checkpoint (PPO 3 010 560).
- Final set: only the last checkpoint of each run, evaluated once after all six runs. No checkpoint is selected by
  the final test or by the dev curve.
- Success of a single R episode (unchanged single-letter task): position error < 2 cm and angle error < 10°
  (periodic), held for 0.3 s, no physical failure. Deviations of the implementation: the episode ends after 1000
  control steps (timeout = failure); during the episode the outside-of-table test uses the block's rectangle,
  as when the Phase 5 letter policies were trained.

## Metrics and analysis (fixed before the runs)

- Primary: normalised area under the dev success curve per run,
  AUC_norm = (1/T) ∫₀ᵀ s(t) dt, s ∈ [0, 1], t = real target interactions including the warm-up, trapezoidal rule.
  T = the smallest final interaction count of all runs (expected 3 317 760 for all); if a run is longer, its curve
  is linearly interpolated at T; no extrapolation.
- Primary comparison: ΔAUC_norm = transfer − scratch for every seed pair; reported per pair, mean, range and the
  t-interval with df = 2 (3 seeds: interpreted with caution).
- Secondary: final success k/n with the Wilson 95 % interval per run; paired difference per seed pair on the same
  300 tasks (Newcombe interval, exact McNemar); paired seed + task bootstrap of the mean difference; final position
  and angle error median / P90 (all tasks); interactions to the first dev evaluation with ≥ 80 % success
  ("not reached" otherwise); training time with and without evaluation.
- Costs: the cost of pretraining the block model (teachers, DAgger, PPO) is reported separately where it is known;
  a gain in target learning does not mean a lower cost of the whole pipeline.
- A negative or unclear result is a valid result and is reported in the same way.

## Commands

```bash
bash Faza7/run_faza7.sh A6        # 6 runs, two at a time, ~hours on 12 CPU cores
bash Faza7/run_faza7.sh A6-final  # final set, once, then python -m faza7.a6_report
```

## Changes after fixing the protocol

No change of settings, data or analysis. One clarification of the description (26.12.2026, after the runs): the
transferred block policy itself was trained in Phase 5 with the smaller TCP box (x 0.30–0.65, y ±0.21, see the
Phase 5 README); A6 trains both arms in the final box. The first launch on 26.12.2026 at 11:39 was stopped after
a few minutes by the user's request (partial outputs deleted, nothing evaluated on the final set); all six
reported runs come from the second launch with the unchanged code and protocol (hashes in
`configs/A6_protocol_fixed.txt`; the protocol hash there refers to the text before this section was written). After the runs `code/faza7/a6_report.py` was changed only in the
plot (y-axis range and a label for the scratch curve); the AUC and all other metrics are computed as fixed.
