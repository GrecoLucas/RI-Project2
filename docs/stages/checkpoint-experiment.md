# Stage 2: periodic checkpoint selection

Continue the original `stage2_final.zip` for 300,000 additional PPO steps
(301,056 after rollout rounding), entropy coefficient 0.005, training seed 0.
Keep the environment, observation, reward and full learned action noise.

Save snapshots every 50,000 steps. Evaluate all six snapshots, the final model
and the original model on 100 validation episodes: 50 each for seeds 12000/13000.
Evaluation happens after training in separate Webots runs so validation cannot
reset or otherwise disturb the training environment. A snapshot saved within a
rollout contains the policy parameters at that point, before that rollout's update.

Selection maximizes validation successes, then minimizes timeouts; remaining ties
retain the earlier candidate, with the original first. Save the current winner as
`models/stage2_checkpoint_best.zip`. Selection is updated after each evaluation.

Evaluate the selected model and original reference on 200 fresh holdout episodes:
50 each for seeds 14000, 15000, 16000, 17000. No holdout result affects selection.
This estimates one training run; repeated selection on the fixed validation set
can overfit, so the fresh holdout comparison is essential.

Reproduce with `venv/bin/python tools/checkpoint_experiment.py`.
Completed model/result files are reused; move them aside before changing the protocol.
Raw results, configuration, model hashes and dependency versions are in
`results/checkpoint-experiment/`. Training episode records are in
`logs/stage2_checkpoint.monitor.csv`; Webots logs/manifests are in
`logs/vertical_curriculum/checkpoint_*`.

## Results — 10 December 2026

| Additional steps | Validation successes / 100 |
|---:|---:|

| 0k | 44 |
| 50k | 47 |
| 100k | 52 |
| 150k | 46 |
| 200k | 53 |
| 250k | 45 |
| 300k | 41 |
| 301.056k | 42 |

![Validation curve](results/checkpoint-experiment/validation.png)

Selected the **200,000-step checkpoint**, with 53% validation success versus
44% for the original and 42% for the final model. All had zero validation timeouts.
The saved winner is `models/stage2_checkpoint_best.zip`; the original is preserved.

| Model | Fresh holdout success | Detected | Timeout | Mean successful duration |
|---|---:|---:|---:|---:|
| Selected checkpoint | 90/200 (45%) | 110 | 0 | 30.3 s |
| Original | 89/200 (44.5%) | 111 | 0 | 32.9 s |

**The holdout advantage is only one episode. This does not establish a meaningful
success-rate improvement.** The Wilson intervals overlap broadly (selected
38.3–51.9%, original 37.8–51.4%). Successful duration means concern different
successful subsets; they do not establish an overall speed improvement.

Best-checkpoint selection avoided retaining the worse final validation model,
but the validation advantage largely disappeared on fresh seeds. Keep the
original as the reference and the selected checkpoint as an experimental candidate.
No automatic replacement of existing demos was made.

One training seed and one fixed layout were tested. S1 remains responsible for
107 of the selected model's 110 holdout detections, so reliable evasion remains
unresolved. Next experiments should target that encounter and use this checkpoint
selection protocol to control training degradation.

The run saved six periodic snapshots and a final model. Validation used 800
episodes and holdout comparison used 400 episodes. Full evidence is in
[summary.json](results/checkpoint-experiment/summary.json), with raw per-episode JSON
in the same directory. Training data is archived as `training.monitor.csv`.

Open [the candidate demo](../../worlds/stage2_checkpoint_demo.wbt) in Webots.
Validation: existing 48 tests passed; the selected checkpoint's model hash and
matched initial sentinel states were checked against the holdout records.
