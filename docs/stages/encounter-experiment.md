# Stage 2: practice the bottom-wall encounter

Continue the original Stage 2 policy for 300,000 additional steps (301,056 after
PPO rollout rounding), entropy 0.005 and training seed 0. Preserve observations,
rewards, sentinels, target positions, episode limit and action noise.

Training resets choose a local start with probability 0.6, otherwise the original
spawn. Local x is uniform in [-0.35, -0.18] m, y in [-0.70, -0.48] m and heading
in pi/2 +/- 0.35 radians. These positions are on the approach side of the bottom
wall, with robot clearance. Patrol phases are random; resample phases if a local
start is immediately visible. All three sentinels stay active. The checkpoint
is always initially unvisited. This changes the initial-state distribution;
it is not a change to the reward or observation.

Save snapshots every 50,000 steps. After uninterrupted training, evaluate the
original, six snapshots and final model on the **full original task**: 50 episodes
each for validation seeds 18000/19000. Select most successes, then fewest timeouts;
remaining ties retain the earlier candidate, including the original. Persist the
winner after each evaluation. Validate saved snapshots in separate simulator runs
to avoid disrupting the training environment.

Confirm the winner and original reference on 200 fresh full-task episodes each:
50 per seed 20000/21000/22000/23000. These results cannot affect selection.
One training seed and one layout are tested, so generalization remains unproven.

Run `venv/bin/python tools/encounter_experiment.py`. Completed outputs are reused;
move them aside before changing the protocol. Model prefix: `stage2_encounter`.
Raw evaluations and hashes: `results/encounter-experiment/`. Training episode CSV:
`logs/stage2_encounter.monitor.csv`, including the `encounter_start` flag. Run
manifests and controller logs: `logs/vertical_curriculum/encounter_*`.

Validation: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 venv/bin/python -m pytest -q` —
50 tests passed, including mixed start reproducibility, obstacle clearance,
no immediate visibility and preventing local resets in evaluation CLI mode.

## Results — 10 December 2026

| Additional training steps | Full-task validation successes / 100 |
|---:|---:|

| 0 | 40 |
| 50000 | 40 |
| 100000 | 43 |
| 150000 | 44 |
| 200000 | 39 |
| 250000 | 39 |
| 300000 | 43 |
| 301056 | 39 |

![Validation curve](results/encounter-experiment/validation.png)

Selected the 150,000-step snapshot (44% validation success versus 40% for the
original). Saved as `models/stage2_encounter_best.zip`.

| Model | Fresh full-task success | Detected | Timeout |
|---|---:|---:|---:|
| Selected local-start candidate | 76/200 (38%) | 124 | 0 |
| Original reference | 78/200 (39%) | 122 | 0 |

**This run did not demonstrate an improvement from local-start practice.**
The selected model gained 35 matched episodes and lost 37, a net loss of two.
S1 caused 120 detections in each model; S0 caused four for the candidate and two
for the reference. Successful episode durations averaged 35.1 s versus 34.6 s;
these are different successful subsets. Success Wilson 95% intervals overlap
widely: candidate 31.6–44.9%, reference 32.5–45.9%.

Training completed 1,093 episodes: 652 local starts (239 successes) and 441 full
starts (182 successes). These training rates cannot be directly compared with
evaluation success, or interpreted as a controlled comparison between start types.
The input probability was 60% local; realized episode counts vary by sampling.

The full protocol evaluated 800 validation episodes and 400 holdout episodes.
All matched holdout initial sentinel conditions were verified. Data, model hashes,
versions and outcome summaries are in [summary.json](results/encounter-experiment/summary.json),
with per-episode JSON, paired outcome counts and training CSV in the same directory.
Generate the figure and training archive with
`venv/bin/python tools/summarize_encounter_experiment.py`.

Keep the original as the reference. The local-start setting is available for
further controlled experiments but is disabled by default, and the CLI restricts
it to Stage 2 training. The selected and final candidate models are preserved
separately. No new default model was installed.

Limitations: one training seed; fixed layout and privileged observations remain.
This comparison does not isolate local starts against a fresh, otherwise identical
continuation with zero local starts on the same seeds. The earlier continuation
experiment used other validation seeds, so its scores should not be directly ranked
against these. A matched training control would be needed to attribute effects to
the reset mixture, rather than ordinary variability in PPO training.

The initial execution failed before training due to a reset-check placement error.
It was corrected, covered by a reset-and-step regression test and restarted from
the original model; only the completed run contributes to these results.
