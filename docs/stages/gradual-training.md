# Adapt Stage 2 policy to gradual sentinel turns

Continue the original `stage2_final.zip` for 300,000 additional PPO steps
(301,056 after rollout rounding), training seed 0, entropy 0.005. All training and
evaluation runs explicitly use `--patrol-motion gradual`: 12 cm acceleration/braking,
0.3 s stationary pause, 60 degrees/s rotation. Keep observation, reward, full-task
spawn, checkpoints, all three sentinels and full learned action noise unchanged.

Save six snapshots every 50,000 steps. After uninterrupted training, evaluate the
original, snapshots and final model on 100 full-task validation episodes each:
50 per seed 29000/30000. Select most successes, then fewest timeouts; remaining
ties keep the earlier candidate, with the original first. Save the current winner
after every evaluation as `models/stage2_gradual_best.zip`.

Confirm the selected policy and original reference on 200 fresh episodes each:
50 per seed 31000, 32000, 33000, 34000. **Both use gradual patrols**. Compare these
matched results, rather than subtracting the previous 34% from a different seed set.
Verify identical sentinel starts; no test result affects checkpoint selection.

Run `venv/bin/python tools/gradual_training.py`. Existing model/result outputs are
reused; move them aside before changing the experiment. No original model is
overwritten. Raw evaluation JSON/hashes/configuration are archived in
`results/gradual-training/`. Training log: `logs/stage2_gradual.monitor.csv`.
Webots logs and manifests: `logs/vertical_curriculum/gradual_*`.

One training seed, fixed layout and one validation set limit conclusions.
## Results — 10 December 2026

| Additional steps | Validation successes / 100 | Timeouts |
|---:|---:|---:|

| 0 | 31 | 1 |
| 50000 | 35 | 0 |
| 100000 | 27 | 0 |
| 150000 | 49 | 0 |
| 200000 | 52 | 0 |
| 250000 | 48 | 3 |
| 300000 | 39 | 27 |
| 301056 | 40 | 18 |

![Validation success](results/gradual-training/validation.png)

Selected the 200,000-step snapshot: 52% success in validation, versus 31% for
the original. The final model was not selected. Best-model selection preserves
an earlier policy before the late rise in timeouts.

| Model (both gradual patrols) | Fresh success | Detected | Timeout | Mean successful duration |
|---|---:|---:|---:|---:|
| Selected adapted checkpoint | 100/200 (50%) | 97 (48.5%) | 3 (1.5%) | 44.2 s |
| Original unadapted policy | 62/200 (31%) | 138 (69%) | 0 | 33.9 s |

**The adapted checkpoint gained 19 percentage points on fresh matched seeds.**
It gained 75 previously failed episodes and lost 37 previously successful ones,
a net gain of 38 successes. Success Wilson 95% intervals are 43.1–56.9% versus
25.0–37.7%. These describe episode sampling for one trained model, not variation
across independent training runs. Confirmed matched initial sentinel conditions
and unchanged model hash between selection and holdout.

Detections during turns fell from 43 to 24. Detector breakdown:

| Detector | Original | Adapted |
|---|---:|---:|
| S0 (middle) | 40 | 17 |
| S1 (vertical) | 98 | 78 |
| S2 (top) | 0 | 2 |

The improvement reduces detections from both main sentinels. It does not establish
reliable waiting behavior: successful episodes take longer on average, but the
successful subsets differ and duration alone cannot explain the policy's strategy.
Three new timeouts are a residual limitation. Half the episodes still fail, and
S1 remains the main detector.

Training completed 640 episodes with 244 successes; its last 100 episodes had
56 successes. These training metrics are not the checkpoint-selection scores.
Archived [training data](results/gradual-training/training.monitor.csv),
[complete summary](results/gradual-training/summary.json), per-episode JSON,
configuration, model hashes and paired outcome counts are in the result directory.
The evaluation comprised 800 validation episodes plus 400 fresh holdout episodes.
Rebuild the figure/archive with `venv/bin/python tools/summarize_gradual_training.py`.

### Artifacts and decision

Use `models/stage2_gradual_best.zip` as the best evaluated policy for the **new
gradual-patrol scenario**, keeping the original model and its historical results.
Open [the adapted demo](../../worlds/stage2_gradual_demo.wbt) in Webots.
The demo explicitly requests gradual patrols and stochastic actions.
`models/stage2_gradual_final.zip` is also preserved for investigation of late
training degradation. Existing stage demos were not switched automatically.

This evaluation supports adaptation to the changed motion in this layout. It
does not show generalization to random maps or other turning speeds, and it does
not isolate the effect of this retraining from every possible alternative.
Before adding complexity, inspect successful and failed trajectories to identify
how the adapted robot negotiates the rotating cones, especially at S1.

Follow-up completed: [trajectory and S1 phase diagnosis](gradual-diagnosis.md)
records 80 fresh matched episodes plus 48 controlled phase-sweep episodes.

Verification: 57 tests passed before training; all evaluation jobs completed,
matched initial patrol conditions and the selected-model hash were verified.
