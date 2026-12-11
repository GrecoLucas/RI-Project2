# Calibrated wall-driving penalty experiment

**Result:** the calibrated drive penalty reduces time beside the wall, but the
selected policy achieves 34.5% success versus 45% for the existing reference on
200 fresh matched episodes each. Keep `stage2_gradual_best.zip` as the reference;
the new penalty remains an optional experiment.

## Protocol — 11 December 2026

The [wheel diagnosis](wheel-diagnosis.md) found that the adapted policy usually
commands forward motion while moving slowly beside the wall, and the old IR
threshold seldom activates the wall penalty there.

Calibration measures all eight proximity sensors at 80 stationary poses: centre
distances 0.036, 0.04, 0.045, 0.05, 0.06, 0.08, 0.12 and 0.20 m from the left face
of the bottom obstacle, and headings -90, -60, -30, -15, 0, 15, 30, 60, 90 and
180 degrees. Each pose has 10 settling steps and 30 measurement steps. Distances
refer to the robot centre, not body clearance. Sentinels are disabled for this
sensor calibration only.

All 2,400 samples retain measured poses; maximum displacement from the requested
centre position was 0.84 mm during settling/measurement.

Use the front pair, ps0/ps7. Select the midpoint between the maximum per-pose 95th
percentile at centre distances >=0.045 m and the minimum per-pose 5th percentile
at distances <=0.04 m with headings within ±30 degrees. This gives **0.0561**
(normalized by 4096), between **0.04815** and **0.06408**. The rule uses only
calibration data, before training or evaluation. No classification guarantee is
claimed for unmeasured headings, surfaces or distances.

![Controlled front-IR calibration](results/wall-penalty/calibration.png)

Applied to the recorded readings, the new front threshold flags all 300 near,
facing samples, none of 1,800 far samples and none of 180 near samples parallel
to or facing away from the wall. The legacy threshold flags none of those near,
facing samples. These are calibration-set checks, not independent validation.
All actual calibration motor commands were zero, so the drive penalty's action
gate remains false at every sampled pose.

Two arms start from the same `stage2_gradual_best.zip`:

- **Control:** existing wall penalty (-0.5 when any normalized IR >0.2).
- **Drive:** the same -0.5 penalty, triggered only when front IR >0.0561 and both
  clipped normalized wheel commands exceed +0.05. Stopping, reversing and pivoting
  with a stationary or backward wheel do not activate this term.

Each continues PPO for 150,000 requested steps (rounded by PPO rollout length),
training seed 7, entropy 0.005, full-task starts and three gradual-patrol sentinels.
All other observations, actions, rewards and environment parameters stay the same.
The existing stage presets and demos retain the legacy penalty by default.

Save snapshots every 50,000 steps. Evaluate the three snapshots and final model
per arm on 80 validation episodes: 40 each with seeds 39000 and 40000. Select the
best **trained** candidate per arm by most successes, then fewest timeouts, then
earliest checkpoint. Evaluate the untrained starting checkpoint separately;
selection does not automatically replace it as the recommended policy.

Freeze both selections before evaluating each selected policy and the starting
checkpoint on **200 fresh matched episodes**: 50 each with seeds 41000, 42000,
43000 and 44000. Use full learned action noise and the same per-episode action
RNG seeds and initial sentinel conditions. Evaluate all models with the same
legacy reward for comparable return reporting; reward does not enter policy
prediction and success/detection/physics are unchanged. Archive full holdout
trajectories for wall residence, low translation and command analysis.

This compares a combined change in proximity threshold, sensor selection and
action gating against continued training. It does not isolate those components
and uses only one training seed.

## Validation selection

| Additional steps | Control successes / 80 | Control timeouts | Drive successes / 80 | Drive timeouts |
|---:|---:|---:|---:|---:|
| 50,000 | 36 | 9 | 22 | 0 |
| 100,000 | **41** | 9 | **28** | 0 |
| 150,000 | 15 | 49 | 24 | 0 |
| 151,552 (final) | 12 | 51 | 24 | 0 |

The starting policy scored 39/80 successes with 2 timeouts. Both arms selected
the 100,000-step snapshot. Late control training degraded sharply. Both selections
were frozen before starting the fresh holdout evaluations.

![Validation checkpoint selection](results/wall-penalty/validation.png)

## Fresh holdout results

| Policy | Success / 200 | Detected | Timeout | Median wall-strip time |
|---|---:|---:|---:|---:|
| Existing adapted reference | **90 (45%)** | 106 | 4 | 12.608 s |
| Equally trained control, selected checkpoint | 80 (40%) | 95 | 25 | 18.208 s |
| Calibrated drive penalty, selected checkpoint | 69 (34.5%) | 131 | 0 | **2.880 s** |

![Holdout outcomes and wall residence](results/wall-penalty/holdout.png)

The wall-strip definition matches the previous diagnosis: `-0.12 <= x <= -0.05`,
`-0.85 <= y <= -0.5`, before checkpoint. The intervention reduces the targeted
behavior, including in the **29 episodes successful for both drive and reference**:
their median paired wall-time change is **-7.488 s**. It is not simply a shorter
residence caused by earlier failed episodes. However, median full-episode duration
on those shared successes changes by **+1.088 s**, so the reduced wall residence
does not establish an overall speed improvement.

Against the reference, drive gains 40 previously failed episodes but loses 61
successful ones: a net loss of 21 successes (**-10.5 percentage points**). A paired
episode bootstrap (10,000 resamples) gives a 95% interval of **-20.0 to -1.0 points**.
Against the equally trained control it gains 42 and loses 53, a difference of
**-5.5 points**, with interval **-15.0 to +4.0**. That comparison is inconclusive
about success; it does not support promoting the new policy. The control versus
reference difference is -5 points, with interval -14.5 to +4.5. These intervals
describe episode sampling for these fixed policies, not variability across
independent training runs.

![All fresh holdout trajectories](results/wall-penalty/holdout_trajectories.png)

The drive policy leaves the wall strip sooner and follows a wider set of routes.
Its S1 detections rise from 88 to 103, and S0 detections from 14 to 27, relative
to the reference. Checkpoint reach counts are 114 (reference), 113 (control) and
105 (drive). No policy produces a stop command lasting one second before the
checkpoint. Drive has just **0.256 s** of stop-command intervals in total across
200 episodes, using the earlier definition of both wheel magnitudes <=5% of the
maximum. Exempting stationary sheltering from the penalty did not itself teach
the policy to wait.

## Decision and artifacts

The sensor calibration addresses the missing wall signal, and the optional
action gate permits stopping, retreating and pivoting without this wall term.
The training result does **not** solve safe passage timing. Keep the existing
adapted model and default legacy stage configuration as the reference. Further
work should explicitly test learning when to stop behind cover and when to leave,
rather than assuming removal of wall sliding automatically improves evasion.

Both selected policies, all six periodic snapshots and both final models are
preserved under `models/stage2_wall_*`. To inspect them, open
[the control demo](../../worlds/stage2_wall_control_demo.wbt) or
[the drive experiment demo](../../worlds/stage2_wall_drive_demo.wbt). They use the
same demonstration seed 45000 and per-episode stochastic action seeds; they are
experimental comparisons, not replacements for the reference demo.

The experiment completed **303,104 additional training steps**, 720 validation
episodes and 600 fresh holdout episodes. `diagnostic_summary.json` records paired
counts and intervals; `holdout_metrics.json` records per-episode wall diagnostics.
All 600 full-resolution holdout traces are preserved as compressed JSON, with
model hashes, configs and dependency versions. Both training Monitor logs are
archived alongside the results.

Verification: all 600 traces have aligned command/state arrays and commands within
motor limits; recomputed terminal FOV/occlusion detections agree with every logged
detector ID. Initial sentinel conditions match across all three policies, selected
model hashes match the frozen selection, the original model hash is unchanged,
and controller source hashes match the pre-training protocol. See
`results/wall-penalty/verification.json`. All **72 tests passed** before training;
the controller code was unchanged throughout the experiment. Figures were rebuilt
from the archived data and visually inspected.

## Reproduction

```bash
venv/bin/python tools/wall_penalty_experiment.py
venv/bin/python tools/summarize_wall_penalty.py
```

Requires Webots and a graphical display. Existing files are reused only under the
recorded protocol and model hashes. `results/wall-penalty/protocol.json` freezes
configuration, seeds and controller source hashes before training. Move outputs
and corresponding `stage2_wall_*` models aside before changing the protocol.
Calibration, validation, selections and holdout traces are preserved in
[`results/wall-penalty/`](results/wall-penalty/); logs and run manifests use
`logs/vertical_curriculum/wall_*`. Original models are preserved.

The summary command rebuilds plots and diagnostics without Webots; use
`--calibration-only` to rebuild only the calibration figure and sample coverage.

The optional controller arguments are `--wall-penalty-mode drive` and an explicit
`--wall-ir-threshold 0.0561`. `--mode calibrate-wall --stage 2 --results-file PATH`
runs sensor calibration. Trace schema 3 adds `front_ir_normalized` (one entry per
control interval); `near_wall` remains the exact flag that triggers the active
wall penalty, including the action gate in drive mode.

Pre-training verification: **72 tests passed**, including exemption of stops,
retreats and pivots, rejection of side-only/free-space readings, and identical
motion/observations with the opt-in reward change.
