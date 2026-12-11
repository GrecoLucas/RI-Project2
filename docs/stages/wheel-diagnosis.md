# Stage 2: commanded waiting versus slow wall movement

## Result — 11 December 2026

The longer passage in the adapted policy is predominantly **forward drive beside
the wall with little actual translation**, not commanded stopping. The existing
IR threshold also rarely activates the wall penalty in that region.

Replayed all 128 episodes from the [trajectory diagnosis](gradual-diagnosis.md)
with wheel commands, robot heading and proximity telemetry. All original episode
fields, including every saved robot position, outcome and sentinel trajectory,
are **exactly identical**. This replay supplies missing telemetry; it is not new
independent performance evidence. No model, reward, action or observation changed.

## Evidence from the 40 matched episodes per model

The wall strip is `-0.12 <= x <= -0.05`, `-0.85 <= y <= -0.5`, before checkpoint.
It lies beside the left face of the bottom obstacle. A slow interval means
translation below 0.01 m/s. A stop command means both wheel-command magnitudes
are at most 5% of the configured maximum; strong forward drive means **both**
wheels receive at least 50% of maximum in the forward direction.

| Measurement | Original | Adapted |
|---|---:|---:|
| Episodes with any stop command before checkpoint | 0/40 | 0/40 |
| Total time in wall strip | 322.432 s | 644.928 s |
| Slow time in wall strip | 78.336 s | 266.304 s |
| Slow wall time with strong forward commands | 76.864 s (98.1%) | 260.160 s (97.7%) |
| Median wheel commands in strip, left / right | 100% / 100% | 100% / 100% |
| Median actual translation in strip | 0.0194 m/s | 0.0145 m/s |
| Median maximum IR reading / 4096 in strip | 0.140 | 0.131 |
| Strip samples above current IR threshold of 0.2 | 1.07% | 0.72% |

Totals sum time across episodes, including failures; they are not per-episode
means. These descriptive sample statistics are temporally correlated, not
independent observations for a statistical significance test.

![Wheel commands during low translation](results/wheel-diagnosis/slow_commands.png)

Every strong-forward, slow-wall sample also has the robot heading within 60° of
the positive x direction, towards the obstacle. Measured rotation in the strip is
typically close to zero. Position, heading, commands and low translation together
support a diagnosis of pushing/sliding against the wall. There is no contact-force
or wheel-encoder measurement, so this does not directly measure contact or actual
wheel rotation, nor does it establish the policy's intent.

In the adapted policy's slow/strong-forward wall samples, the `near_wall` flag
is true for only **0.128 of 260.160 seconds**. The IR-based wall penalty therefore
does not discourage almost all of this specific behavior. This concerns the wall
penalty term; the robot still receives progress, time and other reward terms.

## Matched example and controlled phases

![Commands, actual motion, heading and proximity](results/wheel-diagnosis/commands_timing.png)

The example is the same shared success as the previous report: seed 35000,
episode 4. In the adapted episode, wheel commands remain largely saturated while
the robot spends much longer beside the wall. Its small heading angle produces
slow movement along that face. This is inconsistent with interpreting the period
as a motor-commanded stop.

The 24-phase S1 sweep per model gives the same finding: **zero stop-command
intervals before checkpoint**, while median time in the wall strip rises from
4.256 to 13.312 seconds. In those particular sweeps, translation in the strip
stays above the strict 0.01 m/s slow threshold. Slow-motion counts alone would
therefore miss the prolonged wall passage. Sweep success counts remain 9/24 and
17/24, and the fresh-episode scores remain 12/40 and 19/40.

## Decision

The next targeted experiment should **calibrate the wall-proximity penalty**
before trying a larger observation-space change. A threshold of 0.2 misses most
samples in the wall strip, but these trajectories alone cannot select a safe new
threshold: calibration should compare readings at known distances and headings,
including free space and deliberate stationary sheltering.

Then compare a calibrated penalty against an equally trained control, starting
from the same adapted checkpoint. Select checkpoints on validation seeds and use
fresh seeds for the final full-task comparison. Track wall residence, detections,
timeouts and stop commands as well as success. A stationary robot safely behind
cover should not be penalized simply for waiting; the intervention should target
driving into the obstacle. This is a proposed experiment, not an implemented or
validated training improvement. The current model and historical presets remain
available for comparison.

**Follow-up completed:** the [calibrated wall-penalty experiment](wall-penalty-experiment.md)
measured sensors at 80 controlled poses, implemented an optional front-IR/action
gate and trained matched control/intervention arms. Wall residence decreased, but
full-task success did not improve; the previous adapted model remains the reference.

## Trace format and reproduction

This replay used `meta.trajectory_schema_version = 2`:

- `robot_headings`: radians, `steps + 1` entries, including the reset pose.
- `wheel_commands_rad_s`: `[left, right]` targets actually passed to the motors
  after clipping, `steps` entries. These are commanded, not measured, velocities.
- `ir_max_normalized`: maximum of the eight sensor readings divided by 4096,
  `steps` entries, measured after each simulation step.
- `near_wall`: the exact Boolean used by that step's wall reward, `steps` entries.

Command `k` produces the transition from state `k` to state `k+1`. Heading is
recorded at both states; proximity and wall flags describe the end of the interval.
The compact `--results-file` excludes all per-step trajectory arrays. Existing
position/heading plots still read older traces.

Current schema 3 also records `front_ir_normalized`; see the
[wall-penalty experiment](wall-penalty-experiment.md) for its interpretation.

```bash
venv/bin/python tools/diagnose_wheel_commands.py
venv/bin/python tools/summarize_wheel_diagnosis.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 venv/bin/python -m pytest -q
```

The first command requires Webots and a graphical display. It preserves the
earlier diagnosis and writes separate compressed traces to
[`results/wheel-diagnosis/`](results/wheel-diagnosis/). Cached traces are reused;
move this new result directory aside before changing the protocol. The second
command rebuilds the metrics and plots without Webots.

Verification: **58 tests passed**, including a new test that checks clipped
commands, an in-place turn, a commanded stop, state/command alignment, and unchanged
evaluation with tracing disabled. The Webots replay matched all previous fields
for all 128 episodes; see `replay_verification.json`. Logs/manifests are in
`logs/vertical_curriculum/wheel_diagnosis_*`. The external ROS pytest plugin was
excluded using the same plugin-autoload setting as in the previous diagnosis.
