# Stage 2: diagnosing the adapted gradual-patrol policy

## Question and protocol — 11 December 2026

Does `stage2_gradual_best.zip` wait for S1, take a different route, or mainly
change when it reaches the same crossing?

Recorded **80 complete Webots episodes**: 40 per model, 20 each with fresh seeds
35000 and 36000. Reference: `stage2_final.zip`; adapted: `stage2_gradual_best.zip`.
Both use Stage 2, gradual patrols, full learned stochastic action noise and the
same initial sentinel states and per-episode action RNG seeds. No training or
model selection uses these episodes. The earlier 200-episode holdout remains
the larger performance estimate; this sample is for behavioral diagnosis.

Also recorded **48 controlled episodes**: 24 evenly spaced initial route phases
of S1 per model, seed 37000. S0/S2 starts and the action RNG seed stay fixed
across phases. These are diagnostic conditions, not independent random samples;
do not interpret their success fractions or automatically generated Wilson
intervals as population estimates.

## Results

| Fresh matched episodes | Original | Adapted |
|---|---:|---:|
| Success | 12/40 (30%) | 19/40 (47.5%) |
| Detected / timeout | 28 / 0 | 21 / 0 |
| Checkpoint reached | 21 | 28 |
| Detected by S0 / S1 / S2 | 9 / 19 / 0 | 6 / 14 / 1 |
| S1 detections before checkpoint | 19 | 12 |
| S1 detections moving / turning | 14 / 5 | 11 / 3 |

The adapted policy gains 17 previously failed episodes and loses 10 previously
successful ones; both succeed in 2 and both fail in 11. Matched initial
conditions do not mean the policies take the same actions.

![All trajectories and S1 failure positions](results/gradual-diagnosis/overview.png)

**The main bottleneck remains the passage around the top of the bottom wall,
before the checkpoint.** Twelve of the adapted policy's 14 S1 detections occur
before the checkpoint; the other two occur afterwards. Eleven occur while S1
is moving, so rotating cones alone do not account for the remaining problem.

## Timing, route and slow movement

The first crossing of `x >= 0.1 m` is a reproducible timing marker, not a guarantee
that the robot has safely passed S1. Among the 30 pairs in which both models
reach that marker, the median adapted-minus-original delay is **4.544 seconds**.
Episodes terminated before that crossing are excluded from this statistic.

Across each model's crossings, median crossing y is -0.422 m (original) and
-0.431 m (adapted). Together with the plotted paths, this suggests the adapted
policy largely retains the same narrow passage. Median time in the strip next
to the wall (`-0.12 <= x <= -0.05`, `-0.85 <= y <= -0.5`, before checkpoint)
increases from 7.232 to 11.520 seconds. This strip measures location and time;
it does not establish collision, purposeful waiting or a causal explanation.

For a separate slow-motion proxy, translation speed is reconstructed from
positions sampled every 64 ms. Before the checkpoint, within 0.6 m of S1, a
continuous interval below 0.01 m/s lasting at least one second occurs in 12/40
adapted episodes: 5 successes and 7 detections. The original has 9/40, all
detections. Slow movement can also mean turning or pressing against a wall;
these traces do not record wheel commands, robot heading or contact forces.

![Matched successful episode timing](results/gradual-diagnosis/timing.png)

This example is the first episode successful for both policies (seed 35000,
episode 4). The adapted robot spends much longer beside the wall and then
crosses. This is a case study, not proof of intent or an average strategy.

## Controlled S1 phase diagnostic

![S1 phase sweep](results/gradual-diagnosis/phase_sweep.png)

The original succeeds in 9/24 phases and the adapted policy in 17/24; all failures
in this controlled scenario are S1 detections. Among episodes reaching the
crossing marker, the original crosses at **11.07–13.12 s** and the adapted policy
at **20.22–22.53 s**. Three original and two adapted episodes end before crossing.

Changing S1's starting phase over the entire route produces a relatively narrow
crossing-time range within each model. This is consistent with a broadly delayed
passage rather than reliably waiting for a particular safe patrol phase. There
is some phase-dependent variation, and the experiment uses only one fixed
background/action seed, so it cannot establish that the policy ignores S1.

![First example in each paired outcome category](results/gradual-diagnosis/examples.png)

Examples are selected mechanically: the first gained, lost, shared-success and
shared-failure episode. Black dots are approximately two seconds apart. Cones
show the **terminal** sentinel poses; they do not represent visibility along the
whole preceding robot path and are drawn without obstacle clipping.

## Decision and next experiment

Keep the adapted checkpoint as the current gradual-patrol reference. The evidence
supports improvement in this layout, but not a claim that waiting is solved.

The next targeted experiment should address **choosing when to leave cover near
S1**, measuring successful crossing and full-task success separately. First add
robot heading and wheel-command recording to distinguish commanded stops from
slow sliding along the wall. A controlled comparison can then test whether
explicit sentinel motion observations (linear and angular velocity) improve
phase-dependent crossing, with an equally trained control using the existing
observations. The need for those observations remains a hypothesis, not a result.
Use separate validation and fresh holdout seeds, and preserve the current models.

**Follow-up completed:** the [wheel-command diagnosis](wheel-diagnosis.md) now
records these missing signals for the same 128 episodes. It finds forward drive
during most low-translation wall movement and a wall-proximity penalty that rarely
activates there. Calibrating that penalty is now the next targeted experiment,
ahead of adding sentinel velocity observations.

Do not treat simply training longer or further slowing the robot as a demonstrated
solution: delayed crossing still loses 10 previously successful matched episodes,
and the previous training run already showed degradation late in training.

## Reproduction and artifacts

```bash
venv/bin/python tools/diagnose_gradual.py
venv/bin/python tools/summarize_gradual_diagnosis.py
```

The first command requires Webots and a working graphical display. Existing
compressed traces are reused and checked against model hashes and initial
conditions. Move the result directory aside before changing the protocol.
The second command regenerates the figures and metrics from the archived traces,
without Webots. All four full-resolution trace files are gzip-compressed JSON in
[the result directory](results/gradual-diagnosis/), alongside `metrics.json`,
`summary.json` and `phase_sweep.json`. Model hashes, configuration and dependency
versions are embedded in each trace. Logs/manifests are under
`logs/vertical_curriculum/gradual_diagnosis_*`.

Verification: all 128 traces have the expected sample counts; recomputing terminal
detections from recorded positions, headings and obstacle occlusion agrees with
every logged detector ID. Matched initial conditions and unchanged model hashes
passed checks. All **57 tests passed** with
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 venv/bin/python -m pytest -q`; disabling external
plugin autoload avoids an unrelated installed ROS plugin's missing `lark`
dependency. Figures were rebuilt and visually inspected.
