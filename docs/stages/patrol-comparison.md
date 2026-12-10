# Instantaneous versus gradual sentinel turns

Same original policy (`models/stage2_final.zip`), Stage 2 room, rewards and full
learned action noise. Evaluate 200 episodes per patrol: 50 each for seeds
24000, 25000, 26000 and 27000. Verify identical initial positions and headings.
The action RNG is reset per episode using the same seeds in both variants.

Instantaneous: constant 0.08 m/s with immediate direction changes at waypoints.
Gradual: maximum 0.08 m/s, 12 cm acceleration/braking, 0.3 s pause, rotation
at 60 degrees/s. Random initial phases sample distances along a route, not
paused/turning states. This comparison therefore measures performance under
that reset distribution, not uniformly sampled patrol time.

Outcomes include the detecting sentinel and its movement state at the terminal
sample. “During turn” means at least one detector was turning at that sample;
multiple simultaneous detectors are recorded separately. It does not imply the
turn caused the detection. The control interval remains 64 ms, so transitions
between samples are not individually attributed.

Run `venv/bin/python tools/patrol_comparison.py`. Existing result files are reused;
move them aside before changing the protocol. Five extra episodes with seed 28000
record positions, headings, movement states and speeds for visual inspection,
separately from the 200-episode scores. No model is retrained in this comparison.

## Results — 10 December 2026

| Patrol | Success | Detected | Timeout | Mean successful duration |
|---|---:|---:|---:|---:|
| Instantaneous turns | 82/200 (41%) | 118 | 0 | 34.1 s |
| Gradual turns | 68/200 (34%) | 132 | 0 | 34.8 s |

![Outcome comparison](results/patrol-comparison/comparison.png)

The gradual patrol lost 57 previously successful matched episodes and gained 43,
a net loss of 14 successes (7 percentage points). These 200 episodes suggest
that the existing policy handles the new patrol less well; one model and this
seed set do not establish a general effect. Success Wilson 95% intervals overlap:
34.4–47.9% for instantaneous turns and 27.8–40.8% for gradual turns.

| Detector | Instantaneous patrol | Gradual patrol | Gradual detections during rotation |
|---|---:|---:|---:|
| S0 (middle) | 4 | 39 | 23 |
| S1 (vertical) | 114 | 93 | 25 |
| S2 (top) | 0 | 0 | 0 |

**48 of the 132 detections (36.4%) occurred while a detector was turning.**
The other 84 occurred during movement; none occurred during the stationary pause.
The changed timing and sweeping cone shift failures towards S0. This observation
does not isolate whether the rotation, braking or longer patrol period caused a
specific failure: they changed together.

### Motion inspection

Inspected a time-series figure from the actual Webots preview, rather than a
rendered camera/video capture. It shows braking to zero, constant position during
the pause and turn, a gradual 180-degree heading change and acceleration away.
Checked 1,049 consecutive pause/turn samples across the five preview episodes:
position remained fixed and speed was zero. Short intervals crossing a movement
transition were excluded from that stationary-sample check.

![Recorded Webots motion](results/patrol-comparison/motion_trace.png)

The movement matches the requested sequence. Keep it as the new patrol behavior;
the old policy's previous performance is not a suitable reference for retraining
without measuring it under the new motion. A next training experiment should
continue from the original policy using gradual patrols, select checkpoints on
validation seeds, and compare on fresh seeds with an untrained copy of the
original policy **also running gradual patrols**.

No new training was run as part of this comparison. The model files were preserved.
The original environment remains reproducible with `--patrol-motion instant`;
default `--patrol-motion gradual` uses the requested behavior.

All per-episode evidence, configs and model hashes are in
[the result directory](results/patrol-comparison/), including
[summary.json](results/patrol-comparison/summary.json). The five preview episodes
are separate from the 400 scored episodes. Rebuild figures and the stationary
sample check with `venv/bin/python tools/plot_patrol_comparison.py`.

Verification: 57 tests passed, including visibility during an in-place turn;
matched initial patrol conditions and the unchanged model hash passed checks.

