# Action-noise experiment

No retraining or model-file modification. Both Stage 2 models are evaluated with
0, 25, 50, 75 and 100% of their learned Gaussian action standard deviation.
Scaling happens before clipping wheel commands; zero uses deterministic prediction,
and one retains the original stochastic policy.

Validation: 25 episodes each for seeds 6000 and 7000 (50 per configuration).
Selection: most successes, then fewest timeouts; remaining ties follow the script's
stable ordering. Holdout: 50 episodes each for seeds 8000, 9000, 10000 and 11000,
for both the selected configuration and the original model at full noise.
These seeds are separate from validation and from the previous curriculum experiment.

Run `venv/bin/python tools/noise_experiment.py` with Webots available.
Completed JSON outputs are reused; remove/move the result directory before changing
this protocol or its implementation. Raw per-episode data, model hashes and dependency
versions are archived in `results/noise-experiment/`.

## Results — 10 December 2026

| Model | Noise | Success / 50 | Detected | Timeout |
|---|---:|---:|---:|---:|
| original | 0% | 3 | 12 | 35 |
| original | 25% | 12 | 16 | 22 |
| original | 50% | 17 | 30 | 3 |
| original | 75% | 17 | 33 | 0 |
| original | 100% | 25 | 25 | 0 |
| vertical | 0% | 12 | 37 | 1 |
| vertical | 25% | 8 | 33 | 9 |
| vertical | 50% | 0 | 7 | 43 |
| vertical | 75% | 0 | 2 | 48 |
| vertical | 100% | 1 | 4 | 45 |

![Validation noise sweep](results/noise-experiment/validation.png)

The selected configuration was the **original model with full noise**, which is
also the reference. On 200 new holdout episodes it achieved **87 successes (43.5%),
113 detections (56.5%) and zero timeouts**. The success Wilson 95% interval is
36.8–50.4%; mean duration among successful episodes was 34.2 seconds.
S1 caused 110 detections and S0 caused three.

This does not demonstrate an improvement over the previous 45% result: the seeds
changed, and the selected policy did not. The reference rerun evaluates the same
configuration and same seeds; it is a reproducibility check, not an independent
additional set of 200 test episodes. The protocol contains 500 validation episodes
and 200 unique holdout episodes, plus that repeated control run.

Keep the original policy at full noise. Intermediate noise did not beat it in
validation. Only the selected configuration was evaluated on holdout, so this
experiment does not establish a definitive ranking of all alternatives on unseen
seeds. It also does not test generalization to other layouts.

All raw results and selection records are in [the result directory](results/noise-experiment/).
Model files and rewards were preserved. Existing tests: 48 passed.

Periodic validation and best-checkpoint saving remain the next **training** task;
no new training was performed in this noise experiment.
