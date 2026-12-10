# Stage 2 experiment: isolate the vertical sentinel

[Stage 2](stage-2.md) · [Stage index](README.md)

## Question and controlled change

The original Stage 2 curriculum learns the obstacle layout with S0 (middle patrol),
then adds S1 (vertical patrol) and S2 (top patrol). The documented trajectories
suggest S1 is the main failure point. Does learning with **S1 alone** first improve
the final three-sentinel policy?

The candidate continues from `stage1_final.zip`, trains for 300,000 additional
steps with S1 alone (`ent_coef=0.01`), then for 400,000 additional steps with all
three sentinels (`ent_coef=0.005`). The layout, observation, reward and training
budget match the original curriculum. PPO rounds each training budget up to
complete rollouts. Training seed is 0. No detection-penalty change is mixed into
this experiment.

S1 remains in observation slot 1 even when it is the only active sentinel;
slots 0 and 2 are zero. `--sentinel-ids 1` selects S1, whereas the old
`--sentinels 1` still selects S0. Patrol-phase RNG draws include the full stage
population, so isolated S1 and full-stage S1 receive matching starts for a seed.
The frozen stages and original model files are preserved.

## Evaluation protocol

- Evaluate the original and candidate models on the full Stage 2 environment.
- **200 episodes per policy mode:** 50 episodes for each seed 1000, 2000, 3000, 4000.
- Report deterministic and stochastic policies separately.
- For multi-seed stochastic evaluation, reset the action RNG to `seed + episode`
  each episode. Patrol phases use the environment's independent RNG stream.
  This avoids coupling an episode's action RNG to earlier episode lengths.
- Save pooled and per-seed success/detection/timeout counts, Wilson 95% intervals
  for success, and mean/median duration of successful episodes only.
- Save the detecting sentinel IDs, initial patrol positions/headings, path length
  and final robot position per episode. Multiple simultaneous detectors are all
  recorded, so their counts can sum to more than the number of detections.
- Also run a **20-phase deterministic diagnostic sweep** of S1, seed 5000,
  holding S0/S2 starts fixed. This is diagnostic, not part of the 200-episode score.
  Save full trajectories and sentinel headings.

The diagnostic counts slow translation (<1 cm/s) before the checkpoint in the
bottom-wall approach region (`-0.3 <= x <= 0.15`, `y < -0.35`), including how much
of it occurs behind an obstacle relative to S1. These are **proxies**: turning or
being stuck also counts as slow movement. They do not prove deliberate waiting.

One training seed cannot establish that the curriculum is generally better.
The evaluation confidence intervals describe episode sampling, not variation
between independently trained policies. New evaluations use the currently
installed dependencies, recorded in each JSON; historical checkpoints were
saved with Stable-Baselines3 2.7.1. Compare both models using these new runs,
rather than treating the old 42% figure as an exact reference.

## Reproduce

From the repository root, with Webots on PATH and its display available:

```bash
venv/bin/python tools/stage2_experiment.py --resume
```

Use `--part baseline`, `--part train` or `--part evaluate` to run a single phase.
`--resume` skips completed jobs with matching arguments and existing outputs;
use a fresh run after modifying code or dependencies.

The runner uses the Python environment that launched it, creates temporary
worlds with physics seed 0, and removes those worlds on completion. Every run
has a controller log, Webots log and argument/status manifest in
`logs/vertical_curriculum/`. A controller crash or missing completion marker
fails the run instead of being counted as an evaluation result.

Candidate artifacts:

- `models/stage2_vertical_warmup_final.zip`: S1-only warm-up.
- `models/stage2_vertical_final.zip`: candidate after all three sentinels.
- `logs/stage2_vertical_warmup.monitor.csv`, `logs/stage2_vertical.monitor.csv`:
  episode-level training data.
- `logs/vertical_curriculum/{baseline,vertical}_{stochastic,deterministic}.json`:
  complete evaluation records.
- `logs/vertical_curriculum/{baseline,vertical}_phase_sweep_trajectories.json`:
  diagnostic trajectories.

The candidate is experimental; it does not replace `stage2_final.zip` or its demo.

For a visual comparison, open
[`stage2_vertical_before_demo.wbt`](../../worlds/stage2_vertical_before_demo.wbt)
and [`stage2_vertical_demo.wbt`](../../worlds/stage2_vertical_demo.wbt). Both use
deterministic actions and the same 20 episode starts. Add `--stochastic` to both
worlds to reproduce the sampled-action comparison instead.

After all runs complete, generate the compact archive and comparison figure:

```bash
venv/bin/python tools/summarize_stage2_experiment.py
venv/bin/python tools/plot_trajectories.py logs/vertical_curriculum/baseline_phase_sweep_trajectories.json -o docs/stages/results/vertical-curriculum/baseline_phase_sweep.png
venv/bin/python tools/plot_trajectories.py logs/vertical_curriculum/vertical_phase_sweep_trajectories.json -o docs/stages/results/vertical-curriculum/vertical_phase_sweep.png
```

The archive in `docs/stages/results/vertical-curriculum/` includes episode CSV,
summary JSON, training monitor CSVs, run manifests and figures. The comparison
script verifies that both policies faced identical initial sentinel conditions.

Validation: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 venv/bin/python -m pytest -q`.
Disabling plugin auto-loading avoids unrelated ROS test plugins on this machine.
Tests cover observation-slot compatibility, matching phase streams, phase overrides,
detector identities, multi-seed evaluation and successful-episode duration statistics.

## Results

Completed on **10 December 2026**, in Webots R2025a. The evaluation comprises
800 random-phase episodes (200 per model/mode) plus 40 phase-sweep episodes.
All matched episode pairs passed the initial-sentinel-condition check.

| Model | Policy | Success | Detected | Timeout | Mean successful duration |
|---|---|---:|---:|---:|---:|
| Original Stage 2 | stochastic | **90/200 (45%)** | 110 (55%) | **0 (0%)** | 32.4 s |
| Vertical-first | stochastic | 2/200 (1%) | 14 (7%) | 184 (92%) | 62.2 s (only 2 successes) |
| Original Stage 2 | deterministic | 26/200 (13%) | 48 (24%) | 126 (63%) | 49.6 s |
| Vertical-first | deterministic | **53/200 (26.5%)** | 141 (70.5%) | **6 (3%)** | 36.9 s |

![Outcome comparison](results/vertical-curriculum/comparison.png)

Success Wilson 95% intervals: original stochastic 38.3–51.9%, candidate
stochastic 0.3–3.6%, original deterministic 9.0–18.4%, candidate deterministic
20.9–33.0%. The exact results, configuration and model hashes are in
[`summary.json`](results/vertical-curriculum/summary.json); all episode records
are in [`episodes.csv`](results/vertical-curriculum/episodes.csv).

Successes per seed (out of 50 each):

| Seed | Original stochastic | Candidate stochastic | Original deterministic | Candidate deterministic |
|---|---:|---:|---:|---:|
| 1000 | 14 | 0 | 6 | 15 |
| 2000 | 24 | 1 | 5 | 16 |
| 3000 | 29 | 1 | 8 | 14 |
| 4000 | 23 | 0 | 7 | 8 |

### Interpretation

- **The original bottleneck was confirmed:** S1 caused 108 of the original
  stochastic policy's 110 detections. S0 caused the other two.
- **Deterministic navigation improved, but evasion remains weak.** Timeouts fell
  from 126 to 6, while detections rose from 48 to 141. S1 caused 125 of those
  candidate detections; S0 caused 16. In matched deterministic episodes, the
  candidate gained 46 successes and lost 19, a net gain of 27 (+13.5 percentage
  points).
- **The stochastic policy deteriorated sharply.** It lost 88 previously
  successful episodes and gained none. Its action standard deviations grew
  from approximately `[0.669, 0.390]` to `[0.945, 0.636]` (left/right, before
  clipping to the action limits). Larger action variation is a plausible
  contributor, but a controlled noise/entropy experiment would be needed to
  establish causality.
- **Do not promote this candidate as the new default.** The original stochastic
  policy remains the best evaluated configuration at 45%. Keep the candidate
  as evidence that the curriculum changes behavior, and as a separate
  deterministic demonstration.

### Training and phase diagnostics

Warm-up completed 301,056 steps and the full stage completed 401,408 steps,
matching PPO's rollout-rounded budgets for the original curriculum. The
warm-up had 8 successes in 216 training episodes, ending at 6% success over
its last 100 episodes. The full stage had 102 successes in 415 episodes, but
ended at only 4% success and 79% timeouts over its last 100 episodes.
These are training metrics, not evaluation scores.

![Candidate training curves](results/vertical-curriculum/training.png)

The 20-phase deterministic diagnostic changed from **2 successes / 11 detections /
7 timeouts** to **3 successes / 14 detections / 3 timeouts**. Candidate wall-crossing
times vary with S1's starting phase, but the diagnostic does **not** show reliable
waiting for a safe opportunity: successful candidate episodes have at most 0.26 s
of slow, occluded motion in the measured approach region; long pauses in this
region appear in failures instead. For example, phase 0.9 includes 9.66 s of such
motion before detection. This remains a limited diagnostic with fixed S0/S2 starts.

| Original deterministic policy | Vertical-first deterministic policy |
|---|---|
| ![Original phase sweep](results/vertical-curriculum/baseline_phase_sweep.png) | ![Candidate phase sweep](results/vertical-curriculum/vertical_phase_sweep.png) |

### Decision and next experiment

Keep the original model and reward as the reference. A larger detection penalty
was not applied in this round: the candidate's sampled training/evaluation behavior
is dominated by timeouts, so stronger punishment could reinforce inactivity.

The next controlled experiment should address checkpoint selection and policy
stability: start from the working Stage 2 model, use a separate validation seed
set to retain the best checkpoint, and test reduced entropy against an otherwise
identical continuation. A detection-penalty ablation can follow once blocking is
under control. Neither experiment has been run here.

Limitations: one training seed; fixed layout and privileged observations remain.
The initial warm-up execution was interrupted by the command session and restarted
from the original Stage 1 model; the archived results use only the completed run.
