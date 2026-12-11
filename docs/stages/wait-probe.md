# Scripted waiting diagnostic

**Result:** scripted waiting improves success from 46.5% to 75% on 200 fresh
matched episodes per arm. This is a hybrid policy with a hand-written rule, not
an improvement learned by PPO.

## Fixed protocol — 11 December 2026

Test whether a simple protected wait improves the existing adapted policy before
investing in another training intervention. This is an evaluation-only scripted
controller using supervisor state, not learned waiting or a safety guarantee.

Compare `stage2_gradual_best.zip` with and without `--wait-probe` on 200 matched
episodes each: 50 per seed 46000, 47000, 48000 and 49000. Use gradual patrols,
full action noise, identical initial sentinel conditions and per-episode action
RNG seeds. The base policy is still sampled on waiting steps. No model selection,
training or threshold adjustment uses these outcomes.

Before checkpoint, in `-0.15 <= x <= -0.07`, `-0.58 <= y <= -0.50`, and only when
an obstacle blocks S1's line of sight, command both wheels to zero. Release once
S1 is moving downward (`sin(heading)<-0.9`) below y=-0.55, or after 16 accumulated
seconds of waiting. After release the original policy controls the rest of the
episode. This window is a hypothesis; it does not predict the entire crossing or
protect against other sentinels. Leaving cover always hands control to the policy.

Run `venv/bin/python tools/wait_experiment.py` with Webots and a graphical display.
Compressed full trajectories and per-episode wait counts are stored in
`results/wait-probe/`; existing traces are reused. The probe is opt-in and only
available for full Stage-2 evaluation. The model file is preserved.

## Results

| Arm | Success | Detected | Timeout | S1 detections |
|---|---:|---:|---:|---:|
| Existing policy | 93/200 (46.5%) | 102 | 5 | 83 |
| Policy + scripted wait | 150/200 (75%) | 45 | 5 | 30 |

![Matched outcomes](results/wait-probe/comparison.png)

Waiting gains 67 previously failed episodes and loses 10 successful ones, a net
gain of 57 (+28.5 percentage points). A paired bootstrap with 10,000 episode
resamples gives a 95% interval of +21 to +36 points for these fixed policies.
The probe enters its protected zone in 197 episodes and actually waits in 162.
In **48 episodes it releases because of the 16-second cap**, so this experiment
does not isolate phase-aware release from a generic delay. A fixed-delay control
is needed before attributing the entire improvement to the selected S1 phase.

Mean successful duration rises from 43.2 to 48.9 seconds; these are different
successful subsets. The outcome supports testing learned waiting, but establishes
neither generalization to other layouts nor autonomous acquisition of the rule.

Open [the scripted-wait demo](../../worlds/stage2_wait_probe_demo.wbt) to inspect
the hybrid behavior. The default reference demo and model remain unchanged.
The next controlled experiment should compare this rule against fixed waits,
then use successful waiting trajectories to test learning the timing behavior.

Verification: **73 tests passed**, including protected stopping, one-time release,
reset between episodes and relinquishing control outside the protected zone.
All 200 wait traces contain at least the logged number of zero-wheel commands,
and none exceeds 16 seconds of commanded waiting. Initial sentinel conditions
match across arms and both use the same verified model hash. Rebuild the figure
and paired interval with `venv/bin/python tools/summarize_wait_probe.py`.
