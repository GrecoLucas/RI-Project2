# Stage 3: Virtual lidar and front-clearance reward

[← Stage 2](stage-2.md) · [All stages](README.md)

| | |
|---|---|
| **Status** | 🟡 Partial: lidar and reward work and are tested. Training cut wall contact by ~2/3 but lowered success (51.5% → 40%), so the best stage-2 brain remains the reference |
| **Contract goal** | Main goals (evade sentinels in a complex room), and the first step towards the extra merit *"dynamically map the surrounding environment"*: the robot now **senses** walls and obstacles at a distance |
| **Preset** | `--stage 3` |
| **Model** | [`models/stage3_init.zip`](../../models/stage3_init.zip) (starting point = best stage-2 brain; also the validation winner, so `stage3_lidar_best.zip` is identical to it), [`models/stage3_lidar_50000_steps.zip`](../../models/stage3_lidar_50000_steps.zip) (trained 50k steps, fewer wall contacts), [`models/stage3_lidar_final.zip`](../../models/stage3_lidar_final.zip) (400k steps) (all versioned) |
| **Watch it** | [`worlds/stage3_before_demo.wbt`](../../worlds/stage3_before_demo.wbt) (best stage-2 brain, lidar ignored), [`worlds/stage3_demo.wbt`](../../worlds/stage3_demo.wbt) (50k-step lidar brain). Both draw the lidar rays |

## Goal
The long-term goal is a robot that **generalizes**: it must cope with rooms it has never seen (walls in other
places, later walls that move), instead of memorizing one route. Until now the robot only "felt" walls with the
8 e-puck IR sensors (about 5–7 cm) and knew its absolute position. In a fixed room that is enough, because it can
memorize where the walls are. In a random room it would only notice a wall when it drives into it. In the stage-2
videos it often **drives face-first into the walls**.

Stage 3 keeps the stage-2 room (same obstacles, sentinels and gradual patrols) and adds two things:
1. a **360° lidar** in the observation, so the robot sees walls, obstacles and sentinels up to 1 m away;
2. a **front-clearance reward** that warns the robot *before* it hits a wall in front of it.

This is the prerequisite for the random rooms of Stage 5, and later for SLAM.

## What changed compared with Stage 2

![Virtual lidar](img/stage3_lidar_wall.png)

*The robot next to the bottom wall: 24 lidar rays (dark = hit, light = nothing within 1 m), red dots =
sentinel bodies, orange wedge = the front sector used by the clearance reward.*

1. **Virtual lidar (computed in Python).** Every step, 24 rays (one every 15°, ray 0 straight ahead,
   counter-clockwise) are cast from the robot centre against the arena walls, the obstacles and the sentinel
   bodies (circles of 3.5 cm), up to 1 m. The range is longer than the sentinels' 0.4 m detection range, so the
   robot can see a sentinel before the sentinel can see it.
   Each ray becomes `distance / 1 m` in [0, 1] (1 = nothing in range).
   *Why virtual?* It is exact and fast, it is unit-tested without Webots, and the same code will be reused by a
   fast 2D training simulator. The pose still comes from the Supervisor (SLAM is a later stage).
   Code: `ray_box_distance`, `ray_circle_distance`, `ray_arena_distance`, `cast_rays`, `cast_lidar` in
   [`logic.py`](../../controllers/sentinel_agent/logic.py); settings in `LidarConfig` in
   [`config.py`](../../controllers/sentinel_agent/config.py).
2. **Observation: 31 → 55 floats.** The 24 rays are appended **at the end** (indices 31–54). Indices 0–30 are
   exactly the stage-2 observation, and stages 0–2 still have 31 inputs, so all older models keep loading.
3. **Front-clearance reward** (`clearance_penalty = −0.15`). The closest wall/obstacle within ±30° of the heading
   costs `−0.15 × (1 − d / 0.15 m)` per step: nothing at 15 cm or more from the robot centre, the full value at
   contact. Sentinels do not count. Driving *parallel* to a wall is not punished (only ±30° in front).
   It comes on top of the existing IR wall penalty, which only fires once the robot already touches the wall.
   Code: `front_clearance` in `logic.py`, `clearance_*` in `RewardConfig`.
4. **Fair starting point.** [`tools/expand_model_obs.py`](../../tools/expand_model_obs.py) copies the best
   stage-2 model (`stage2_gradual_best.zip`, ~50%) into a 55-input model whose lidar weights are **zero**
   (`stage3_init.zip`). It acts exactly like the stage-2 model (unit-tested), so the "before" is the best stage-2
   robot. The only difference after training is what it learned to do with the lidar and the new reward.
5. **New metric:** `wall_contact_mean_s`, the seconds per episode with the IR wall flag on, in every evaluation
   summary ([`evaluation.py`](../../controllers/sentinel_agent/evaluation.py)).

Extra reward term in this stage:

| Term | Value | When |
|---|---|---|
| Front clearance | `−0.15 × (1 − d / 0.15)` | every step a wall/obstacle is closer than 15 cm within ±30° in front |

Everything else (room, sentinels, other rewards, action) is identical to Stage 2.

## How to run
Create the starting model (once, no Webots needed; already versioned):
```
python tools/expand_model_obs.py
```
Full experiment: train, select a snapshot on validation seeds, test on 200 new episodes, compared with the
starting model on the same sentinel starts. Needs `webots` on the `PATH`
(e.g. `set PATH=%LOCALAPPDATA%\Programs\Webots\msys64\mingw64\bin;%PATH%` in `cmd`):
```
python tools/stage3_lidar_experiment.py
```
Only the training (headless, same arguments as the script):
```
"--mode" "train" "--stage" "3" "--patrol-motion" "gradual" "--model" "models/stage3_init.zip" "--timesteps" "400000" "--ent-coef" "0.005" "--checkpoint-every" "50000" "--run-name" "stage3_lidar"
```
Watch it: open `worlds/stage3_before_demo.wbt` and `worlds/stage3_demo.wbt`. Both pass `--show-lidar`, so the
3D view shows the 24 lidar rays as lines at floor level: **blue** = the ray hits a wall, an obstacle or a
sentinel; **light blue** = nothing within 1 m; **orange** = the ±30°, 15 cm front sector of the clearance reward.
The drawing is visual only (no collision, no effect on the observation) and is off in training. Add
`--show-lidar` to the `controllerArgs` of any stage-3 world to turn it on.
Draw the lidar from any pose: `python tools/plot_lidar.py --x -0.12 --y -0.62 --heading 10`.

## Results
Protocol: the same as the [gradual-training experiment](gradual-training.md). Continue from `stage3_init.zip`
for 400k steps (`ent_coef 0.005`, gradual patrols, ~19 min at ~350 steps/s) and save a snapshot every 50k steps.
Validate every snapshot on seeds 29000/30000 (100 episodes, stochastic policy). Select most successes, then fewest
timeouts, then least wall contact. Then test on 200 new episodes (seeds 31000–34000), compared with the starting
model on the **same** sentinel starts. Raw data: [`results/stage3-lidar/`](results/stage3-lidar/).

**Validation (100 episodes per snapshot)**

| Snapshot | Success | Detected | Timeout | Wall contact (s / episode) |
|---|---|---|---|---|
| start (`stage3_init`, = best stage-2 brain) | **50** | 50 | 0 | 1.95 |
| 50k | 44 | 55 | 1 | 0.52 |
| 100k | 35 | 64 | 1 | 0.36 |
| 150k | 29 | 70 | 1 | 0.59 |
| 200k | 31 | 69 | 0 | 0.33 |
| 250k | 30 | 70 | 0 | 0.45 |
| 300k | 28 | 70 | 2 | **0.24** |
| 350k | 17 | 81 | 2 | 0.36 |
| 400k / final | 16 | 84 | 0 | 0.34–0.50 |

No snapshot beat the start, so the selection kept `stage3_init.zip`.

**Test (200 new episodes, same sentinel starts)**

| Model | Success | Detected | Timeout | Wall contact | Success Wilson 95% |
|---|---|---|---|---|---|
| Start (best stage-2 brain, lidar ignored) | **103 (51.5%)** | 94 | 3 | 1.59 s | 44.6–58.3% |
| 50k lidar snapshot (extra test, the demo brain) | 80 (40%) | 115 | 5 | **0.57 s (−64%)** | 33.5–46.9% |

What we learned:
- **The new reward does what was asked.** With the lidar warning, the robot almost stops driving into walls:
  wall contact drops from ~2 s to 0.24–0.6 s per episode as soon as training starts.
- **But success falls, because touching the wall was useful.** Almost all the extra detections come from
  **S1**, the vertical sentinel next to the bottom wall (95 vs 75 detections by S1 in the test). The stage-2
  brain slid *along* that wall, hidden from S1. Keeping its distance makes the robot visible. This is the same
  trade-off as the [IR wall-penalty experiment](wall-penalty-experiment.md) (less wall time, 45% → 34.5%).
- **Longer training makes it worse** (50% → 16%). The policy keeps optimizing the clearance term and drifts away
  from the hiding route. This is typical of a dense shaping term that competes with a sparse goal.
- **Not a lidar problem.** The lidar inputs start at zero weight, so the drop comes from the new reward, not from
  the new observation.

Next things to try (not done yet): a much smaller clearance penalty (e.g. −0.03), or one that only applies
when *driving into* the wall (both wheels forward); the lidar without the clearance reward, to measure the effect of
the observation alone; and random rooms (Stage 5), where seeing walls at a distance should matter far more than in
one fixed room.

## Limitations
- **Still the stage-2 room.** Spawn, checkpoint, exit and obstacles do not move, so the robot can still memorize
  the route. The lidar only pays off fully in random rooms.
- **Privileged information remains.** The observation still has the absolute position and the exact sentinel
  slots, and the lidar uses the Supervisor's exact pose. Removing these is the egocentric stage (SLAM + tracking).
- **The lidar is virtual.** It is exact (no noise by default, `noise_std` is available) and it is not a Webots
  device. To see it, the demo worlds pass `--show-lidar`, which draws the rays as lines (see *How to run*).

## What comes next
**Stage 4, egocentric observation:** drop the absolute position and the privileged sentinel slots, and estimate
the pose (SLAM from the lidar + odometry) and the sentinels (detection + Kalman tracking) instead. Then
**Stage 5, random rooms:** random spawn, checkpoint, exit, obstacles and patrols, tested on rooms never seen in training.
