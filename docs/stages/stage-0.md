# Stage 0: Fixed layout, no sentinel

[← All stages](README.md) · [Next: Stage 1 →](stage-1.md)

| | |
|---|---|
| **Status** | ✅ Done |
| **Contract goal** | Intermediate goal 1: *train the robot with RL to escape the room after passing through a checkpoint, keeping the spawn, finish and checkpoint in the same spot* |
| **Preset** | `--stage 0` |
| **Model** | [`models/stage0_final.zip`](../../models/stage0_final.zip) (versioned in the repository) |
| **Watch it** | open [`worlds/stage0_demo.wbt`](../../worlds/stage0_demo.wbt) in Webots |

## Goal
Learn the basic task with reinforcement learning (PPO): drive from the spawn to the **checkpoint**
(green) and then to the **exit** (blue). There are no sentinels yet.

## Environment

```
 y ^
   |  +-----------------------------------+
   |  |                         ( EXIT )  |   blue pad  (0.75, 0.75), radius 12 cm
   |  |                                   |
   |  |                                   |
   |  |                    ( CHECKPOINT ) |   green pad (0.6, -0.6), radius 10 cm
   |  | [e-puck]                          |   spawn     (-0.8, -0.8), facing +x
   |  +-----------------------------------+
   +--------------------------------------------> x        arena: 2 m x 2 m
```

- **Fixed layout:** spawn, checkpoint and exit are the same in every episode.
- **Observation (31 floats):** 8 IR sensors, robot `x, y, sinθ, cosθ`, current target in the robot frame
  (distance, `sinφ`, `cosφ`), checkpoint flag, and 3 sentinel slots (all zeros in this stage).
- **Action:** left and right wheel speed in `[-1, 1]`, scaled to 6.28 rad/s.
- **Episode:** up to 1500 steps of 64 ms (~96 s).

### Rewards

| Term | Value | When |
|---|---|---|
| Progress | `+10 × (d_prev − d_now)` | every step, toward the current target |
| Time | `−0.005` | every step |
| Wall | `−0.5` | max IR reading > 20% (almost touching) |
| Checkpoint | `+10` | first time the checkpoint is touched |
| Exit | `+25` | exit reached **after** the checkpoint → episode ends (success) |

## How to run

Watch the trained model: open `worlds/stage0_demo.wbt`, or use these `controllerArgs`:
```
"--mode" "eval" "--stage" "0" "--model" "models/stage0_final.zip" "--episodes" "10"
```

Retrain it from scratch (~13 minutes headless):
```
"--mode" "train" "--stage" "0" "--timesteps" "150000" "--run-name" "stage0"
```

## Results

PPO with default hyperparameters, 150 000 steps, about 13 minutes headless on a laptop CPU (~190 steps/s).

| Timesteps | Mean episode reward | Success rate |
|---|---|---|
| 2 048 | −7.7 | 0% |
| 20 480 | +21.6 | 21% |
| 40 960 | +45.3 | 74% |
| 61 440 | +52.5 | 89% |
| 81 920 → 150 000 | ≈ +59 | 100% |

Evaluation in Webots: **5/5 successes**, 0 timeouts, every episode 364 steps (~23 s of simulated
time). The policy is deterministic and the layout fixed, so every episode follows the same path.

## Limitations (what we learned)
- **It memorized one route.** With a fixed layout and absolute `x, y` in the observation, the policy
  only needs "at this position, do this". It would not generalize to another layout.
- **The path is not straight and stays close to the wall.** Nothing in the reward asks for a straight
  path: progress and bonuses are the same for any path, and the time penalty is tiny (a 30-step detour
  costs 0.15 out of ~59). The wall penalty only fires when the robot is practically touching the wall.
  The wheel-speed action also makes "drive straight" hard to express (both wheels must match exactly).
- Training stops improving once success is 100%, so the curved path is never polished.

## What comes next
[Stage 1](stage-1.md) adds a patrolling sentinel. Later stages randomize the layout so the robot has
to **learn** instead of memorize (see the [stage index](README.md)).
