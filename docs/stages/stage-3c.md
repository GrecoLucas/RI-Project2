# Stage 3c: sensors only, and keep away from the walls

[← All stages](README.md) · [Main README](../../README.md)

| | |
|---|---|
| **Goal** | Reach the checkpoint and the exit **without any privileged information**, keeping away from the walls |
| **Status** | ✅ **100 of 100** new episodes won in the Python simulator and **20 of 20** in Webots, no wall touched |
| **Watch it** | [`worlds/stage3c_demo.wbt`](../../worlds/stage3c_demo.wbt) in Webots, or `python tools/watch_python.py --stage 3c --model models/stage3c_final.zip` |
| **Model** | `models/stage3c_final.zip`, trained **from scratch** for 200 000 steps (about 3 minutes) |

Same room as [stage 3b](stage-3b.md), and touching a wall still ends the episode. Two things change: the robot only gets
what it could measure itself, and getting closer to a wall costs points. **No sentinels** in this stage: they come back
later, tracked with a Kalman filter (see the [next steps](../next-steps.md)).

## What the robot receives (39 numbers)
| Input | Numbers | Where it would come from on a real robot |
|---|---|---|
| Lidar, 24 rays up to 1 m | 24 | lidar |
| Infrared sensors | 8 | e-puck proximity sensors |
| Distance and direction of the checkpoint | 3 | a signal from the checkpoint (no noise) |
| Distance and direction of the exit | 3 | a signal from the exit (no noise) |
| Checkpoint already reached | 1 | noticed when it gets there |

Gone: the robot's own position and heading in the room, and the exact position of every sentinel, including the hidden
ones. The function that builds this observation (`build_sensor_observation` in
[`logic.py`](../../controllers/sentinel_agent/logic.py)) does not even receive them.

## Rewards
| Event | Stage 3b | Stage 3c |
|---|---|---|
| **Getting closer to a wall** (under 15 cm, any direction) | – | up to **−5 in total**, more when closer |
| **Moving away from the wall** | – | gives those points back |
| Wall closer than 15 cm in front | up to −0.05 per step | removed (replaced by the line above) |
| Progress towards the target | +10 per metre, along a path 5 cm from the walls | +10 per metre, along a path **15 cm** from the walls |

The rest is the same: touching a wall −25 and the episode ends, checkpoint +10, exit +25, −0.005 per step.

- **Why a change and not a cost per step.** In stage 3 a cost per step near a wall added up to more than being detected,
  so giving up was worth more than winning. Here the loss is bounded, and going back and forth adds up to zero.
- **Why the path moved.** The progress reward follows the shortest path around the walls. At 5 cm from the walls it
  passed 1 cm from touching: the robot stopped at the corner of the first wall until the time ran out. At 15 cm, following
  the progress reward never costs wall points.
- **Nothing specific to this room.** The rules work for any wall in any room.

## Results
100 new episodes (seed 91000), with the same action noise as in training:

| Won | Touched a wall | Time out | Closest gap to a wall | Time within 15 cm of a wall | Duration |
|---|---|---|---|---|---|
| **100** | 0 | 0 | 9.2 cm | 3.4% | 23.4 s |

**Webots:** the same model won the first 20 of those episodes (same seed) too, in 23.4 s on average, without touching a wall.

![100 new episodes](img/stage3c_trajectories.png)

![One episode](img/stage3c_run.gif)

During training (8 rooms in parallel):

| Steps | Won | Touched a wall | Reached the checkpoint |
|---|---|---|---|
| 0–25 k | 0% | 0% | 6% |
| 25–50 k | 0% | 0% | 100% |
| 50–75 k | 73% | 0% | 100% |
| 100–125 k | 98% | 0% | 98% |
| 175–200 k | 100% | 0% | 100% |

## How to run
```
python tools/run_python.py --mode train --stage 3c --timesteps 200000 --envs 8 --ent-coef 0.005 --checkpoint-every 50000 --run-name stage3c
python tools/run_python.py --mode eval --stage 3c --model models/stage3c_final.zip --noise-scale 1 --episodes 100 --eval-seeds 91000
python tools/watch_python.py --stage 3c --model models/stage3c_final.zip
```

## Limitations
- **One room, one start point, no sentinels.** The 100 episodes differ only by the action noise, so the robot may have
  memorized this route. This does **not** show that it keeps away from walls in a new room; that is the job of the random
  maps in the [next steps](../next-steps.md).
- Confirmed in Webots on 20 episodes only.
- One training run (one seed).
- The checkpoint and exit signals are exact, as decided: no noise anywhere except the infrared noise of the e-puck model.
