# Stage 3b: never touch a wall

[← All stages](README.md) · [Main README](../../README.md)

| | |
|---|---|
| **Goal** | Reach the checkpoint and the exit without being seen and **without ever touching a wall**, avoiding walls with the lidar |
| **Status** | 🟡 Partial: **98 of 200** episodes won in Webots (49%) |
| **Watch it** | [`worlds/stage3b_demo.wbt`](../../worlds/stage3b_demo.wbt) |
| **Model** | `models/stage3b_best.zip`, trained **from scratch** in the [Python simulator](../python-simulator.md) |

Same room, sentinels and lidar as [stage 3](stage-3.md). Only the rewards of the walls change.

## Why stage 3 had to change
Stage 3 charged a little for every step near a wall. Added up over an episode this cost more than being detected: in 60
episodes of `stage3_init`, reaching the exit scored **-37** on average and being detected early scored **-22**. Giving up
was worth more than winning.

## Rewards
| Event | Stage 3 | Stage 3b |
|---|---|---|
| Touch a wall | -0.1 per step | **-25 and the episode ends**, like being detected |
| Wall closer than 15 cm in front | up to -0.15 per step | up to **-0.05** per step (only a hint) |

The rest is the same: +10 per metre towards the target, +10 checkpoint, +25 exit, -25 detected, up to -0.1 per step near a
sentinel's view, -0.005 per step. "Touching" means a gap of less than 5 mm.

## Results
200 new episodes, not used to train or to choose the model:

| Model | Simulator | Won | Seen | Touched a wall | Time out |
|---|---|---|---|---|---|
| **Stage 3b** | **Webots** | **98** | 89 | 13 | 0 |
| **Stage 3b** | Python | 93 | 91 | 16 | 0 |
| `stage3_init` (before lidar training) | Python | 0 | 0 | 200 | 0 |
| `stage3_lidar_final` | Python | 1 | 96 | 103 | 0 |

The old models were trained when touching a wall was allowed, so this rule is hard on them.

![First 20 test episodes in Webots](img/stage3b_webots.png)

The first 20 episodes, not chosen: 6 were won, fewer than the 49% of the whole test.

- **Walls are mostly solved:** 13 of 200 episodes end at a wall, most of them at the corner of the first wall.
- **Sentinels are now the problem.** It is seen at the first wall by the vertical sentinel (41) and after the checkpoint by
  the middle one (48). The top sentinel never saw it.

## Why it stands still
It spends 7.5 of every 37.5 seconds almost still, in two different places. To find the cause, the robot was put back where
it had stopped, with the sentinels in the same positions, and then a little further from the wall. Did it start moving
within 3 seconds?

| Where it stopped | Same place | 4 cm further from the wall | 8 cm further |
|---|---|---|---|
| Behind the first wall (192 stops) | 5% | 9% | 10% |
| Near the exit (43 stops) | 16% | 49% | 60% |

- **Behind the first wall it waits for the sentinel.** The wall matters little there; with the sentinels in other
  positions it starts in 58% of the cases. This waiting is useful.
- **Near the exit it is afraid of the wall**, about 10 cm away, even when the path is free. This is a defect.

**Tried and discarded:** no penalty for a wall in front, -0.02 per step instead of -0.005, and a discount of 0.997 instead
of 0.99, continuing from this model. After 1.7 million steps it won 30-47% of the training episodes without a clear rise,
so it was stopped. It was not measured on the 200 test episodes.

## Training
2 million steps from scratch (22 minutes), then the same robot for 1.7 million more without the exploration bonus. It won
no episodes until 1.4 million steps. The last versions were not better than the one at 2.8 million, which was chosen on 60
separate episodes.
```
python tools/run_python.py --mode train --stage 3b --timesteps 2000000 --envs 8 --ent-coef 0.005 --run-name stage3b
python tools/run_python.py --mode train --stage 3b --model models/stage3b_final.zip --timesteps 3000000 --envs 8 --ent-coef 0 --checkpoint-every 200000 --run-name stage3b_part2
python tools/run_python.py --mode eval --stage 3b --model models/stage3b_best.zip --noise-scale 1 --episodes 50 --eval-seeds 81000 82000 83000 84000
```
The second run was stopped by hand.

## Limitations
- One training run (one seed): another run can give a different number.
- The room is always the same, so this does **not** show that the robot can solve new rooms. That is the goal of the
  [next steps](../next-steps.md).
