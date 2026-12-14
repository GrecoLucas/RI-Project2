# Python simulator

[← Next steps](next-steps.md) · [Main README](../README.md)

Step 1 of the [next steps](next-steps.md): train in Python, and use Webots to watch and to confirm.

## How to use it
Webots is not needed. The arguments are the same as those of the Webots controller.
```
python tools/run_python.py --mode train --stage 0 --timesteps 300000 --envs 8 --run-name my_run
python tools/run_python.py --mode eval --stage 0 --model models/my_run_final.zip --noise-scale 1 --episodes 50
```
`--envs 8` trains in 8 rooms at the same time. The models are normal `.zip` files and also run in Webots.

## Watch it
A window shows the room, the robot, its lidar and what the sentinels see, live and without Webots:
```
python tools/watch_python.py --stage 3
python tools/watch_python.py --stage 3 --model models/stage3_init.zip
```
Without a model **you drive with the arrow keys**: the fastest way to check the walls and to feel if a map is too easy.
`M` switches between you and the model, `N` starts a new episode, `SPACE` pauses, `+` / `-` change the speed. The robot
turns orange while it touches a wall. `--save logs/run.gif` saves a video instead. The picture is drawn from the same
numbers that the simulator uses for training.

## How it works
[`pysim.py`](../controllers/sentinel_agent/pysim.py) answers the same calls as the Webots supervisor, so
[`env.py`](../controllers/sentinel_agent/env.py) does not know which simulator it is using. The observation, action,
sentinels, detection and reward are **the same code** in both. Only three things are simulated:

| Part | Model |
|---|---|
| Wheels | Differential drive, no slip |
| Walls | The body is a disc that slides along walls. Pushing a wall **head-on with both wheels pins the robot**: it cannot turn until it reverses one wheel |
| IR sensors | The response table of the Webots e-puck, with its noise; dark obstacles reflect less than the arena walls |

## Does it behave like Webots?
**The same trained models, 200 new episodes each** (same sentinel starts, stage 3):

| Model | Success in Python | Success in Webots | Episodes with the same success or failure |
|---|---|---|---|
| `stage3_init` | 99 | 106 | 173 (87%) |
| `stage3_lidar_50000_steps` | 80 | 81 | 191 (96%) |
| `stage3_lidar_final` | 20 | 19 | 195 (98%) |

![The same commands in both simulators](stages/results/python-simulator/paths.png)

**The same wheel commands** (median error after 6 s): 0.2 cm after 27 cm of random driving, and 0.4 cm after 39 cm with
the commands of a trained robot, which often touches walls. In 1 of 10 of those trained-robot trials the error is above
2 cm.

**Trained only in Python, tested in Webots:** a stage-0 robot (fixed room, no sentinel), trained from scratch for 300k
steps in under 4 minutes, succeeded in **100 of 100** episodes in Webots.

## Speed
Training steps per second on the same computer (12 threads), stage 3:

| Webots | Python, 1 room | Python, 8 rooms |
|---|---|---|
| 373 | 791 | **1629 (4.4 times faster)** |

With 8 rooms, part of the time goes to the PPO updates and to the communication between processes, so more rooms help
less and less.

## What we found in Webots
- **The e-puck stalls while turning in our old worlds.** They use a physics step of 32 ms, which is too coarse: in a test
  of driving and turning without walls, 38% of the turning steps were wrong by more than 20%. With 8 ms it was 3%. The
  Python simulator copies Webots at 8 ms.
- **New worlds should use `basicTimeStep 8`.** The old worlds keep 32 ms, so the results of stages 0–3 do not change.
- **A robot that pushes a wall head-on cannot turn away.** This explains part of the "stuck against the wall" behaviour
  in the videos.

## Limitations
- The robot has no inertia and never tilts. In Webots it sometimes wobbles after a sudden change of speed.
- Turning free from a wall at a very small angle (about 3°) can be easier than in Webots.
- It was compared in the stage-0 and stage-3 rooms. Compare again when new kinds of walls are added.

## Repeat the comparison
Needs `webots` on the `PATH`.
```
python tools/compare_simulators.py motion
python tools/compare_simulators.py success
python tools/compare_simulators.py paths
```
Data: [`results/python-simulator/`](stages/results/python-simulator/). Tests: `tests/test_pysim.py` and
`tests/test_watch_python.py`.
