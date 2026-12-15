# Next steps

[← Main README](../README.md) · [Project stages](stages/README.md)

> ## The goal: solve GENERAL problems of this kind, not memorize one path
> The robot must learn **how to get through**: avoid walls, find new paths and cope with rooms it has never seen.
> Walls are in different places in every episode. Later, walls also open and close **during** an episode.

Based on the group's discussion, the professor's feedback and the [project contract](../README.md#2-project-contract).

## Where we are
- Every stage so far uses a **fixed room**, and the robot knows its absolute position. It can succeed by memorizing a
  route.
- [Stage 3](stages/stage-3.md) added a virtual lidar, but success fell from 51.5% to 40%. In a fixed room the robot has
  little reason to use it.
- [Stage 3b](stages/stage-3b.md) ends the episode when the robot touches a wall. Trained from scratch in Python, it wins
  49% of the episodes in Webots and rarely touches a wall, but always in the same room.
- Training inside Webots runs at about 300 steps per second, so one long experiment takes hours. The
  [Python simulator](python-simulator.md) solves this.

## The plan

| Step | What | Why |
|---|---|---|
| **1** ✅ | [Simulator in Python](python-simulator.md) | Train much faster |
| **2** | Random map generator | No route to memorize |
| **3** | Train with the lidar, walls first, harder little by little | Learn to find a way around |

### Step 1: simulator in Python ✅
**Done: see [Python simulator](python-simulator.md).**

Train in Python, as the professor recommended. Use Webots only to **watch** the robot and to **confirm** the final result.

- **Built:** wheel movement, collisions with walls and the 8 IR sensors.
- **Reused, already in pure Python:** lidar, wall contact, sentinel vision, path distance, observation and reward
  ([`logic.py`](../controllers/sentinel_agent/logic.py)), sentinel movement
  ([`sentinels.py`](../controllers/sentinel_agent/sentinels.py)) and the stage settings
  ([`config.py`](../controllers/sentinel_agent/config.py)).
- The observation, the action and the reward must be the same as in Webots, so one model runs in both.

**Done when:**
- [x] The same wheel commands give nearly the same path in Python and in Webots, also when the robot hits a wall
  (median error 0.2–0.4 cm after 6 s).
- [x] The same model has a similar success rate in both (99 / 106, 80 / 81 and 20 / 19 successes in 200 episodes).
- [x] The speed is measured and compared with Webots: 1629 against 373 steps per second (4.4 times faster).

### Step 2: random map generator
- A new spawn, checkpoint, exit and set of walls in every episode. The same seed always gives the same map.
- Every map can be solved: there is a path wide enough for the robot.
- **A wall always blocks the straight line** to the checkpoint or to the exit (except in level 0 below). Random walls
  alone are not enough: many end up against the border or far from the path, and the map is then trivial.
- Training, validation and test maps use different seeds.

**Done when:**
- [ ] A scripted driver that knows the map solves at least 95% of the maps.
- [ ] A driver that only goes straight to the target fails in most of them. If it succeeds, the maps are too easy.

### Step 3: train with the lidar, harder little by little
Trained **from scratch** and **without the absolute position**. Walls only at first; sentinels come last.

| Level | Maps | Project stage |
|---|---|---|
| 0 | Empty room, random spawn, checkpoint and exit | 4 |
| 1 | One wall in the way | 4 |
| 2 | Several walls | 4 |
| 3 | Corridors and rooms with doorways | 4 |
| 4 | Walls that open and close during the episode | 5 |
| 5 | Sentinels in different positions and on different routes | 5 |

**Sentinels come back with a Kalman filter**, not with their exact positions. The robot finds what moves in the lidar
(correcting for its own motion with the wheel encoders), and one Kalman filter per sentinel estimates its position and
velocity, and keeps predicting for a while when it is hidden. The robot gets these estimates and their uncertainty. The
direction of motion tells where a moving sentinel looks; while it stops and turns the filter cannot know, and the
uncertainty must show it. This needs more lidar rays: with 24, a sentinel further than 27 cm can fit between two rays.

- Move to the next level only after passing the current one on maps never seen in training. Proposed target: **80%
  success** (the group can change it).
- Start with short trainings, and stop when the validation result stops improving.
- Use the rule of Stage 3b: **touching a wall ends the episode**. Small penalties in every step add up, and made giving up
  worth more than winning.

**Done when:**
- [ ] Each level reaches the target on 200 maps never seen in training.

## How we know it learned and did not memorize
For every level:
1. Test on **200 maps never used** in training or validation.
2. Compare with the **driver that only goes straight**, and with the **same training without the lidar**.
3. Report success, detections, timeouts and the **time spent touching walls**.
4. Make charts and look at the failures: understand **why** it fails before training more.
5. Confirm the final model in Webots.

## After these steps
- **SLAM** with the lidar, so the robot estimates its own position and map.
- Several checkpoints and different exits.
- Sentinels that follow the robot.
- Several robots working together (professor's suggestion).

SLAM was first planned for right after the lidar. It now comes later, because it needs fast training and varied maps to
be useful and to be tested.
