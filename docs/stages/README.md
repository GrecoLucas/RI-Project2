# Project stages

The project grows **incrementally**. Each stage adds one difficulty on top of the previous one and is
kept **frozen**: its preset (`--stage N`), its trained model and its demo world stay in the repository,
so every stage can still be trained, evaluated and watched later.

Legend: ✅ done · 🟡 partial (trained, goal only partly reached) · 🚧 in progress · ⬜ planned

| Stage | Title | Status | Summary |
|---|---|---|---|
| [0](stage-0.md) | Fixed layout, no sentinel | ✅ | Learn checkpoint → exit on one fixed layout (intermediate goal 1). |
| [1](stage-1.md) | Fixed patrol sentinel | 🟡 partial | One sentinel on a fixed back-and-forth route crossing the path, starting at a random point each episode (intermediate goal 2). |
| [2](stage-2.md) | Obstacles and three sentinels | 🟡 partial | Three obstacles that block the robot and the sentinels' view (the robot can hide), three sentinels on fixed patrols with random start points. 42% success (stage-1 model: 34%, stuck at the new wall in 38% of the episodes); the trained robot goes around the wall and never gets stuck. |
| [3](stage-3.md) | Virtual lidar and front-clearance reward | 🟡 partial | Stage-2 room + a 360° virtual lidar (24 rays, 1 m) in the observation + a reward that warns before driving into a wall. Success 51.5% → 40%, and the robot still touches a wall half of the time (54% → 50%); the best stage-2 brain stays the reference. |
| [3b](stage-3b.md) | Never touch a wall | 🟡 partial | Stage-3 room, but touching a wall ends the episode. Trained from scratch in Python: 98 of 200 episodes won in Webots. |
| [3c](stage-3c.md) | Sensors only, keep away from walls | ✅ | Stage-3b room without sentinels; no absolute position, only lidar, infrared and the direction of the goals. Getting closer to a wall costs points. 100 of 100 new episodes won in Python, no wall touched. |
| 4 | Random maps | ⬜ | Trained in the [Python simulator](../python-simulator.md). Random spawn, checkpoint, exit and walls, no absolute position, no sentinels. Tested on maps never seen in training. See the [next steps](../next-steps.md). |
| 5 | Moving walls and sentinels on random maps | ⬜ | Walls that open and close during the episode, then sentinels in different positions. See the [next steps](../next-steps.md). |
| 6 | SLAM and tracking | ⬜ | The robot estimates its position and map from the lidar (SLAM) and tracks the sentinels it has seen (Kalman filter). |
| 7 | More checkpoints and exits | ⬜ | Several checkpoints and different exit points. |
| 8 | Chasing sentinels | ⬜ | Sentinels that follow the robot (scripted, then learned). |
| 9 | Multiple robots | ⬜ | Several robots working together (professor's suggestion). |

## How to add a stage
1. Add it to `STAGES` and `make_stage_config` in
   [`controllers/sentinel_agent/config.py`](../../controllers/sentinel_agent/config.py). Never change an
   existing stage.
2. Train it (usually continuing from the previous stage's model) and save `models/stageN_final.zip`
   (add an `!models/stageN_final.zip` line to `.gitignore`).
3. Add `worlds/stageN_demo.wbt` (copy of the base world with `--mode eval --stage N --model …`).
4. Write `docs/stages/stage-N.md` with the same sections as the existing ones: goal, what changed,
   how to run, results, limitations, what comes next.
5. Add a row here and in the main [README](../../README.md#project-stages).
