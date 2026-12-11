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
| [3](stage-3.md) | Virtual lidar and front-clearance reward | 🟡 partial | Stage-2 room + a 360° virtual lidar (24 rays, 1 m) in the observation + a reward that warns before driving into a wall. Wall contact −64%, but success 51.5% → 40% (it was hiding along the wall from the vertical sentinel); the best stage-2 brain stays the reference. |
| 4 | Egocentric observation | ⬜ | The robot only knows what its sensors see: no absolute position, sentinels only observed when in view (SLAM + Kalman tracking). Learn *reactions* instead of a memorized route. |
| 5 | Random layout | ⬜ | Random spawn, checkpoint, exit and obstacles, so the robot **learns** to navigate instead of memorizing a route. Tested on rooms never seen in training. |
| 6 | More checkpoints and exits | ⬜ | Several checkpoints and different exit points. |
| 7 | Chasing sentinels | ⬜ | Sentinels that follow the robot (scripted, then learned). |
| 8 | Multiple robots | ⬜ | Several robots working together (professor's suggestion). |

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
