# Project stages

The project grows **incrementally**. Each stage adds one difficulty on top of the previous one and is
kept **frozen**: its preset (`--stage N`), its trained model and its demo world stay in the repository,
so every stage can still be trained, evaluated and watched later.

Legend: ✅ done · 🟡 partial (trained, goal only partly reached) · 🚧 in progress · ⬜ planned

| Stage | Title | Status | Summary |
|---|---|---|---|
| [0](stage-0.md) | Fixed layout, no sentinel | ✅ | Learn checkpoint → exit on one fixed layout (intermediate goal 1). |
| [1](stage-1.md) | Fixed patrol sentinel | 🟡 partial | One sentinel on a fixed back-and-forth route crossing the path, starting at a random point each episode (intermediate goal 2). |
| 2 | Random layout | ⬜ | Random spawn, checkpoint and exit, so the robot **learns** to navigate instead of memorizing a route. Probably needs the fast 2D training simulator. |
| 3 | More sentinels | ⬜ | Several patrolling sentinels. |
| 4 | Walls | ⬜ | Random interior walls; sentinels cannot see through them (line of sight). |
| 5 | More checkpoints and exits | ⬜ | Several checkpoints and different exit points. |
| 6 | Chasing sentinels | ⬜ | Sentinels that follow the robot (scripted, then learned). |
| 7 | Multiple robots | ⬜ | Several robots working together (professor's suggestion). |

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
