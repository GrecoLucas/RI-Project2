# Stage 1: Fixed patrol sentinel

[← Stage 0](stage-0.md) · [All stages](README.md)

| | |
|---|---|
| **Status** | 🟡 Partial: trained (84% success), but the robot does not learn to wait for the sentinel yet |
| **Contract goal** | Intermediate goal 2: *add a sentinel with a pre-planned, consistent itinerary, so the robot must evade it when searching for the exit* |
| **Preset** | `--stage 1` |
| **Model** | [`models/stage1_final.zip`](../../models/stage1_final.zip) (versioned in the repository) |
| **Watch it** | open [`worlds/stage1_demo.wbt`](../../worlds/stage1_demo.wbt) in Webots |

## Goal
Same task as [Stage 0](stage-0.md) (checkpoint, then exit, same fixed layout), but now **one
sentinel patrols the room**. If the robot enters the sentinel's vision cone, it is detected and the
episode ends with a penalty. The robot has to learn to **wait for or go around** the sentinel.

## What changed compared with Stage 0

```
 y ^
   |  +-----------------------------------+
   |  |                         ( EXIT )  |   exit (0.75, 0.75)
   |  |                                   |
   |  |      S <====================> S   |   sentinel patrol: y = 0.1, from x = -0.3 to x = 0.9
   |  |                                   |   (back and forth, 0.08 m/s, ~30 s per lap)
   |  |                    ( CHECKPOINT ) |   checkpoint (0.6, -0.6)
   |  | [e-puck]                          |   spawn (-0.8, -0.8)
   |  +-----------------------------------+
   +--------------------------------------------> x
```

1. **The patrol crosses the robot's path.** The route runs across the middle of the room, between the
   checkpoint and the exit, so the robot cannot reach the exit without dealing with the sentinel.
2. **The sentinel starts at a random point of its route every episode.** The route itself is fixed and
   predictable, as the contract asks, but the robot cannot memorize *when* the sentinel passes.
   - Why: in a first attempt the sentinel always started at the same point. The Stage 0 route slipped past
     it by timing alone, with 100% success from the very first update, so nothing was learned.
3. **The sentinel sees** up to 40 cm ahead, ±30° (red translucent cone in Webots). Walls do not exist
   yet, so there is no occlusion.
4. **Danger zone (reward shaping).** A wider, longer cone around the sentinel's view (70 cm, ±45°).
   Being inside it, but not yet seen, costs a little every step, more when closer. It warns the robot
   *before* the detection instead of only punishing at the detection.
5. Everything else (layout, observation, action) is **identical to Stage 0**, so Stage 0 models
   still load and the robot can continue from the Stage 0 model.

Extra reward terms in this stage:

| Term | Value | When |
|---|---|---|
| Detected | `−25` | robot inside the sentinel's vision cone (40 cm, ±30°) → episode ends (failure) |
| Danger zone | up to `−0.1` per step | robot inside the wider danger cone (70 cm, ±45°) but not detected; `−0.1 × (1 − distance / 0.70)` |

The robot observes the sentinel's relative position and heading (one of the 3 sentinel slots of the
observation).

## How to run

Watch the trained model: open `worlds/stage1_demo.wbt`, or use these `controllerArgs`:
```
"--mode" "eval" "--stage" "1" "--model" "models/stage1_final.zip" "--episodes" "10"
```

Train it, continuing from Stage 0 (curriculum learning, ~35 minutes headless). This is exactly how
`models/stage1_final.zip` was made (it is a copy of `models/stage1a_final.zip`):
```
"--mode" "train" "--stage" "1" "--timesteps" "400000" "--ent-coef" "0.01" "--model" "models/stage0_final.zip" "--run-name" "stage1a"
```

Reproducible headless evaluation (fast mode, fixed seed so every model faces the same sentinel starts):
```
"--mode" "eval" "--stage" "1" "--model" "models/stage1_final.zip" "--episodes" "50" "--fast" "--seed" "1000" "--quit" "--log-file" "logs/eval_stage1.log"
```

## Results

All models were evaluated on the **same 50 deterministic episodes** (`--seed 1000`, so the sentinel
starts at the same 50 points for every model):

| Model | How it was trained | Success | Detected | Timeout |
|---|---|---|---|---|
| Stage 0 model (baseline) | no sentinel | 78% | 22% | 0% |
| Try 1 | continued from Stage 0, 300k steps, no danger zone, `ent_coef 0` | 78% | 22% | 0% |
| **A → `stage1_final.zip`** | continued from Stage 0, 400k steps, danger zone, `ent_coef 0.01` | **84%** | **16%** | 0% |
| B | from scratch, 500k steps, danger zone, `ent_coef 0.01` | 74% | 16% | 10% |

What we observed:
- **Curriculum helps.** Continuing from the Stage 0 model (A) beats training from scratch (B). B only
  started to reach the exit near the end of training (13% success in the stochastic training rollouts)
  and still times out in 10% of the evaluation episodes.
- **The danger zone and extra exploration help a little.** Without them (try 1) the policy did not
  change at all: 78% → 78%. With them (A): 78% → 84%.
- **The robot does not learn to wait.** A's episodes last 376–383 steps, almost the same as the
  Stage 0 route. It slightly reshapes its route so it dodges the sentinel more often, but it never
  stops to let the sentinel pass.
- **Why, most likely:** the memorized "go fast" route already succeeds ~4 times out of 5, and waiting
  costs time and gives no extra reward until it pays off, so PPO stays near the old policy. The fixed
  layout also makes memorizing easy. Stage 2 (random positions) attacks exactly this.

Ideas not tried yet: longer training from A, a bigger detection penalty, or giving the robot the
sentinel's velocity / time-to-cross explicitly in the observation.

## Limitations
- **Still a fixed layout.** Spawn, checkpoint and exit never move, so the robot can still memorize the
  route; it only has to adapt its *timing* to the sentinel.
- One sentinel, one fixed route, no walls.
- The robot always knows where the sentinel is, even behind it (no line of sight yet).
- The path shape issues from [Stage 0](stage-0.md#limitations-what-we-learned) remain (reward unchanged).

## What comes next
Randomize the spawn, checkpoint and exit so the robot has to **learn** to navigate instead of
memorizing one route (see the [stage index](README.md)).
