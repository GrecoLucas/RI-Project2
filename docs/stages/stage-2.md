# Stage 2: Obstacles and three sentinels

[← Stage 1](stage-1.md) · [All stages](README.md)

| | |
|---|---|
| **Status** | 🟡 Partial: environment complete and tested; trained robot succeeds in 42% of episodes |
| **Contract goal** | Main goals: *evade moving sentinels* with a *dynamic sentinel system* (several sentinels), in a more complex environment (obstacles) |
| **Preset** | `--stage 2` |
| **Model** | [`models/stage2_final.zip`](../../models/stage2_final.zip), warm-up step [`models/stage2e_final.zip`](../../models/stage2e_final.zip) (both versioned) |
| **Watch it** | [`worlds/stage2_demo.wbt`](../../worlds/stage2_demo.wbt) (after training), [`worlds/stage2_before_demo.wbt`](../../worlds/stage2_before_demo.wbt) (same room, stage-1 model), [`worlds/stage2_warmup_demo.wbt`](../../worlds/stage2_warmup_demo.wbt) (1 sentinel, warm-up model) |

## Goal
Same task as before (checkpoint, then exit, same spawn/checkpoint/exit), but the room is now more
complex, as suggested by the professor:
- **three obstacles** that block the robot *and* the sentinels' view, and
- **three sentinels**, each on its own fixed patrol, each starting at a random point of its route.

The robot can now **hide behind obstacles**: a sentinel only detects the robot if the robot is inside
its vision cone **and** no obstacle is in between (line of sight).

## What changed compared with Stage 1

```
 y ^
   |  +-----------------------------------------+
   |  |   S2 <==============> S2       ( EXIT )   |  S2: top patrol, y = 0.8, x -0.6 .. 0.3
   |  |  ####          ===========                |  #### block (-0.5, 0.35)   === wall (0.35, 0.45)
   |  |  ####                                     |
   |  |        S0 <=========================> S0  |  S0: stage-1 patrol, y = 0.1, x -0.3 .. 0.9
   |  |                      S1                   |
   |  |                  ||  ^                    |  S1: vertical patrol, x = 0.25, y -0.9 .. -0.15
   |  |                  ||  |      ( CHECKPOINT )|  || wall from the bottom edge (0, -0.75)
   |  | [e-puck]         ||  v                    |
   |  +------------------||-----------------------+
   +-------------------------------------------------> x
```

1. **Obstacles** (`ArenaConfig.obstacles`, axis-aligned boxes, 10 cm high). The supervisor creates them
   as static Webots `Solid`s with a bounding box, so the e-puck physically collides with them and its
   IR sensors see them (touching them gives the usual wall penalty).
   - The wall at `(0, -0.75)` touches the bottom edge of the room and **blocks the route the robot
     memorized in Stages 0 and 1** (along the bottom). The robot has to find a new path.
2. **Line of sight.** Detection and the danger zone now use `can_see()`: vision cone **and** no
   obstacle crossing the segment sentinel → robot (`logic.segment_hits_box`, slab test).
3. **Three sentinels** with fixed routes and random start phases (`STAGE2_ROUTES` in `config.py`).
   S0 is the Stage 1 patrol; S1 patrols across the way to the checkpoint; S2 patrols the top, left of the exit.
4. **Progress measured along the path around the obstacles** (`RewardConfig.path_progress`,
   `logic.PathDistance`). The progress reward used the straight-line distance to the target; with the
   wall in the way, going around it first *increases* that distance, so the robot learned to park in
   front of the wall until the time ran out (see the results). The distance to the target is now the
   shortest path around the obstacles (Dijkstra on a 2 cm grid, obstacles inflated by the robot radius),
   computed once when the environment starts.
5. Observation (31 values) and the other rewards (including the danger zone) are **unchanged**, so
   the robot continues from the Stage 1 model. The observation already had 3 sentinel slots.
6. Stages 0 and 1 have no obstacles, so their models and results are unchanged.

## How to run

Watch the trained model: open `worlds/stage2_demo.wbt`, or use these `controllerArgs`:
```
"--mode" "eval" "--stage" "2" "--model" "models/stage2_final.zip" "--episodes" "10" "--stochastic"
```
`--stochastic` samples the actions from the policy (see the results for why).

Train it in two steps (curriculum inside the stage, ~20 + ~25 minutes headless). This is exactly how
`models/stage2_final.zip` was made (it is a copy of `models/stage2g_final.zip`):
1. Obstacles with **only the middle sentinel** (`--sentinels 1`), continuing from Stage 1:
   ```
   "--mode" "train" "--stage" "2" "--sentinels" "1" "--timesteps" "300000" "--ent-coef" "0.01" "--model" "models/stage1_final.zip" "--run-name" "stage2e"
   ```
2. All **three sentinels**, continuing from step 1:
   ```
   "--mode" "train" "--stage" "2" "--timesteps" "400000" "--ent-coef" "0.005" "--model" "models/stage2e_final.zip" "--run-name" "stage2g"
   ```

Reproducible headless evaluation (same seed → same sentinel start points for every model):
```
"--mode" "eval" "--stage" "2" "--model" "models/stage2_final.zip" "--episodes" "50" "--fast" "--stochastic" "--seed" "1000" "--quit" "--log-file" "logs/eval_stage2.log"
```

## Results

All models were evaluated on the **same 50 episodes** (`--seed 1000`: same sentinel start points).
"Det." = deterministic policy (always the mean action), "Stoch." = sampled actions (`--stochastic`).

| Model | How it was trained | Policy | Success | Detected | Timeout |
|---|---|---|---|---|---|
| Stage 1 model (baseline) | no obstacles, 1 sentinel | det. | 0% | 0% | **100%** (stuck at the wall) |
| Stage 1 model (baseline) | | stoch. | 34% | 28% | 38% (stuck at the wall) |
| a / b | from Stage 1, 500k steps, straight-line progress | – | 0% in training | – | – (learned to park in front of the wall) |
| c | from Stage 1, 500k, path progress, `ent_coef 0.01` | det. | 22% | 72% | 6% |
| d | same, `ent_coef 0.03` | det. | 16% | 52% | 32% |
| e | from Stage 1, 300k, path progress, **1 sentinel only** | stoch. | 30% | 70% | 0% |
| **g → `stage2_final.zip`** | **from e**, 400k, 3 sentinels, `ent_coef 0.005` | det. | 8% | 28% | 64% |
| **g → `stage2_final.zip`** | | **stoch.** | **42%** | 58% | 0% |

(With only the middle sentinel, model e reached ~75–80% success in training.)

What we observed:
- **The obstacles really change the task.** The Stage 1 robot drives straight into the new wall: with
  the deterministic policy it stays there (100% timeouts); with sampled actions it sometimes slides up
  along the wall and gets past it (34% success), but still gets stuck in 38% of the episodes.
- **Fair comparison (same stochastic policy, same episodes):** 34% → 42% success and 38% → 0%
  timeouts with 3 sentinels. With 1 sentinel the success rate is the same (70% → 70%), but the trained
  robot never gets stuck and is much faster (~380 vs ~650 steps); it is caught instead of stuck.
- **Straight-line progress reward → the robot gives up.** With the wall in the way, going around it
  first costs reward and passes near the sentinels, while waiting in front of the wall costs almost
  nothing. Measuring progress along the path around the obstacles fixed this.
- **Curriculum inside the stage helps.** Learning the new path with one sentinel first (e), then adding
  the other two (g), beats training with three sentinels straight away (c, d).
- **The deterministic policy gets stuck; the stochastic one does not.** The deterministic policy times
  out in 64% of the episodes, the same policy with sampled actions in 0%. The small action noise frees
  the robot when it hesitates near a wall or a sentinel. PPO learns a stochastic policy, so we evaluate
  and demo it that way.
- **It adapts to the sentinels.** Successful episodes last 378 to 733 steps (Stage 1: always ~380), so
  the robot changes its route or waits depending on where the sentinels are. Most detections happen
  early (130–190 steps), while going around the bottom wall, where the vertical sentinel patrols.
- **Still far from solved:** 58% detections. More training, a larger detection penalty, an egocentric
  observation (next stage) and a better-tuned layout are the obvious next steps.

### Trajectories (before vs after)

Every episode (20 per panel, same seed, stochastic policy), recorded with `--trajectory-file` and
drawn with [`tools/plot_trajectories.py`](../../tools/plot_trajectories.py). **Before** = Stage 1 model,
**after** = model trained on Stage 2, in exactly the same conditions. Green = success, red = detected
(✖ = where; the cones show the sentinels at that moment), grey = timeout.

**Obstacles + 1 sentinel**: 14/20 → 14/20 success. Before: straight into the wall, slides up along it,
stuck in 6/20, slow. After: a smooth curve over the wall from the start, never stuck, fast; caught in
6/20 after the checkpoint when it drifts towards the middle sentinel.

| Before (Stage 1 model) | After (warm-up model `stage2e_final.zip`, `--sentinels 1`) |
|---|---|
| ![before](img/stage2_base_1sentinel_trajectories.png) | ![after](img/stage2_1sentinel_trajectories.png) |

**Obstacles + 3 sentinels** (`worlds/stage2_demo.wbt`): 5/20 → 10/20 success, 8/20 → 0/20 timeouts.
**All remaining detections happen at the same place**: right after going around the bottom wall, where
the vertical sentinel patrols. Once past it, the robot always reaches the exit. In some successful
episodes it waits behind the wall (hidden by the line of sight) before going (e.g. 654 and 724 steps).

| Before (Stage 1 model) | After (`stage2_final.zip`) |
|---|---|
| ![before](img/stage2_base_3sentinels_trajectories.png) | ![after](img/stage2_trajectories.png) |

## Limitations
- **Still a fixed layout.** Spawn, checkpoint, exit, obstacles and routes never move, so the robot can
  still memorize a route; it only has to adapt to the sentinels' timing.
- The robot always knows where all the sentinels are, even when they are hidden behind an obstacle
  (the observation ignores line of sight; only detection uses it).
- The red vision cones drawn on the floor are not cut by the obstacles (only drawn, the detection is correct).
- Obstacles are axis-aligned boxes.

## What comes next

Follow-up completed: [vertical-sentinel curriculum experiment](stage-2-vertical-curriculum.md).
It improved deterministic navigation but degraded stochastic performance; the
original Stage 2 model remains the reference. The report includes 200-episode
evaluations per model/mode, phase diagnostics and the next proposed experiment.
- **Egocentric observation** (Xavier's idea): the robot only knows what its sensors see (no absolute
  position; a sentinel is only observed when in view). It should learn *reactions* to sentinels
  instead of a memorized sequence of actions.
- **Random layout**: random spawn, checkpoint, exit and obstacles, so the robot has to generalize.
