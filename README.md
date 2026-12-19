# Dynamic Sentinel Experiment

> **FEUP – Intelligent Robotics · Course Project · Group G_A1_17**

A small differential-drive robot (an **e-puck** in **Webots**) has to cross a room,
**touch a checkpoint** and then **leave through the exit**, without being **detected
by moving sentinels**. The robot learns this behaviour with **reinforcement learning**
(**PPO** from **Stable-Baselines3**), using continuous observations and continuous wheel commands.

This repository holds the **first working version** of the project. It already runs end to end
(Webots world → Gymnasium environment → PPO training/evaluation) and implements the
**intermediate goals** of the contract. It is also structured so that the final and extra-merit
goals can be added without rewriting the core.

> **Goal: solve general problems of this kind, not memorize one path.**
> Done: a [simulator in Python](docs/python-simulator.md) that trains 4.4 times faster than Webots.
> What comes next: random maps, and lidar training that gets harder little by little. See the **[next steps](docs/next-steps.md)**.

## Latest result: the robot avoids the walls

In [Stage 3b](docs/stages/stage-3b.md), **touching a wall ends the episode**, like being seen. The robot was trained from
scratch in Python and then tested in Webots on 200 new episodes: it **won 98 (49%)**, was seen in 89 and touched a wall in
only 13. The room is still always the same one, so this does not yet show that it can solve new rooms.

![First 20 test episodes in Webots](docs/stages/img/stage3b_webots.png)

- **Watch it in Webots:** open `worlds/stage3b_demo.wbt`.
- **Try the room yourself, without Webots:** `python tools/watch_python.py --stage 3b`, and drive with the arrow keys.

---

## Sentinel turns

[Stage 3: virtual lidar](docs/stages/stage-3.md): a 360° lidar (24 rays, 1 m) and a reward that warns before driving into a wall did not improve the robot: success fell from 51.5% to 40% on 200 matched episodes, and it still touches a wall half of the time (54% → 50%). An earlier version of this text reported 64% less wall contact; that came from the IR flag, which misses about 92% of the real contact. The best stage-2 brain remains the reference. Open `worlds/stage3_demo.wbt` to see the lidar rays.

[Scripted waiting diagnostic](docs/stages/wait-probe.md): adding an explicit protected-wait rule improved success from 46.5% to 75% over 200 fresh matched episodes per arm. This is a hybrid controller, not learned waiting. Inspect it in `worlds/stage2_wait_probe_demo.wbt`.

[Calibrated wall-penalty experiment](docs/stages/wall-penalty-experiment.md): the new penalty reduced median wall-strip time from 12.6 to 2.9 seconds, but success fell to 34.5% versus 45% for the existing adapted reference (200 fresh matched episodes each; equally trained control: 40%). The existing model remains the reference; the calibrated penalty is optional.

[Wheel-command diagnosis](docs/stages/wheel-diagnosis.md): replaying all 128 diagnostic episodes with motor commands and robot heading shows strong forward commands during 97.7% of the adapted policy's slow movement beside the wall. No stop commands occurred before the checkpoint; the current IR wall-penalty threshold activates in only 0.72% of samples in that strip.

[Behavioral diagnosis](docs/stages/gradual-diagnosis.md): 40 fresh matched episodes per model gave 47.5% success for the adapted policy versus 30% for the original. Trajectories and a controlled S1 phase sweep suggest a delayed passage beside the wall; reliable phase-dependent waiting is not established.

[Training with gradual patrols](docs/stages/gradual-training.md): the selected checkpoint achieved **50% success versus 31%** for the original on 200 fresh matched episodes each. Open `worlds/stage2_gradual_demo.wbt` to watch the adapted policy.

[Patrol comparison](docs/stages/patrol-comparison.md): the same policy scored 41% with instantaneous turns and 34% with gradual turns over 200 matched episodes per patrol; 48 detections occurred during rotation.

Sentinels now brake over the last **12 cm** before a waypoint, stop for
**0.3 seconds**, turn in place at **60 degrees/second** (3 seconds for a U-turn),
then accelerate over the next 12 cm. The vision cone rotates with the sentinel,
so detection and the danger zone follow its actual heading throughout the turn.
For short segments the speed profile automatically reduces the peak speed.

Tune `SentinelConfig.slowdown_distance`, `stop_duration` and `turn_speed` in
`controllers/sentinel_agent/config.py` (`turn_speed` is in radians/second).
Set `slowdown_distance=0` to reproduce the original constant-speed patrol with
instantaneous heading changes. Random start phases still select a distance along
the route, starting in motion rather than sampling pauses or turns.

**Historical evaluation results below used the original instantaneous turns.**
The current demos and new runs use gradual turns, including stages 1 and 2;
existing model files still load but their previous success rates cannot be assumed
under this changed patrol timing and moving vision cone. Reproduce historical
experiments with `slowdown_distance=0`.

## Project stages

[Local encounter practice](docs/stages/encounter-experiment.md): 60% local starts during training; full-task holdout success was 38% versus 39% for the original. The original remains the reference.

[Periodic checkpoint experiment](docs/stages/checkpoint-experiment.md): selected an intermediate checkpoint; fresh holdout success was 45% versus 44.5% for the original, an inconclusive difference.

Noise-scale validation and holdout: [experiment protocol and results](docs/stages/noise-experiment.md).

Latest experiment: [vertical-sentinel curriculum](docs/stages/stage-2-vertical-curriculum.md),
evaluated over 200 episodes per model/policy mode. Deterministic success improved
from 13% to 26.5%, but stochastic success fell from 45% to 1%. The original model
remains the reference; the candidate and reproducible evaluation tools are preserved separately.

The project grows **incrementally**, one difficulty at a time. Every stage stays in the repository with
its preset (`--stage N`), its trained model and a demo world, so each step can be re-run and watched.
Details, commands and results of each stage are in its own document; see the [stage index](docs/stages/README.md).

| Stage | Title | Status | Summary | Watch |
|---|---|---|---|---|
| [0](docs/stages/stage-0.md) | Fixed layout, no sentinel | ✅ | Checkpoint → exit on one fixed layout. 100% success (memorized route). | `worlds/stage0_demo.wbt` |
| [1](docs/stages/stage-1.md) | Fixed patrol sentinel | 🟡 partial | One sentinel patrols across the robot's path, starting at a random point each episode. 84% success (stage-0 model: 78%); the robot dodges more often but does not yet learn to wait. | `worlds/stage1_demo.wbt` |
| [2](docs/stages/stage-2.md) | Obstacles and three sentinels | 🟡 partial | Three obstacles that block the robot and the sentinels' view, three patrolling sentinels. 42% success (stage-1 model: 34%, stuck at the new wall in 38% of the episodes); the trained robot goes around the wall and never gets stuck. | `worlds/stage2_demo.wbt` |
| [3](docs/stages/stage-3.md) | Virtual lidar and front-clearance reward | 🟡 partial | Stage-2 room + a 360° virtual lidar (24 rays, 1 m) in the observation + a reward that warns before driving into a wall. Success 51.5% → 40%, and the robot still touches a wall half of the time (54% → 50%); the best stage-2 brain stays the reference. | `worlds/stage3_demo.wbt` (rays drawn) |
| [3b](docs/stages/stage-3b.md) | Never touch a wall | 🟡 partial | Stage-3 room, but touching a wall ends the episode. Trained from scratch in Python: 98 of 200 episodes won in Webots, 13 ended at a wall and 89 seen by a sentinel. | `worlds/stage3b_demo.wbt` (rays drawn) |
| [3c](docs/stages/stage-3c.md) | Sensors only, keep away from walls | ✅ | Stage-3b room without sentinels and without privileged information. Getting closer to a wall costs points. 100 of 100 new episodes won in Python, no wall touched. | `python tools/watch_python.py --stage 3c --model models/stage3c_final.zip` |
| 4 | Hand-made maps | 🟡 rooms ready | Stage-3c rules on 10 hand-made rooms, chosen with `--map 00`…`09` (00 = the stage 2-3c room, 01 = drawn by us, 02-09 in the same style). Rooms are defined in `MAPS` in `config.py`; every passage leaves room for sentinels later. Not trained yet. Pictures: `maps/candidates/overview.png`. | `python tools/watch_python.py --stage 4 --map 01`, `worlds/stage4_map01.wbt` |
| 5+ | Moving walls, sentinels, SLAM, … | ⬜ | Planned; see the [next steps](docs/next-steps.md). | |

### Worlds, models and how they were trained

Two separate things decide what you see in Webots:
- the **room** (the stage): which obstacles and sentinels exist. Spawn, checkpoint and exit never move;
- the **brain** (the model): the trained `.zip` file that decides how the robot moves.

Each demo world (`.wbt`) is just one **room + brain** pair, ready to open.

**The rooms**

| Stage | What is in the room |
|---|---|
| 0 | Only the robot, the checkpoint and the exit |
| 1 | + 1 sentinel patrolling across the middle |
| 2 | + 3 obstacles (they also block the sentinels' view) + 3 sentinels |
| 3 | the stage-2 room; the robot also gets a 360° virtual lidar and a "don't drive into walls" reward |
| 3b | the stage-3 room; touching a wall ends the episode |

**The brains, and how they were trained.** Each one *continues* the training of the previous one
(curriculum learning: like school, one grade after the other):

```
 brain 0  ──────────►  brain 1  ──────────►  brain 2e (warm-up)  ──────►  brain 2 (final)
 stage 0, from          stage 1               stage 2 with only           stage 2 with all
 scratch                1 sentinel            1 sentinel                  3 sentinels
 150k steps, ~15 min    400k steps, ~35 min   300k steps, ~20 min         400k steps, ~25 min
 stage0_final.zip       stage1_final.zip      stage2e_final.zip           stage2_final.zip
```
Stage 3 starts from the best stage-2 brain (`stage2_gradual_best.zip`, see
[gradual training](docs/stages/gradual-training.md)). The lidar inputs are added with zero weight
(`tools/expand_model_obs.py` → `stage3_init.zip`, which acts exactly like it), then it trains 400k steps on stage 3
(`stage3_lidar_*_steps.zip`, `stage3_lidar_final.zip`; [details](docs/stages/stage-3.md)).

Stage 3b does **not** continue another brain: it was trained from scratch, in the Python simulator
(`stage3b_best.zip`, 2.8 million steps, about 30 minutes; [details](docs/stages/stage-3b.md)).

"Steps" are the robot's decisions during training (one every 64 ms of simulated time). The exact
commands are in each stage's document ([0](docs/stages/stage-0.md#how-to-run), [1](docs/stages/stage-1.md#how-to-run),
[2](docs/stages/stage-2.md#how-to-run)).

**The demo worlds (room + brain)**

| World | Room | Brain | What it shows |
|---|---|---|---|
| `worlds/stage0_demo.wbt` | stage 0 | brain 0 | going to the checkpoint, then the exit |
| `worlds/stage1_demo.wbt` | stage 1 | brain 1 | avoiding one sentinel |
| `worlds/stage2_before_demo.wbt` | **stage 2** (3 sentinels) | **brain 1** (never saw an obstacle) | **before** training on stage 2: drives into the wall and gets stuck |
| `worlds/stage2_demo.wbt` | **stage 2** (3 sentinels) | **brain 2** (final) | **after** training on stage 2: goes around the wall, never stuck |
| `worlds/stage2_warmup_demo.wbt` | stage 2 with only 1 sentinel | brain 2e | the intermediate training step |
| `worlds/stage3_before_demo.wbt` | **stage 3** (lidar) | best stage-2 brain (`stage3_init`, lidar ignored) | **before** lidar training; the lidar rays are drawn in the 3D view |
| `worlds/stage3_demo.wbt` | **stage 3** (lidar) | 50k steps of lidar training | **after**: no better than before; still touches a wall half of the time and is detected more often |
| `worlds/stage3b_demo.wbt` | **stage 3b** (a wall ends the episode) | trained from scratch in Python | avoids the walls and waits behind the first one for the sentinel to leave |

The *before* and *after* worlds use the same room and the same sentinel start points (same seed):
**only the brain changes**, so the comparison is fair. Open them from the repository folder with
```
webots worlds/stage2_before_demo.wbt
webots worlds/stage2_demo.wbt
```
(on Windows: `& "<Webots folder>\msys64\mingw64\bin\webots.exe" worlds\stage2_demo.wbt`).

### Latest results: Stage 2 trajectories (before vs after training)

Every episode of Stage 2, recorded straight from the simulation with `--trajectory-file` and drawn with
[`tools/plot_trajectories.py`](tools/plot_trajectories.py). **Before** = the Stage 1 model, which never saw
an obstacle; **after** = the model trained on Stage 2. Both are run in exactly the same conditions (same
room, same sentinels, same 20 episodes with seed 1000, stochastic policy), so the comparison is fair.
Green = success, red = detected (✖ = where it was seen; the red cones show the sentinels at that moment),
grey = timeout (stuck), grey boxes = obstacles, black square = start, green pad = checkpoint, blue pad = exit.

**Obstacles + 1 sentinel** (`worlds/stage2_warmup_demo.wbt` vs. brain 1): same success rate (14/20 → 14/20), but a different robot. Before, it drives
straight into the new wall and slides up along it, gets stuck in 6/20 episodes and is slow (~650 steps).
After, it plans a smooth curve over the wall from the start, never gets stuck and is fast (~380 steps),
but it is caught in 6/20 episodes after the checkpoint, when it drifts towards the sentinel.

| Before (Stage 1 model) | After (Stage 2 warm-up model) |
|---|---|
| ![before, 1 sentinel](docs/stages/img/stage2_base_1sentinel_trajectories.png) | ![after, 1 sentinel](docs/stages/img/stage2_1sentinel_trajectories.png) |

**Obstacles + 3 sentinels** (`worlds/stage2_before_demo.wbt` → `worlds/stage2_demo.wbt`): success 5/20 → **10/20**, timeouts 8/20 → **0/20**
(over 50 episodes: 34% → **42%** success, 38% → **0%** timeouts). All the remaining detections happen at the
same spot, the vertical sentinel next to the bottom wall; once past it, the robot always reaches the exit.

| Before (Stage 1 model) | After (Stage 2 model) |
|---|---|
| ![before, 3 sentinels](docs/stages/img/stage2_base_3sentinels_trajectories.png) | ![after, 3 sentinels](docs/stages/img/stage2_trajectories.png) |

---

## Table of contents

1. [Team](#1-team)
2. [Project contract](#2-project-contract)
3. [How it works](#3-how-it-works)
4. [Repository layout](#4-repository-layout)
5. [Setup](#5-setup)
6. [Usage](#6-usage)
7. [Configuration](#7-configuration)
8. [Roadmap](#8-roadmap)
9. [Troubleshooting](#9-troubleshooting)
10. [Limitations](#10-limitations)

---

## 1. Team

| Name | Contact |
|---|---|
| António Pereira | up202205501@edu.fe.up.pt |
| Mateus Lima | up202210200@edu.fe.up.pt |
| Lucas Jorge | up202208296@edu.fe.up.pt |
| Xavier Guimarães | up202206062@edu.fe.up.pt |

---

## 2. Project contract

### General objectives
- A robot must travel through a map, passing through (potentially multiple) checkpoints, and exit it
  **without being detected** by (moving) sentinels.
- Sentinels can follow predetermined routes, randomly generated routes, or eventually **learn** to chase the robot.
- Multiple levels of complexity and many edge cases to consider.
- Emphasis on **reinforcement learning**, applied to the robot and potentially to the sentinels.

### Goal checklist

Legend: ✅ implemented in this version · 🟡 partially implemented (code is ready for it) · ⬜ not started

**Intermediate goals**
- ✅ Train the robot with RL to touch a checkpoint and then escape the room (fixed spawn, checkpoint and exit) → [Stage 0](docs/stages/stage-0.md): **100% success**
- 🟡 Add one sentinel with a pre-planned, consistent route that the robot must evade → [Stage 1](docs/stages/stage-1.md): trained, 84% success / 16% detected over 50 episodes (partial: it does not wait for the sentinel yet)
- ✅ Keep the environment representation continuous (continuous `Box` observation and action spaces)

**Main (final) goals**
- 🟡 Full experiment: one or more checkpoints, flee the room, evade moving sentinels, learn with RL
- 🟡 A working, dynamic sentinel system (waypoint sentinels exist, N sentinels supported) → [Stage 2](docs/stages/stage-2.md): 3 sentinels + obstacles that block their view, 42% success

**Extra merit**
- ⬜ Sentinels that follow/surround the robot using RL
- ⬜ Cooperative sentinels
- ⬜ A different "personality" per sentinel
- ⬜ Different environments (maps) to test the system
- 🟡 Map the surroundings instead of privileged knowledge → [Stage 3](docs/stages/stage-3.md): the robot now senses walls, obstacles and sentinels with a 360° virtual lidar (pose and sentinel slots are still privileged; SLAM + tracking is Stage 6)

### Tools
Webots (R2025a) · Python · Stable-Baselines3 (PPO) · Gymnasium · PyTorch · TensorBoard

---

## 3. How it works

### Architecture

```mermaid
flowchart LR
    subgraph Webots["Webots simulator (worlds/sentinel_room.wbt)"]
        Arena["RectangleArena 2 m x 2 m"]
        Agent["e-puck AGENT<br/>(supervisor TRUE)"]
        CP["CHECKPOINT pad (green)"]
        EX["EXIT pad (blue)"]
        S["SENTINEL_i (red + FOV cone)<br/>spawned by the controller"]
    end

    subgraph Controller["controllers/sentinel_agent (one Python process)"]
        Main["sentinel_agent.py<br/>check / train / eval"]
        Env["env.py<br/>SentinelEscapeEnv (gymnasium.Env)"]
        Logic["logic.py<br/>geometry, detection,<br/>observation, reward"]
        Sent["sentinels.py<br/>WaypointSentinel"]
        Cfg["config.py"]
    end

    SB3["Stable-Baselines3 PPO"]

    Agent <-- "wheel speeds / IR sensors" --> Env
    Env -- "Supervisor API: poses, reset,<br/>move sentinels" --> Webots
    Main --> Env
    Env --> Logic
    Env --> Sent
    Cfg --> Env
    SB3 <-- "obs, reward / action" --> Main
```

**Key design decisions**

- **A single supervisor controller.** The agent e-puck has `supervisor TRUE`, so its own Python
  controller can drive the wheels, read the proximity sensors, *and* use the Supervisor API (read
  ground-truth poses, teleport the robot on reset, move the sentinels). The Gymnasium environment and
  PPO therefore run **inside the Webots controller process**, so no sockets or IPC are needed.
- **Kinematic sentinels.** Sentinels are visual-only nodes (no physics). Every control step the
  supervisor moves them along their patrol route, so their motion is deterministic and cheap.
- **Geometric detection.** A sentinel sees the robot if the robot is inside its vision cone
  (`detection_range`, `detection_half_angle`). Walls do not block the view yet (see roadmap).
- **Pure logic is separated from Webots I/O.** `logic.py` and `sentinels.py` never import Webots, so
  they are unit-tested with `pytest`. The environment is also tested against a fake supervisor.
- **Curriculum through configuration.** `--sentinels 0` gives intermediate goal 1, and `--sentinels 1`
  gives intermediate goal 2. The observation size is fixed (`max_sentinels` slots), so a model trained
  with 0 sentinels can **keep training** with 1 or more.

### The world

```
 y ^
   |  +-----------------------------------+
   |  |                         ( EXIT )  |   blue pad  (0.75, 0.75)
   |  |   <--- sentinel patrol loop --->  |
   |  |   |                           |   |   red sentinel + translucent FOV cone
   |  |   <--------------------------->   |
   |  |                                   |
   |  |                    ( CHECKPOINT ) |   green pad (0.6, -0.6)
   |  | [e-puck]                          |   spawn     (-0.8, -0.8), facing +x
   |  +-----------------------------------+
   +--------------------------------------------> x
```

### Episode

1. **Reset:** the robot is teleported to the spawn pose, its physics is reset, and the sentinels go back
   to the first waypoint of their route.
2. **Phase 1:** the target is the **checkpoint**. Once the robot is inside the checkpoint radius, the
   target switches to the **exit**.
3. **Phase 2:** reaching the exit **after** the checkpoint means success. Reaching the exit first does nothing.
4. The episode ends on success, on detection, or after `max_episode_steps` (truncation).

One RL step = `control_period_ms` (64 ms) of simulated time.

### Observation space (continuous, `Box`, 31 floats with `max_sentinels = 3`)

| Index | Size | Content | Normalization |
|---|---|---|---|
| 0–7 | 8 | e-puck proximity sensors `ps0..ps7` | value / 4096, clipped to [0, 1] |
| 8–11 | 4 | robot `x`, `y`, `sin θ`, `cos θ` | x, y / arena half size |
| 12–14 | 3 | current target in the robot frame: distance, `sin φ`, `cos φ` | distance / arena diagonal |
| 15 | 1 | `checkpoint_reached` flag | 0 / 1 |
| 16–30 | 5 × 3 | per sentinel slot: `present`, `dx`, `dy` (robot frame), `sin`, `cos` of relative heading | dx, dy / arena size; empty slots are zeros |
| 31–54 | 24 | **Stages 3 and 3b:** virtual lidar, ray 0 straight ahead, one ray every 15° counter-clockwise ([Stage 3](docs/stages/stage-3.md)) | distance / 1 m, clipped to [0, 1] |

### Action space (continuous, `Box([-1, -1], [1, 1])`)

`[left, right]` wheel commands, multiplied by `max_wheel_speed` (6.28 rad/s).

### Reward

| Term | Value (default) | When |
|---|---|---|
| Progress shaping | `10 × (d_prev − d_now)` | every step (distance to the current target, in metres) |
| Time penalty | `−0.005` | every step |
| Wall penalty (stages 0–2) | `−0.5` | max IR reading above `wall_ir_threshold` |
| Wall contact (Stage 3 only) | `−0.1` | every step the robot body touches a wall/obstacle, measured from its position; replaces the IR wall penalty |
| Checkpoint bonus | `+10` | first time the checkpoint is touched |
| Exit bonus | `+25` | exit reached after the checkpoint → **terminated** |
| Detection penalty | `−25` | robot inside any sentinel's FOV cone → **terminated** |
| Touching a wall (Stage 3b only) | `−25`, and the episode ends | the robot body touches a wall/obstacle; replaces the −0.1 per step |
| Front clearance (Stage 3; in 3b the factor is −0.05) | `−0.15 × (1 − d / 0.15 m)` | a wall/obstacle closer than 15 cm within ±30° in front (measured with the lidar), *before* contact |

The `info` dict of each step contains `is_success`, `detected`, `checkpoint_reached` and `steps`.
`Monitor` logs these to TensorBoard during training.

---

## 4. Repository layout

```
.
├── controllers/
│   └── sentinel_agent/          # Webots controller (folder name == controller name)
│       ├── sentinel_agent.py    # entry point: check / train / eval
│       ├── env.py               # SentinelEscapeEnv (Gymnasium) + Webots I/O
│       ├── logic.py             # pure functions: geometry, FOV detection, observation, reward
│       ├── sentinels.py         # WaypointSentinel (patrol behaviour)
│       ├── pysim.py             # Python simulator: replaces Webots for training
│       ├── motion_recording.py  # replay wheel commands (to compare the simulators)
│       └── config.py            # ALL tunable parameters + the project stage presets (STAGES)
├── worlds/
│   ├── sentinel_room.wbt        # base Webots world: arena, e-puck agent, checkpoint & exit pads
│   ├── stage0_demo.wbt          # watch the stage-0 model
│   ├── stage1_demo.wbt          # watch the stage-1 model
│   ├── stage2_demo.wbt          # watch the stage-2 model (after training)
│   ├── stage2_before_demo.wbt   # stage-2 room with the stage-1 model (before training)
│   ├── stage2_warmup_demo.wbt   # stage-2 room with 1 sentinel and the warm-up model
│   ├── stage3_before_demo.wbt   # stage 3 (lidar drawn) with the best stage-2 brain
│   ├── stage3_demo.wbt          # stage 3 (lidar drawn) after 50k steps of lidar training
│   └── stage3b_demo.wbt         # stage 3b: touching a wall ends the episode
├── docs/
│   ├── next-steps.md            # what we do next and how we know each step is done
│   ├── python-simulator.md      # how to train without Webots, and how close it is to Webots
│   └── stages/                  # one document per project stage (goal, changes, commands, results)
├── tools/
│   ├── run_python.py            # train / eval / check in the Python simulator, without Webots
│   ├── watch_python.py          # watch the Python simulator live, or drive the robot yourself
│   ├── compare_simulators.py    # compare the Python simulator with Webots
│   ├── plot_trajectories.py     # draw the trajectories saved with --trajectory-file
│   ├── expand_model_obs.py      # stage 3: add the lidar inputs (zero weight) to a stage-2 model
│   ├── stage3_lidar_experiment.py  # stage 3: train, select a snapshot, test on 200 episodes
│   └── plot_lidar.py            # stage 3: draw the lidar scan from a pose
├── tests/
│   ├── test_logic.py            # unit tests for logic.py / sentinels.py
│   ├── test_env_fake.py         # env tests against a fake Webots supervisor (+ tiny PPO run)
│   ├── test_stages.py           # stage presets and the sentinel random start point
│   ├── test_pysim.py            # Python simulator: wheels, walls, IR sensors
│   ├── test_watch_python.py     # live viewer of the Python simulator
│   ├── test_stage3b.py          # stage 3b: touching a wall ends the episode
│   └── test_lidar.py            # stage 3: ray casting, clearance reward, preset, model expansion
├── models/                      # PPO models; only stageN_final.zip are versioned, the rest is generated
├── logs/                        # (generated) training/eval logs and TensorBoard runs
├── requirements.txt
├── pytest.ini
└── README.md
```

---

## 5. Setup

### 5.1 Prerequisites

| Software | Version | Notes |
|---|---|---|
| [Webots](https://cyberbotics.com/) | **R2025a** | the simulator |
| Python | **3.10 or 3.11** (64-bit) | must be a version supported by your Webots release |
| Git | any | |

### 5.2 Install Webots

- **Windows:** download the installer from <https://cyberbotics.com/> and install it (default:
  `C:\Program Files\Webots`).
- **Ubuntu:** `sudo apt install ./webots_2025a_amd64.deb` (from the GitHub releases), or use the snap.
- **macOS:** download the `.dmg` and drag Webots to `Applications`.

Open Webots once to check that it starts.

### 5.3 Clone the repository and create a virtual environment

**Windows (PowerShell)**

```powershell
git clone <repo-url> RiProject
cd RiProject
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS**

```bash
git clone <repo-url> RiProject
cd RiProject
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> Want a CPU-only PyTorch (smaller download)? Install it first:
> `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then run `pip install -r requirements.txt`.

### 5.4 Make Webots use the virtual-environment Python ⚠️ (important)

Webots starts Python controllers with whatever "Python command" it is configured to use. If that is
not your venv, `import stable_baselines3` fails.

1. In Webots, open **Tools → Preferences → General → Python command**.
2. Set it to the **full path** of the venv interpreter:
   - Windows: `C:\path\to\RiProject\.venv\Scripts\python.exe`
   - Linux/macOS: `/path/to/RiProject/.venv/bin/python`
3. Click OK and **reload the world** (`Ctrl+Shift+R`).

*Alternative: extern controller.* Set the robot's `controller` field to `<extern>` and start the
controller yourself from a terminal with the venv active (see [6.5](#65-alternative-extern-controller-from-a-terminal)).

### 5.5 Check the installation (without Webots)

```bash
python -m pytest            # all tests, including a tiny PPO run (~15 s)
python -m pytest -m "not slow"   # only the fast tests
```

---

## 6. Usage

### 6.1 Open the world

`File → Open World… → worlds/sentinel_room.wbt`.
The controller reads its arguments from the **`controllerArgs`** field of the `AGENT` robot.
Edit it in the scene tree (left panel → `DEF AGENT E-puck` → `controllerArgs`) or directly in the
`.wbt` file, then reload the world.

### 6.2 Controller arguments

| Argument | Default | Description |
|---|---|---|
| `--mode {check,train,eval,calibrate-wall}` | `check` | what to run; wall calibration requires stage 2 and a results file |
| `--wall-penalty-mode {legacy,drive,contact}` | the stage's own: `legacy` (0–2), `contact` (3, 3b) | `contact`: real body contact, from the robot position. `legacy`: IR flag. `drive`: optional experimental penalty based on front proximity and forward commands; see the wall-penalty experiment |
| `--wall-ir-threshold X` | `0.2` from config | normalized proximity threshold; must be supplied explicitly for drive mode (calibrated experiment: `0.0561`) |
| `--stage N` | – | use a [project stage](docs/stages/README.md) preset (`0`, `1`, …). Without it, the `config.py` defaults are used |
| `--sentinels N` | from the stage / `config.py` | override the number of active sentinels |
| `--timesteps N` | from `config.py` (300 000) | PPO training steps |
| `--ent-coef X` | from `config.py` (0.0) | PPO entropy coefficient (more exploration); also applied when continuing a model |
| `--model PATH` | – | model to evaluate, or to **continue training** from |
| `--episodes N` | 10 | episodes for `check` / `eval` |
| `--run-name NAME` | `ppo_sentinel` | prefix for saved models and TensorBoard runs |
| `--realtime` | off | train in real-time mode instead of fast mode |
| `--fast` | off | run `check` / `eval` in fast mode (for headless evaluations) |
| `--stochastic` | off | `eval`: sample the actions from the policy instead of always taking the mean action (used for stage 2) |
| `--show-lidar` | off | Stage 3+: draw the virtual lidar rays in the 3D view (blue = hit, light blue = free, orange = front-clearance sector). Visual only; on in the stage-3 demo worlds |
| `--trajectory-file PATH` | – | `eval`: save every episode's robot and sentinel positions to a JSON file; draw it with `python tools/plot_trajectories.py PATH` (needs `matplotlib`) |
| `--sentinel-ids ID ...` | – | Activate a subset of the stage's sentinels, keeping their original observation slots (`--stage 2 --sentinel-ids 1`: vertical sentinel only). Mutually exclusive with `--sentinels`. |
| `--envs N` | `1` | `train`, only in `tools/run_python.py`: rooms simulated in parallel (1, 2, 4, 8 or 16) |
| `--train-seed N` | `0` | Seed for fresh or continued PPO training. |
| `--eval-seeds N ...` | – | Evaluate `--episodes` per seed, with separate and pooled statistics. |
| `--results-file PATH` | – | Save compact evaluation JSON, including outcomes, detector IDs, initial conditions, model hash and dependency versions. |
| `--phase-sweep ID` | – | Evaluate evenly spaced starting phases of one sentinel, holding all other sentinel starts fixed; use with `--trajectory-file` for diagnostics. |
| `--seed N` | 1000 | seed of the `eval` episodes: the same seed gives the same sentinel start points, so models can be compared fairly |
| `--quit` | off | close Webots when finished (useful for headless runs) |
| `--log-file PATH` | – | also write all output, errors included, to this file (useful when the Webots console is hidden, e.g. headless training) |

Relative paths (such as `--model models/x.zip`) are resolved from the **repository root**.

### 6.3 Typical workflow

**1. Smoke test.** Random actions plus a Gymnasium API check, with no learning:
```
controllerArgs [ "--mode" "check" "--episodes" "3" ]
```
You should see the sentinel patrolling and episode summaries in the Webots console.

**2. Stage 0** (intermediate goal 1). Checkpoint, then exit, with no sentinel:
```
controllerArgs [ "--mode" "train" "--stage" "0" "--timesteps" "150000" "--run-name" "stage0" ]
```

**3. Stage 1** (intermediate goal 2). Add the patrolling sentinel and continue from stage 0 (curriculum).
This is how `models/stage1_final.zip` was trained (it is a copy of `stage1a_final.zip`):
```
controllerArgs [ "--mode" "train" "--stage" "1" "--timesteps" "400000" "--ent-coef" "0.01"
                 "--model" "models/stage0_final.zip" "--run-name" "stage1a" ]
```

**4. Evaluate** (runs in real time so you can watch):
```
controllerArgs [ "--mode" "eval" "--stage" "1" "--model" "models/stage1_final.zip" "--episodes" "20" ]
```
At the end it prints the success, detection and timeout rates. The quickest way to watch a stage is
to open its demo world (`worlds/stage0_demo.wbt`, `worlds/stage1_demo.wbt`, `worlds/stage2_demo.wbt`), which already has these
arguments.

**5. Plot the trajectories** (like the [images above](#latest-results-stage-2-trajectories-before-vs-after-training)). Evaluate with
`--trajectory-file`, here in fast mode so it takes a minute:
```
controllerArgs [ "--mode" "eval" "--stage" "2" "--model" "models/stage2_final.zip" "--episodes" "20"
                 "--stochastic" "--fast" "--trajectory-file" "logs/traj_stage2.json" ]
```
Then, in a terminal with the venv active (needs `matplotlib`, included in `requirements.txt`):
```
python tools/plot_trajectories.py logs/traj_stage2.json -o docs/stages/img/stage2_trajectories.png
```

Trajectory files also include robot heading, clipped wheel commands in rad/s and
the per-step proximity reading/flag used by the wall penalty. See the
[trace format and command diagnosis](docs/stages/wheel-diagnosis.md#trace-format-and-reproduction)
for sample alignment and interpretation.

Training automatically switches Webots to **fast mode**. For extra speed, turn off rendering
(**View → Rendering**, or the eye button in the toolbar).

### Train and evaluate without Webots (recommended)
The same arguments, in a terminal with the venv active. `--envs 8` trains in 8 rooms at the same time:
```
python tools/run_python.py --mode train --stage 3b --timesteps 2000000 --envs 8 --ent-coef 0.005 --run-name my_run
python tools/run_python.py --mode eval --stage 3b --model models/my_run_final.zip --noise-scale 1 --episodes 50
python tools/watch_python.py --stage 3b --model models/my_run_final.zip
```
Confirm the final model in Webots. Details: [Python simulator](docs/python-simulator.md).

### 6.4 Monitor training with TensorBoard

TensorBoard is optional. If it is not installed, training still runs and prints a warning; the
progress tables (`ep_rew_mean`, `success_rate`, …) still appear in the console or `--log-file`.

```bash
tensorboard --logdir logs
```
Open <http://localhost:6006>. Useful curves: `rollout/ep_rew_mean`, `rollout/ep_len_mean`, and
`rollout/success_rate`.

Checkpoints are saved to `models/<run-name>_<steps>_steps.zip` every 25 000 steps, and the final model to
`models/<run-name>_final.zip`.

### 6.5 Alternative: extern controller from a terminal

This is handy for headless training and for passing arguments without editing the world.

1. In the world, set the `AGENT`'s `controller` field to `"<extern>"`.
2. Start Webots (headless if you like):
   ```bash
   webots --mode=fast --no-rendering --batch --minimize worlds/sentinel_room.wbt
   ```
3. In another terminal, with the venv active, start the controller:
   - Windows:
     ```powershell
     & "C:\Program Files\Webots\msys64\mingw64\bin\webots-controller.exe" controllers\sentinel_agent\sentinel_agent.py --mode train --sentinels 1
     ```
   - Linux: `$WEBOTS_HOME/webots-controller controllers/sentinel_agent/sentinel_agent.py --mode train --sentinels 1`
   - macOS: `/Applications/Webots.app/Contents/MacOS/webots-controller controllers/sentinel_agent/sentinel_agent.py --mode train`

*Simpler alternative (no extern controller):* copy the world to a temporary file (for example
`worlds/_train.wbt`), put the training arguments plus `"--quit" "--log-file" "logs/train.log"` in its
`controllerArgs`, and launch it headless:
```bash
webots --mode=fast --no-rendering --batch --minimize worlds/_train.wbt
```
Follow progress with `tail -f logs/train.log` (or `Get-Content logs\train.log -Wait` in PowerShell).
Without `--log-file` a headless run shows nothing, so errors would go unnoticed.

### 6.6 Run the tests

```bash
python -m pytest -v
```
- `tests/test_logic.py`: angle wrapping, frame transforms, FOV detection, sentinel patrol looping,
  observation shape/padding, and reward terms.
- `tests/test_env_fake.py`: runs the real `SentinelEscapeEnv` against a fake supervisor
  (differential-drive kinematics). It covers the Gymnasium API check, sentinel spawning,
  checkpoint → exit success, "exit before checkpoint does not count", detection termination, and a
  512-step PPO run.

### 6.7 Results

Results are documented per stage, together with the exact commands to reproduce them:
- [Stage 0: fixed layout, no sentinel](docs/stages/stage-0.md#results)
- [Stage 1: fixed patrol sentinel](docs/stages/stage-1.md#results)
- [Stage 2: obstacles and three sentinels](docs/stages/stage-2.md#results)

The trained models of finished stages are included in the repository (`models/stageN_final.zip`, ~185 KB
each), so you can watch them without training.

---

## 7. Configuration

All parameters live in [`controllers/sentinel_agent/config.py`](controllers/sentinel_agent/config.py).
The checkpoint/exit pads and the sentinel FOV cones in the world are **placed or generated from this file
at start-up**, so `config.py` is the single source of truth.

| Section | Field | Meaning |
|---|---|---|
| `ArenaConfig` | `spawn`, `spawn_heading` | robot start pose |
| | `checkpoint`, `checkpoint_radius` | checkpoint position and size |
| | `exit`, `exit_radius` | exit position and size |
| | `randomize_spawn` / `randomize_exit` | placeholders for the final goal (random spawn/exit) |
| `SentinelConfig` | `num_sentinels` | active sentinels (overridable with `--sentinels`) |
| | `max_sentinels` | observation slots reserved for sentinels (**changing it changes the obs size**) |
| | `speed` | patrol speed (m/s) |
| | `detection_range`, `detection_half_angle` | vision cone |
| | `routes` | one looping waypoint list per sentinel |
| | `random_start_phase` | start each sentinel at a random point of its route every episode |
| `STAGES` / `make_stage_config` | – | the frozen [project stage](docs/stages/README.md) presets selected with `--stage` |
| `RewardConfig` | `progress_scale`, `checkpoint_bonus`, `exit_bonus`, `detected_penalty`, `wall_penalty`, `step_penalty` | reward terms |
| `EnvConfig` | `control_period_ms`, `max_episode_steps`, `max_wheel_speed`, `wall_ir_threshold` | env timing and limits |
| `PPOConfig` | `learning_rate`, `n_steps`, `batch_size`, `n_epochs`, `gamma`, `gae_lambda`, `ent_coef`, `total_timesteps`, `checkpoint_every`, `seed`, `device` | PPO hyperparameters |

---

## 8. Roadmap

The roadmap is the list of upcoming [project stages](docs/stages/README.md). Each one becomes a new
`--stage N` preset with its own model, demo world and document; earlier stages are never changed.
Stages 4 and 5 are described step by step, with their tests, in the [next steps](docs/next-steps.md).

| Next stage | What it adds | Contract item |
|---|---|---|
| ~~3~~ | ✔ Done: virtual lidar + front-clearance reward ([Stage 3](docs/stages/stage-3.md)) | Main goals; extra merit "map the surroundings" (first step) |
| ~~3b~~ | ✔ Done: never touch a wall ([Stage 3b](docs/stages/stage-3b.md)), and the [Python simulator](docs/python-simulator.md) for fast training | Main goals |
| 4 | Random maps with walls only: random spawn, checkpoint, exit and walls, no absolute position, trained from scratch and tested on maps never seen in training | Main goals; limitation "spawn and exit should be random"; extra merit "different environments (maps)" |
| 5 | Walls that open and close during the episode, then sentinels in different positions, both on random maps | Main goals: "evade moving sentinels" |
| 6 | SLAM from the lidar and Kalman tracking of the sentinels, instead of information from the simulator | Extra merit "map the surroundings" |
| 7 | Several checkpoints and different exit points | General objective: "multiple checkpoints" |
| 8 | Sentinels that follow the robot (scripted, then learned) | Extra merit: sentinels that chase / surround |
| 9 | Several robots working together | Professor's suggestion (to be added to the contract) |

Known improvements to fold into the next stages: a reward that favours straight paths away from the
walls (see [Stage 0 limitations](docs/stages/stage-0.md#limitations-what-we-learned)), a
(forward speed, turn rate) action instead of raw wheel speeds, and range-sensor observations instead
of absolute coordinates.

New sentinel behaviours only need the interface used by `WaypointSentinel`: `reset()`,
`step(dt)`, `position` and `heading`.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'stable_baselines3'` in the Webots console | Webots is not using the venv Python. See [5.4](#54-make-webots-use-the-virtual-environment-python-️-important). |
| `ModuleNotFoundError: No module named 'controller'` | You ran `sentinel_agent.py` with plain `python`. Run it from Webots or through `webots-controller`. Only the tests run without Webots. |
| The controller does nothing / no output | Check the `controllerArgs` spelling; each token is a separate string (`"--mode" "train"`). Reload the world after editing it. |
| Headless training seems stuck (no files appear in `models/`) | The controller probably crashed while Webots kept running. Always pass `--log-file` in headless runs and read that file for the error. |
| Training is slow | Train without Webots: `tools/run_python.py` ([Python simulator](docs/python-simulator.md)). In Webots, make sure Webots is in fast mode (▶▶) with rendering disabled, or run headless (6.5). PPO on an MLP is faster on CPU (`device="cpu"`, the default). |
| `Unexpected observation shape` when loading a model | `max_sentinels` was changed after the model was trained. Keep it identical between training and evaluation. |
| The robot keeps hugging walls | Increase `wall_penalty` or lower `wall_ir_threshold`. |
| The robot never finds the checkpoint | Train stage 0 (`--sentinels 0`) longer first, or increase `progress_scale`. |
| Red `e-puck_bluetooth.dll ... remote control library initialisation failed` errors in the console | Harmless. Webots tries to load the Bluetooth remote-control plugin used for the *physical* e-puck. The simulation is not affected. |
| `EXTERNPROTO` download errors | The first load of the world downloads PROTOs from GitHub, so an internet connection is required once. |

---

## 10. Limitations

From the contract:
- In the final version, the robot spawn location and the room exit should be **random**, and the
  sentinels must not know either of them. *(This initial version uses fixed positions, as the
  intermediate goals require.)*
- "Trapping" efforts and cooperative initiatives of the sentinels must be controlled so they **don't
  hog a checkpoint or the exit**, which would make success impossible for the robot.

Current implementation limitations:
- Simulation only. Detection uses ground-truth poses; obstacles block the line of sight (stage 2), but the observation still gives the robot every sentinel, even hidden ones.
- Sentinels are kinematic (no collisions with the robot).
- A single room layout.
