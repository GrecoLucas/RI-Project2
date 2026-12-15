"""Central configuration for the Dynamic Sentinel Experiment.

Every tunable number of the experiment lives here so that the world file,
the environment and the training script never disagree. Coordinates are in
metres, in the Webots world frame (ENU: x right, y forward, z up), with the
origin at the centre of the arena.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

Vec2 = Tuple[float, float]
Box = Tuple[float, float, float, float]  # axis-aligned obstacle: centre x, centre y, size x, size y


@dataclass
class ArenaConfig:
    half_size: float = 1.0  # RectangleArena floorSize 2 x 2 -> walls at +-1.0 m
    spawn: Vec2 = (-0.8, -0.8)
    spawn_heading: float = 0.0  # radians, 0 = facing +x
    encounter_start_probability: float = 0.0  # training-only Stage 2 spawn mixture
    randomize_spawn: bool = False  # TODO (final goal): random spawn location
    checkpoint: Vec2 = (0.6, -0.6)
    checkpoint_radius: float = 0.10
    exit: Vec2 = (0.75, 0.75)
    exit_radius: float = 0.12
    randomize_exit: bool = False  # TODO (final goal): random exit location
    # Static obstacles (boxes) placed by the supervisor. They block the robot physically
    # (its IR sensors see them) and block the sentinels' line of sight.
    obstacles: List[Box] = field(default_factory=list)
    obstacle_height: float = 0.10


@dataclass
class SentinelConfig:
    # How many sentinels are active. 0 -> intermediate goal 1, 1 -> intermediate goal 2.
    num_sentinels: int = 1
    # Size of the observation slots reserved for sentinels. Keep it fixed so a
    # policy trained with 0 sentinels can keep training with 1, 2, ... sentinels.
    max_sentinels: int = 3
    speed: float = 0.08  # m/s maximum along the patrol route
    slowdown_distance: float = 0.12  # m to brake (also used to accelerate after turning)
    turn_speed: float = math.radians(60.0)  # rad/s: a U-turn takes 3 seconds
    stop_duration: float = 0.3  # seconds at rest before turning
    detection_range: float = 0.40  # m
    detection_half_angle: float = math.radians(30.0)  # half of the field of view
    # One looping patrol route per sentinel (sentinel i uses routes[i % len(routes)]).
    routes: List[List[Vec2]] = field(
        default_factory=lambda: [
            [(-0.6, 0.15), (0.6, 0.15), (0.6, 0.45), (-0.6, 0.45)],
            [(0.2, -0.3), (0.2, 0.7)],
            [(-0.5, -0.4), (-0.5, 0.6)],
        ]
    )
    # If True, each episode a sentinel starts at a random point of its route, so the
    # robot cannot memorize *when* the sentinel passes (the route itself stays fixed).
    random_start_phase: bool = False
    # Optional subset of the existing sentinel IDs; observation slots stay fixed.
    active_ids: List[int] | None = None


@dataclass
class RewardConfig:
    progress_scale: float = 10.0  # reward per metre of progress toward the current target
    checkpoint_bonus: float = 10.0
    exit_bonus: float = 25.0
    detected_penalty: float = -25.0
    wall_penalty: float = -0.5  # applied every step the robot is (almost) touching a wall
    step_penalty: float = -0.005  # small time pressure
    # "Danger zone": a wider/longer cone around each sentinel's view. Being inside it
    # (but not yet detected) costs up to `danger_penalty` per step, more when closer.
    # This warns the robot BEFORE detection instead of only punishing at detection.
    # 0.0 disables it (stage 0 and the config.py defaults).
    danger_penalty: float = 0.0
    danger_range: float = 0.70  # m
    danger_half_angle: float = math.radians(45.0)
    # Progress is measured along the shortest path AROUND the obstacles instead of in a straight
    # line, so going around a wall is rewarded. False (or no obstacles) -> straight-line distance.
    path_progress: bool = False
    # How far that path stays from the walls (m, from the robot centre; the robot radius is 0.037).
    # With 0.05 it passes about 1 cm from touching, so it leads the robot into the corners (stages 2-3b).
    path_margin: float = 0.05
    # Stage 3: "front clearance" shaping, measured with the virtual lidar (needs lidar.enabled).
    # Every step the closest wall/obstacle in front of the robot (within +-clearance_half_angle)
    # costs up to `clearance_penalty`: 0 at `clearance_distance` metres or more, the full value
    # at contact. Unlike the IR wall penalty (which only fires once the robot touches the wall),
    # this warns the robot BEFORE it drives its face into a wall. Sentinels do not count here.
    # 0.0 disables it (stages 0-2 and the config.py defaults).
    clearance_penalty: float = 0.0
    # Per step while the robot body touches a wall/obstacle; only used by wall_penalty_mode
    # "contact", where it REPLACES the IR wall_penalty (the IR flag misses ~92% of the contact).
    contact_penalty: float = -0.1  # just above the best possible progress reward per step (~0.08)
    # Stage 3b: touching a wall ends the episode with this penalty, like being detected, so winning
    # means never touching. 0.0 disables it (stages 0-3: the robot may touch walls and continue).
    collision_penalty: float = 0.0
    # Stage 3c: getting closer to a wall (any direction) costs points and moving away gives them back.
    # The cost goes from 0 at `wall_approach_distance` (m from the robot centre) to the full value at
    # contact. It is a change, not a cost per step: the loss is bounded and back and forth adds up to 0,
    # so staying near a wall can never be worse than ending the episode (the flaw of stage 3).
    wall_approach_penalty: float = 0.0  # 0.0 disables it
    wall_approach_distance: float = 0.15
    clearance_distance: float = 0.15  # m from the robot centre (e-puck radius ~0.037 m)
    clearance_half_angle: float = math.radians(30.0)  # +-30 deg: driving PARALLEL to a wall is not punished


@dataclass
class LidarConfig:
    """Virtual 360-degree lidar, computed in Python by ray casting (see logic.cast_lidar).

    It sees the arena walls, the obstacles and (optionally) the sentinel bodies. Ray 0 points
    straight ahead and the rays go counter-clockwise, so the scan is egocentric. Disabled by
    default so stages 0-2 keep their 31-float observation and their models keep loading.
    """

    enabled: bool = False
    num_rays: int = 24
    max_range: float = 1.0  # m, longer than the sentinels' 0.4 m detection range
    sees_sentinels: bool = True
    sentinel_radius: float = 0.035  # m, radius of the sentinel body cylinder
    noise_std: float = 0.0  # m, Gaussian noise on each ray (0 = exact)
    # Draw the rays (and the front-clearance sector) as lines in the Webots 3D view.
    # Visual only, it never changes the observation. Off by default (and in training);
    # the stage-3 demo worlds turn it on with --show-lidar.
    draw: bool = False


@dataclass
class EnvConfig:
    control_period_ms: int = 64  # one RL step = this many ms of simulated time
    max_episode_steps: int = 1500  # ~96 s of simulated time
    max_wheel_speed: float = 6.28  # rad/s (e-puck motor limit)
    wall_ir_threshold: float = 0.20  # normalized IR value above which we count a wall contact
    # "legacy": any IR above the threshold. "drive": front IR and both wheels advancing.
    # "contact" (stage 3): the robot body really touches a wall (geometry), costs contact_penalty.
    wall_penalty_mode: str = "legacy"
    # "privileged" (stages 0-3b): exact pose of the robot and of every sentinel, also hidden ones.
    # "sensors" (stage 3c): only what the robot could measure (see logic.build_sensor_observation).
    observation: str = "privileged"
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    sentinels: SentinelConfig = field(default_factory=SentinelConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    lidar: LidarConfig = field(default_factory=LidarConfig)


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.0
    total_timesteps: int = 300_000
    checkpoint_every: int = 25_000
    seed: int = 0
    device: str = "cpu"  # MLP policies train faster on CPU than on GPU


# --------------------------------------------------------------------------- #
# Project stages
# --------------------------------------------------------------------------- #
# Each stage is a named, frozen preset of the environment. Stages are only ever
# ADDED, never changed, so every saved model can still be reproduced and watched.
# Documentation: docs/stages/stage-<N>.md
STAGES = {
    "0": "Fixed layout, no sentinel (intermediate goal 1)",
    "1": "Fixed layout + one sentinel on a fixed back-and-forth patrol, random start point (intermediate goal 2)",
    "2": "Fixed layout + 3 obstacles that block the view + 3 sentinels on fixed patrols, random start points",
    "3": "Stage 2 layout + virtual 360-degree lidar in the observation + front-clearance reward",
    "3b": "Stage 3, but touching a wall ends the episode like a detection: the robot must avoid walls with the lidar",
    "3c": "Stage 3b room without sentinels and with sensors only (no absolute pose); getting closer to a wall costs points",
}

# Stage 3: lidar observation and the front-clearance reward (same layout as stage 2).
STAGE3_CLEARANCE_PENALTY = -0.15  # facing a wall at contact: ~ -0.11 per step

# Stage 1 patrol: back and forth across the middle of the room, crossing the
# corridor between the checkpoint (0.6, -0.6) and the exit (0.75, 0.75).
STAGE1_ROUTE: List[Vec2] = [(-0.3, 0.1), (0.9, 0.1)]

# Stage 2: three obstacles and three sentinels.
STAGE2_OBSTACLES: List[Box] = [
    (0.00, -0.75, 0.10, 0.50),  # wall from the bottom edge: blocks the memorized route along the bottom
    (0.35, 0.45, 0.50, 0.10),   # horizontal wall between the middle patrol and the exit
    (-0.50, 0.35, 0.30, 0.30),  # block on the left side
]
STAGE2_ROUTES: List[List[Vec2]] = [
    [(-0.3, 0.1), (0.9, 0.1)],    # the stage-1 patrol across the middle
    [(0.25, -0.9), (0.25, -0.15)],  # vertical patrol on the way to the checkpoint
    [(-0.6, 0.8), (0.3, 0.8)],    # top patrol, left of the exit
]


def make_stage_config(stage: str) -> EnvConfig:
    """Return the EnvConfig of a project stage (see STAGES)."""
    stage = str(stage)
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; available: {sorted(STAGES)}")
    cfg = EnvConfig()
    if stage == "0":
        cfg.sentinels.num_sentinels = 0
    elif stage == "1":
        cfg.sentinels.num_sentinels = 1
        cfg.sentinels.routes = [list(STAGE1_ROUTE)]
        cfg.sentinels.random_start_phase = True
        cfg.rewards.danger_penalty = -0.1
    elif stage == "2":
        cfg.arena.obstacles = list(STAGE2_OBSTACLES)
        cfg.rewards.path_progress = True
        cfg.sentinels.num_sentinels = 3
        cfg.sentinels.routes = [list(r) for r in STAGE2_ROUTES]
        cfg.sentinels.random_start_phase = True
        cfg.rewards.danger_penalty = -0.1
    elif stage == "3":
        cfg = make_stage_config("2")  # same layout, sentinels and rewards as stage 2 ...
        cfg.lidar.enabled = True  # ... plus the lidar in the observation
        cfg.rewards.clearance_penalty = STAGE3_CLEARANCE_PENALTY  # ... and the wall warning
        cfg.wall_penalty_mode = "contact"  # ... and a wall penalty that sees every contact
    elif stage == "3b":
        cfg = make_stage_config("3")
        cfg.rewards.collision_penalty = cfg.rewards.detected_penalty
        cfg.rewards.contact_penalty = 0.0  # the episode is already over
        # Only a hint: added up over an episode, it must never be worse than ending the episode.
        cfg.rewards.clearance_penalty = -0.05
    elif stage == "3c":
        cfg = make_stage_config("3b")  # same room, touching a wall still ends the episode
        cfg.sentinels.num_sentinels = 0  # walls first; sentinels come back with a Kalman filter
        cfg.observation = "sensors"
        cfg.rewards.clearance_penalty = 0.0  # replaced by the approach penalty, in every direction
        cfg.rewards.wall_approach_penalty = -5.0
        cfg.rewards.path_margin = cfg.rewards.wall_approach_distance  # the path never costs points
    return cfg
