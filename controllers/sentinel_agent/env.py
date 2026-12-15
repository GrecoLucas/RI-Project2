"""Gymnasium environment wrapping the Webots world.

The env does NOT create the Webots ``Supervisor`` itself; it receives one.
This keeps the class usable with a fake supervisor in unit tests and makes it
explicit that only one ``Supervisor`` instance may exist per controller
process.

Webots API calls used here (so a fake only needs these):
    robot.getBasicTimeStep(), robot.step(ms), robot.getSelf(), robot.getFromDef(name),
    robot.getRoot().getField("children").importMFNodeFromString(-1, vrml),
    robot.getDevice(name) -> motor (setPosition, setVelocity) / sensor (enable, getValue),
    node.getField(name).setSFVec3f / getSFVec3f / setSFRotation,
    node.getPosition(), node.getOrientation(), node.resetPhysics()
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import EnvConfig
from logic import (
    IR_MAX_VALUE,
    NUM_IR_SENSORS,
    StepEvents,
    build_observation,
    build_sensor_observation,
    can_see,
    cast_lidar,
    front_clearance,
    lidar_angles,
    compute_reward,
    distance,
    danger_level,
    observation_size,
    sensor_observation_size,
    to_robot_frame,
    wall_closeness,
    touches_wall,
    PathDistance,
    wall_penalty_trigger,
)
from sentinels import WaypointSentinel

Vec2 = Tuple[float, float]
MAX_OBSTACLES = 8  # OBSTACLE_i nodes beyond the active ones are hidden under the floor


class SimulationEnded(RuntimeError):
    """Raised when Webots stops the simulation (robot.step returned -1)."""


def sentinel_vrml(def_name: str, range_m: float, half_angle: float) -> str:
    """VRML for a sentinel: red body + translucent field-of-view fan on the floor."""
    n = 8
    pts = ["0 0 0.003"]
    for k in range(n + 1):
        a = -half_angle + 2 * half_angle * k / n
        pts.append(f"{range_m * math.cos(a):.4f} {range_m * math.sin(a):.4f} 0.003")
    idx = " ".join(f"0 {k} {k + 1} -1" for k in range(1, n + 1))
    return f"""
DEF {def_name} Pose {{
  translation 0 0 0
  children [
    Pose {{
      translation 0 0 0.04
      children [
        Shape {{
          appearance PBRAppearance {{ baseColor 0.85 0.1 0.1 roughness 0.5 metalness 0 }}
          geometry Cylinder {{ height 0.08 radius 0.035 }}
        }}
      ]
    }}
    Pose {{
      translation 0.03 0 0.07
      children [
        Shape {{
          appearance PBRAppearance {{ baseColor 1 1 0 emissiveColor 1 1 0 metalness 0 }}
          geometry Box {{ size 0.02 0.03 0.015 }}
        }}
      ]
    }}
    Shape {{
      appearance PBRAppearance {{ baseColor 1 0.3 0.3 transparency 0.6 roughness 1 metalness 0 }}
      geometry IndexedFaceSet {{
        coord Coordinate {{ point [ {", ".join(pts)} ] }}
        coordIndex [ {idx} ]
        solid FALSE
      }}
    }}
  ]
}}
"""


def pad_vrml(def_name: str, radius: float, rgb: Tuple[float, float, float]) -> str:
    r, g, b = rgb
    return f"""
DEF {def_name} Pose {{
  translation 0 0 0.0005
  children [
    Shape {{
      appearance PBRAppearance {{ baseColor {r} {g} {b} transparency 0.3 roughness 1 metalness 0 }}
      geometry Cylinder {{ height 0.001 radius {radius} }}
    }}
  ]
}}
"""


def obstacle_vrml(def_name: str, size_x: float, size_y: float, height: float) -> str:
    """VRML for a static box obstacle (no Physics node -> it never moves, but it collides)."""
    box = f"Box {{ size {size_x} {size_y} {height} }}"
    return f"""
DEF {def_name} Solid {{
  translation 0 0 {height / 2}
  children [
    Shape {{
      appearance PBRAppearance {{ baseColor 0.45 0.45 0.5 roughness 1 metalness 0 }}
      geometry {box}
    }}
  ]
  name "{def_name.lower()}"
  boundingObject {box}
}}
"""


LIDAR_DRAW_Z = 0.02  # height of the drawn lidar lines (m), just above the floor
LIDAR_FRONT_ARC = 6  # segments of the drawn front-clearance arc


def line_set_vrml(def_name: str, num_lines: int, rgb: Tuple[float, float, float]) -> str:
    """VRML for ``num_lines`` independent line segments (2 points each), all at the origin.

    The points are moved every step by ``SentinelEscapeEnv._draw_lidar``. Visual only:
    no Solid, no boundingObject, so it never collides and never blocks anything.
    """
    r, g, b = rgb
    points = ", ".join("0 0 0" for _ in range(2 * num_lines))
    idx = " ".join(f"{2 * i} {2 * i + 1} -1" for i in range(num_lines))
    return f"""
DEF {def_name} Pose {{
  children [
    Shape {{
      appearance Appearance {{ material Material {{ diffuseColor {r} {g} {b} emissiveColor {r} {g} {b} }} }}
      geometry IndexedLineSet {{
        coord Coordinate {{ point [ {points} ] }}
        coordIndex [ {idx} ]
      }}
    }}
  ]
}}
"""


class SentinelEscapeEnv(gym.Env):
    """Robot must touch the checkpoint, then reach the exit, without being seen."""

    metadata = {"render_modes": []}

    def __init__(self, robot: Any, cfg: Optional[EnvConfig] = None):
        super().__init__()
        self.robot = robot
        self.cfg = cfg or EnvConfig()
        a, s = self.cfg.arena, self.cfg.sentinels
        if not 0 <= s.num_sentinels <= s.max_sentinels:
            raise ValueError("num_sentinels must be between 0 and max_sentinels")
        if not 0 <= a.encounter_start_probability <= 1:
            raise ValueError("encounter_start_probability must be in [0, 1]")
        self.sentinel_ids = list(range(s.num_sentinels)) if s.active_ids is None else list(s.active_ids)
        if (len(set(self.sentinel_ids)) != len(self.sentinel_ids)
                or any(i < 0 or i >= s.num_sentinels for i in self.sentinel_ids)):
            raise ValueError("active_ids must be distinct IDs in the configured sentinel population")
        # Keep the full population's RNG draws, even when only a subset is active.
        # Thus a given seed gives S1 the same starting phase in isolated/full runs.
        self._population = [WaypointSentinel(s.routes[i % len(s.routes)], s.speed,
                            slowdown_distance=s.slowdown_distance, turn_speed=s.turn_speed,
                            stop_duration=s.stop_duration)
                            for i in range(s.num_sentinels)]

        self.basic_ts = int(robot.getBasicTimeStep())
        self.control_ms = max(self.basic_ts, self.cfg.control_period_ms)
        self.dt = self.control_ms / 1000.0

        # --- devices -------------------------------------------------------
        self.left_motor = robot.getDevice("left wheel motor")
        self.right_motor = robot.getDevice("right wheel motor")
        for m in (self.left_motor, self.right_motor):
            m.setPosition(float("inf"))
            m.setVelocity(0.0)
        self.ir = [robot.getDevice(f"ps{i}") for i in range(NUM_IR_SENSORS)]
        for sensor in self.ir:
            sensor.enable(self.basic_ts)

        # --- supervisor handles -------------------------------------------
        self.self_node = robot.getSelf()
        self.trans_field = self.self_node.getField("translation")
        self.rot_field = self.self_node.getField("rotation")
        self.spawn_z = self.trans_field.getSFVec3f()[2]

        self._place_node(self._ensure_node("CHECKPOINT", pad_vrml("CHECKPOINT", a.checkpoint_radius, (0.1, 0.8, 0.2))), a.checkpoint, 0.0005)
        self._place_node(self._ensure_node("EXIT", pad_vrml("EXIT", a.exit_radius, (0.1, 0.3, 0.9))), a.exit, 0.0005)

        # Obstacles: created once, then left in place (they are static).
        h = a.obstacle_height
        for i, (cx, cy, sx, sy) in enumerate(a.obstacles):
            name = f"OBSTACLE_{i}"
            self._place_node(self._ensure_node(name, obstacle_vrml(name, sx, sy, h)), (cx, cy), h / 2)
        for i in range(len(a.obstacles), MAX_OBSTACLES):
            node = robot.getFromDef(f"OBSTACLE_{i}")
            if node is not None:
                self._place_node(node, (0.0, 0.0), -5.0)

        # Progress metric for the reward (path around obstacles, or straight line).
        self._path = {}
        if self.cfg.rewards.path_progress and a.obstacles:
            for goal in (a.checkpoint, a.exit):
                self._path[tuple(goal)] = PathDistance(goal, a.half_size, a.obstacles, margin=self.cfg.rewards.path_margin)

        self.sentinels: List[WaypointSentinel] = []
        self.sentinel_nodes = []
        for i in self.sentinel_ids:
            self.sentinels.append(self._population[i])
            name = f"SENTINEL_{i}"
            self.sentinel_nodes.append(
                self._ensure_node(name, sentinel_vrml(name, s.detection_range, s.detection_half_angle))
            )
        # Hide sentinels that exist in the world file but are not active.
        for i in set(range(s.max_sentinels)) - set(self.sentinel_ids):
            node = robot.getFromDef(f"SENTINEL_{i}")
            if node is not None:
                self._place_node(node, (0.0, 0.0), -5.0)

        # --- spaces --------------------------------------------------------
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        lidar_cfg = self.cfg.lidar
        if self.cfg.rewards.clearance_penalty != 0.0 and not lidar_cfg.enabled:
            raise ValueError("rewards.clearance_penalty needs lidar.enabled (it is a lidar measurement)")
        if lidar_cfg.enabled and (lidar_cfg.num_rays < 1 or lidar_cfg.max_range <= 0):
            raise ValueError("lidar needs num_rays >= 1 and max_range > 0")
        obs_dim = observation_size(s.max_sentinels, lidar_cfg.num_rays if lidar_cfg.enabled else 0)
        if self.cfg.observation == "sensors":
            if not lidar_cfg.enabled:
                raise ValueError('observation "sensors" needs lidar.enabled')
            obs_dim = sensor_observation_size(lidar_cfg.num_rays)
        elif self.cfg.observation != "privileged":
            raise ValueError('observation must be "privileged" or "sensors"')
        self._lidar_draw = None
        if lidar_cfg.enabled and lidar_cfg.draw:
            self._lidar_draw = self._setup_lidar_drawing(lidar_cfg.num_rays)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        # --- episode state -------------------------------------------------
        self.steps = 0
        self.checkpoint_reached = False
        self.prev_target_dist = 0.0
        self.prev_wall_closeness = 0.0

    # ------------------------------------------------------------------ #
    # Webots helpers
    # ------------------------------------------------------------------ #
    def _ensure_node(self, def_name: str, vrml: str):
        node = self.robot.getFromDef(def_name)
        if node is None:
            self.robot.getRoot().getField("children").importMFNodeFromString(-1, vrml)
            node = self.robot.getFromDef(def_name)
        return node

    @staticmethod
    def _place_node(node, xy: Vec2, z: float, heading: Optional[float] = None) -> None:
        node.getField("translation").setSFVec3f([float(xy[0]), float(xy[1]), float(z)])
        if heading is not None:
            node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, float(heading)])

    def _sim_step(self) -> None:
        if self.robot.step(self.control_ms) == -1:
            raise SimulationEnded("Webots simulation ended")

    def _robot_pose(self) -> Tuple[Vec2, float]:
        p = self.self_node.getPosition()
        r = self.self_node.getOrientation()  # 3x3 row-major
        return (p[0], p[1]), math.atan2(r[3], r[0])

    def _ir_values(self) -> List[float]:
        return [s.getValue() for s in self.ir]

    def _setup_lidar_drawing(self, num_rays: int):
        """Create (once) the line sets that show the lidar in the 3D view; return their point fields."""

        def points_field(def_name, num_lines, rgb):
            pose = self._ensure_node(def_name, line_set_vrml(def_name, num_lines, rgb))
            shape = pose.getField("children").getMFNode(0)
            coord = shape.getField("geometry").getSFNode().getField("coord").getSFNode()
            return coord.getField("point")

        front_lines = 2 + LIDAR_FRONT_ARC
        return {
            "hit": points_field("LIDAR_HIT", num_rays, (0.1, 0.45, 1.0)),  # ray hit something
            "miss": points_field("LIDAR_MISS", num_rays, (0.75, 0.85, 1.0)),  # nothing within range
            "front": points_field("LIDAR_FRONT", front_lines, (1.0, 0.5, 0.0)),  # clearance sector
        }

    def _draw_lidar(self, xy: Vec2, heading: float, distances) -> None:
        """Move the drawn rays to the current scan (hit rays blue, free rays light blue)."""
        z = LIDAR_DRAW_Z
        origin = [float(xy[0]), float(xy[1]), z]
        max_range = self.cfg.lidar.max_range
        for i, (rel, d) in enumerate(zip(lidar_angles(len(distances)), distances)):
            a = heading + rel
            end = [float(xy[0] + d * math.cos(a)), float(xy[1] + d * math.sin(a)), z]
            hit = d < max_range - 1e-6
            # Each ray lives in both sets; the set it does not belong to gets a zero-length line.
            self._lidar_draw["hit"].setMFVec3f(2 * i, origin)
            self._lidar_draw["hit"].setMFVec3f(2 * i + 1, end if hit else origin)
            self._lidar_draw["miss"].setMFVec3f(2 * i, origin)
            self._lidar_draw["miss"].setMFVec3f(2 * i + 1, origin if hit else end)
        r = self.cfg.rewards
        reach, half = r.clearance_distance, r.clearance_half_angle

        def at(angle):
            return [float(xy[0] + reach * math.cos(angle)), float(xy[1] + reach * math.sin(angle)), z]

        front = self._lidar_draw["front"]
        front.setMFVec3f(0, origin)
        front.setMFVec3f(1, at(heading - half))
        front.setMFVec3f(2, origin)
        front.setMFVec3f(3, at(heading + half))
        for k in range(LIDAR_FRONT_ARC):
            a0 = heading - half + 2 * half * k / LIDAR_FRONT_ARC
            a1 = heading - half + 2 * half * (k + 1) / LIDAR_FRONT_ARC
            front.setMFVec3f(4 + 2 * k, at(a0))
            front.setMFVec3f(5 + 2 * k, at(a1))

    def _sync_sentinel_nodes(self) -> None:
        for sentinel, node in zip(self.sentinels, self.sentinel_nodes):
            self._place_node(node, sentinel.position, 0.0, sentinel.heading)

    # ------------------------------------------------------------------ #
    # Episode logic
    # ------------------------------------------------------------------ #
    def _progress_dist(self, xy: Vec2) -> float:
        """Distance to the current target used by the progress reward."""
        field = self._path.get(tuple(self.target))
        return field(xy) if field is not None else distance(xy, self.target)

    @property
    def target(self) -> Vec2:
        return self.cfg.arena.exit if self.checkpoint_reached else self.cfg.arena.checkpoint

    def _wall_closeness(self, xy: Vec2) -> float:
        a = self.cfg.arena
        return wall_closeness(xy, a.half_size, a.obstacles, self.cfg.rewards.wall_approach_distance)

    def _spawn_pose(self) -> Tuple[Vec2, float]:
        a = self.cfg.arena
        if a.encounter_start_probability > 0 and self.np_random.random() < a.encounter_start_probability:
            # Approach from the hidden side of the bottom wall, before the checkpoint.
            self.encounter_start = True
            return (float(self.np_random.uniform(-0.35, -0.18)),
                    float(self.np_random.uniform(-0.70, -0.48))), float(
                        self.np_random.uniform(math.pi / 2 - 0.35, math.pi / 2 + 0.35))
        if a.randomize_spawn:
            # TODO (final goal): sample a free spot far from checkpoint/exit/sentinels.
            h = a.half_size - 0.15
            xy = tuple(self.np_random.uniform(-h, h, size=2))
            return (float(xy[0]), float(xy[1])), float(self.np_random.uniform(-math.pi, math.pi))
        return a.spawn, a.spawn_heading

    def _observe(self) -> np.ndarray:
        xy, heading = self._robot_pose()
        slots = [None] * self.cfg.sentinels.max_sentinels
        for i, s in zip(self.sentinel_ids, self.sentinels):
            slots[i] = (s.position, s.heading)
        lidar = None
        if self.cfg.lidar.enabled:
            lidar = cast_lidar(xy, heading, self.cfg.lidar, self.cfg.arena.half_size,
                               self.cfg.arena.obstacles, [s.position for s in self.sentinels],
                               self.np_random)
            if self._lidar_draw is not None:
                self._draw_lidar(xy, heading, lidar * self.cfg.lidar.max_range)
        self.last_lidar = lidar
        if self.cfg.observation == "sensors":
            arena = self.cfg.arena
            # The exact pose only simulates the signal of each goal, which the robot would measure.
            return build_sensor_observation(
                self._ir_values(),
                to_robot_frame(xy, heading, arena.checkpoint),
                to_robot_frame(xy, heading, arena.exit),
                self.checkpoint_reached,
                lidar,
                arena.half_size,
            )
        return build_observation(
            self._ir_values(),
            xy,
            heading,
            self.target,
            self.checkpoint_reached,
            slots,
            self.cfg.sentinels.max_sentinels,
            self.cfg.arena.half_size,
            lidar,
        )

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        phases = (options or {}).get("sentinel_phases", {})
        if any(i not in range(len(self._population)) or not 0 <= phase < 1
               for i, phase in phases.items()):
            raise ValueError("sentinel_phases maps population IDs to fractions in [0, 1)")
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

        self.encounter_start = False
        spawn_xy, spawn_heading = self._spawn_pose()
        self.trans_field.setSFVec3f([spawn_xy[0], spawn_xy[1], self.spawn_z])
        self.rot_field.setSFRotation([0.0, 0.0, 1.0, spawn_heading])
        self.self_node.resetPhysics()

        for i, sentinel in enumerate(self._population):
            start = 0.0
            if self.cfg.sentinels.random_start_phase:
                start = float(self.np_random.uniform(0.0, sentinel.loop_length))
            if i in phases:
                start = phases[i] * sentinel.loop_length
            sentinel.reset(start)
        if self.encounter_start:
            # Only accept local starts outside every active vision cone.
            for _ in range(100):
                if not any(can_see(s.position, s.heading, spawn_xy,
                                   self.cfg.sentinels.detection_range,
                                   self.cfg.sentinels.detection_half_angle,
                                   self.cfg.arena.obstacles) for s in self.sentinels):
                    break
                for sentinel in self._population:
                    sentinel.reset(float(self.np_random.uniform(0, sentinel.loop_length)))
            else:
                raise RuntimeError("Could not sample a safe encounter start")
        self._sync_sentinel_nodes()

        self._sim_step()  # let Webots apply the new poses

        self.steps = 0
        self.checkpoint_reached = False
        xy, _ = self._robot_pose()
        self.prev_target_dist = self._progress_dist(xy)
        self.prev_wall_closeness = self._wall_closeness(xy)
        return self._observe(), {"encounter_start": self.encounter_start}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        vmax = self.cfg.max_wheel_speed
        wheel_commands = [float(a[0]) * vmax, float(a[1]) * vmax]
        self.left_motor.setVelocity(wheel_commands[0])
        self.right_motor.setVelocity(wheel_commands[1])

        for sentinel in self.sentinels:
            sentinel.step(self.dt)
        self._sync_sentinel_nodes()

        self._sim_step()
        self.steps += 1

        arena, s_cfg = self.cfg.arena, self.cfg.sentinels
        xy, heading = self._robot_pose()

        reached_checkpoint = False
        if not self.checkpoint_reached and distance(xy, arena.checkpoint) <= arena.checkpoint_radius:
            self.checkpoint_reached = True
            reached_checkpoint = True
            # Switch target: restart progress shaping from the new target distance.
            self.prev_target_dist = self._progress_dist(xy)

        target_dist = self._progress_dist(xy)
        reached_exit = self.checkpoint_reached and distance(xy, self.target) <= arena.exit_radius
        walls = arena.obstacles
        detected_by = [i for i, s in zip(self.sentinel_ids, self.sentinels)
                       if can_see(s.position, s.heading, xy, s_cfg.detection_range,
                                  s_cfg.detection_half_angle, walls)]
        detected = bool(detected_by)
        r_cfg = self.cfg.rewards
        danger = max(
            (danger_level(s.position, s.heading, xy, r_cfg.danger_range, r_cfg.danger_half_angle, walls)
             for s in self.sentinels),
            default=0.0,
        )
        ir_values = self._ir_values()
        ir_max_normalized = max(ir_values) / IR_MAX_VALUE
        front_ir_normalized = max(ir_values[0], ir_values[7]) / IR_MAX_VALUE
        contact_mode = self.cfg.wall_penalty_mode == "contact"
        # The IR flag is always reported, but in contact mode it does not enter the reward.
        near_wall = wall_penalty_trigger(ir_values, a, self.cfg.wall_ir_threshold,
                                         "legacy" if contact_mode else self.cfg.wall_penalty_mode)
        body_contact = touches_wall(xy, arena.half_size, walls)
        collided = body_contact and self.cfg.rewards.collision_penalty != 0.0
        clearance = 0.0
        if self.cfg.lidar.enabled:
            clearance = front_clearance(xy, heading, arena.half_size, walls,
                                        r_cfg.clearance_distance, r_cfg.clearance_half_angle)

        closeness = self._wall_closeness(xy)
        events = StepEvents(
            prev_target_dist=self.prev_target_dist,
            target_dist=target_dist,
            reached_checkpoint=reached_checkpoint,
            reached_exit=reached_exit,
            detected=detected,
            near_wall=near_wall and not contact_mode,
            danger=danger,
            front_clearance=clearance,
            body_contact=body_contact and contact_mode,
            wall_approach=closeness - self.prev_wall_closeness,
            collided=collided,
        )
        self.prev_wall_closeness = closeness
        reward, terminated = compute_reward(events, self.cfg.rewards)
        self.prev_target_dist = target_dist
        truncated = (not terminated) and self.steps >= self.cfg.max_episode_steps

        info = {
            "is_success": bool(reached_exit and not detected and not collided),
            "collided": bool(collided and not detected),
            "detected": bool(detected),
            "detected_by": detected_by,
            "detected_states": {str(i): s.state for i, s in zip(self.sentinel_ids, self.sentinels)
                                if i in detected_by},
            "encounter_start": self.encounter_start,
            "checkpoint_reached": bool(self.checkpoint_reached),
            "steps": self.steps,
            "wheel_commands_rad_s": wheel_commands,
            "ir_max_normalized": float(ir_max_normalized),
            "front_ir_normalized": float(front_ir_normalized),
            "near_wall": bool(near_wall),
            "body_contact": bool(body_contact),
            "wall_closeness": closeness,
        }
        obs = self._observe()
        if self.cfg.lidar.enabled:
            info["front_clearance"] = float(clearance)
            info["lidar_min"] = float(np.min(self.last_lidar) * self.cfg.lidar.max_range)
        return obs, float(reward), bool(terminated), bool(truncated), info

    def close(self):
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)
