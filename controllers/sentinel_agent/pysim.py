"""Python simulator of the e-puck: replaces Webots for training (Webots is used to watch and confirm).

``PySupervisor`` answers the same calls as the Webots ``Supervisor`` (see the list in env.py), so
``SentinelEscapeEnv`` runs on it without any change. Observation, action, sentinels, detection and
reward are therefore the same code in both simulators. Only three things are modelled here:

* wheels: differential drive, without slip or inertia;
* walls: the body is a disc; motion into a wall is removed, so the robot slides along it. Pushing
  a wall head-on with both wheels pins it: it cannot turn until it reverses a wheel;
* infrared sensors: the lookup table of the Webots e-puck, with its noise.

The numbers were measured in Webots with a physics step of 8 ms (tools/compare_simulators.py).
The older worlds use 32 ms, where the Webots e-puck often stalls for a moment while it turns. That is
a numerical error of the coarse step, so it is not reproduced here.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from config import ArenaConfig, EnvConfig
from logic import rays_to_arena, rays_to_boxes

WHEEL_RADIUS = 0.02  # m
AXLE_LENGTH = 0.0569  # m, effective (measured); the wheels are 0.052 m apart
BODY_RADIUS = 0.0369  # m, distance from the robot centre to a wall it is pushing
SUBSTEP = 0.016  # s, integration step
# Turning while both wheels push against a wall: both slip, so they give no turning force. Only the
# lean of the robot relative to the wall helps: below PIN_ANGLE it is pinned, above it the turn
# speeds up with the angle (rad/s^2 per rad). Reversing one wheel always frees it.
PIN_ANGLE, PIN_GAIN = 0.020, 586.0

# Infrared sensors ps0..ps7: x, y (m) and direction (rad) in the robot frame.
IR_POSES = [(x, y, math.radians(a)) for x, y, a in (
    (0.030, -0.010, -17.2), (0.022, -0.025, -45.9), (0.0, -0.031, -90.0), (-0.030, -0.015, -151.5),
    (-0.030, 0.015, 151.2), (0.0, 0.031, 90.0), (0.022, 0.025, 45.8), (0.030, 0.010, 17.1))]
IR_TILT = 1.0129  # the rays point 9 degrees up, so they are a little longer than in 2D
# Dark walls reflect less, so the sensor sees them further away: distance / reflection.
IR_REFLECTION_OBSTACLE, IR_REFLECTION_ARENA = 0.38, 0.745
IR_TABLE = [(0.0, 4095.0, 0.002), (0.005, 2133.33, 0.003), (0.01, 1465.73, 0.007), (0.015, 601.46, 0.0406),
            (0.02, 383.84, 0.01472), (0.03, 234.93, 0.0241), (0.04, 158.03, 0.0287), (0.05, 120.0, 0.04225),
            (0.06, 104.09, 0.03065), (0.07, 67.19, 0.04897)]  # distance (m), value, relative noise
_IR, _IR_TABLE = np.array(IR_POSES), np.array(IR_TABLE)


class _Field:
    def __init__(self, value):
        self.value = list(value)

    def getSFVec3f(self):
        return list(self.value)

    def setSFVec3f(self, value):
        self.value = list(value)

    setSFRotation = setSFVec3f


class _Node:
    def __init__(self):
        self.translation, self.rotation = _Field((0.0, 0.0, 0.0)), _Field((0.0, 0.0, 1.0, 0.0))

    def getField(self, name):
        return {"translation": self.translation, "rotation": self.rotation}[name]

    def getPosition(self):
        return self.translation.getSFVec3f()

    def getOrientation(self):
        c, s = math.cos(self.rotation.value[3]), math.sin(self.rotation.value[3])
        return [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]

    def resetPhysics(self):
        pass


class _Motor:
    velocity = 0.0

    def setPosition(self, position):
        pass

    def setVelocity(self, velocity):
        self.velocity = velocity


class _InfraredSensor:
    def __init__(self, sim, index):
        self.sim, self.index = sim, index

    def enable(self, period):
        pass

    def getValue(self):
        return self.sim.infrared(self.index)


class PySupervisor:
    """Stands in for the Webots Supervisor. ``arena`` is read live, so a new room needs no extra call."""

    def __init__(self, arena: Optional[ArenaConfig] = None, seed: int = 0):
        self.arena = arena or ArenaConfig()
        self.rng = np.random.default_rng(seed)
        self.robot = _Node()
        self.nodes = {}
        self._infrared = None
        self._reset_motion()
        self.robot.resetPhysics = self._reset_motion  # env.reset() calls it after moving the robot
        self.left, self.right = _Motor(), _Motor()
        self.devices = {"left wheel motor": self.left, "right wheel motor": self.right}
        self.devices.update({f"ps{i}": _InfraredSensor(self, i) for i in range(len(IR_POSES))})

    # --- calls used by SentinelEscapeEnv -------------------------------
    def getBasicTimeStep(self):
        return 8

    def getSelf(self):
        return self.robot

    def getDevice(self, name):
        return self.devices[name]

    def getFromDef(self, name):
        return self.nodes.get(name)

    def getRoot(self):
        return self

    def getField(self, name):
        return self

    def importMFNodeFromString(self, position, vrml):
        self.nodes[vrml.split("DEF ")[1].split()[0]] = _Node()  # only its pose matters here

    def step(self, milliseconds):
        x, y, z = self.robot.translation.value
        heading = self.robot.rotation.value[3]
        seconds = milliseconds / 1000.0
        n = max(1, round(seconds / SUBSTEP))
        dt = seconds / n
        forward = WHEEL_RADIUS * (self.left.velocity + self.right.velocity) / 2 * dt
        for _ in range(n):
            self._update_turn_rate(heading, dt)
            turn = self._turn_rate * dt
            middle = heading + turn / 2
            x, y = self._push_out(x + forward * math.cos(middle), y + forward * math.sin(middle))
            heading += turn
        self._infrared = None
        self.robot.translation.value = [x, y, z]
        self.robot.rotation.value = [0.0, 0.0, 1.0, math.remainder(heading, 2 * math.pi)]
        return 0

    # --- physics -------------------------------------------------------
    def _reset_motion(self) -> None:
        self._turn_rate = 0.0  # rad/s
        self._wall = None  # axis (x, y) that points into the wall being pushed

    def _update_turn_rate(self, heading: float, dt: float) -> None:
        left, right = self.left.velocity, self.right.velocity
        wanted = WHEEL_RADIUS * (right - left) / AXLE_LENGTH
        if self._wall is not None:
            wx, wy = self._wall
            into = math.cos(heading) * wx + math.sin(heading) * wy
            if into * left >= 0 and into * right >= 0 and abs(into) > 1e-9 and (left or right):
                angle = abs(math.atan2(math.sin(heading) * wx - math.cos(heading) * wy, abs(into)))
                target = wanted if angle > PIN_ANGLE else 0.0
                change = PIN_GAIN * abs(angle - PIN_ANGLE) * dt
                self._turn_rate += min(max(target - self._turn_rate, -change), change)
                return
        self._turn_rate = wanted

    def _push_out(self, x: float, y: float):
        """Move the body out of the walls, keeping the motion along them."""
        limit = self.arena.half_size - BODY_RADIUS
        self._wall = None
        for _ in range(4):  # a few passes solve corners, where two walls push at once
            if abs(x) > limit:
                x = math.copysign(limit, x)
                self._wall = (math.copysign(1.0, x), 0.0)
            if abs(y) > limit:
                y = math.copysign(limit, y)
                self._wall = (0.0, math.copysign(1.0, y))
            moved = False
            for cx, cy, sx, sy in self.arena.obstacles:
                px, py = x - cx, y - cy
                hx, hy = sx / 2, sy / 2
                if abs(px) >= hx + BODY_RADIUS or abs(py) >= hy + BODY_RADIUS:
                    continue
                qx, qy = min(max(px, -hx), hx), min(max(py, -hy), hy)
                gap = math.hypot(px - qx, py - qy)
                if gap >= BODY_RADIUS:
                    continue
                if gap > 1e-9:
                    # Webots limits the wheels' grip separately along x and y. The axis that takes more
                    # of the wall's push slips, the other one keeps its motion. On a flat wall this is
                    # plain sliding; around a corner it makes the robot slower than a free slide.
                    if abs(px - qx) >= abs(py - qy):
                        x = cx + qx + math.copysign(math.sqrt(BODY_RADIUS ** 2 - (py - qy) ** 2), px - qx)
                        self._wall = (-math.copysign(1.0, px - qx), 0.0)
                    else:
                        y = cy + qy + math.copysign(math.sqrt(BODY_RADIUS ** 2 - (px - qx) ** 2), py - qy)
                        self._wall = (0.0, -math.copysign(1.0, py - qy))
                elif hx - abs(px) < hy - abs(py):  # centre inside the box: leave by the nearest side
                    x = cx + math.copysign(hx + BODY_RADIUS, px)
                else:
                    y = cy + math.copysign(hy + BODY_RADIUS, py)
                moved = True
            if not moved:
                break
        return x, y

    def infrared(self, index: int) -> float:
        if self._infrared is None:  # one measurement per step, however many times it is read
            self._infrared = self._measure_infrared()
        return float(self._infrared[index])

    def _measure_infrared(self) -> np.ndarray:
        x, y, _ = self.robot.translation.value
        heading = self.robot.rotation.value[3]
        c, s = math.cos(heading), math.sin(heading)
        a = heading + _IR[:, 2]
        ray = (x + c * _IR[:, 0] - s * _IR[:, 1], y + s * _IR[:, 0] + c * _IR[:, 1], np.cos(a), np.sin(a))
        arena, box = rays_to_arena(*ray, self.arena.half_size), rays_to_boxes(*ray, self.arena.obstacles)
        distance = IR_TILT * np.where(box < arena, box / IR_REFLECTION_OBSTACLE, arena / IR_REFLECTION_ARENA)
        value = np.interp(distance, _IR_TABLE[:, 0], _IR_TABLE[:, 1])
        noise = np.interp(distance, _IR_TABLE[:, 0], _IR_TABLE[:, 2])
        return np.clip(value * (1.0 + noise * self.rng.standard_normal(len(_IR))), 0.0, 4095.0)


def make_python_env(cfg: EnvConfig, seed: int = 0):
    """The same environment as in Webots, running on the Python simulator."""
    from env import SentinelEscapeEnv

    return SentinelEscapeEnv(PySupervisor(cfg.arena, seed), cfg)
