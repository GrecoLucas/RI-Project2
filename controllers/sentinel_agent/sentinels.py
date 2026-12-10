"""Sentinel behaviours.

For the intermediate goals a sentinel simply patrols a fixed, looping list of
waypoints with configurable braking and gradual turns (kinematic motion, no physics). Future behaviours
(random routes, chasing, learned policies, "personalities") should implement
the same small interface: ``reset()``, ``step(dt, ...)``, ``position``,
``heading``.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vec2 = Tuple[float, float]


class WaypointSentinel:
    """Patrol a closed route with optional braking, stops and gradual turns."""

    def __init__(self, waypoints: Sequence[Vec2], speed: float, *,
                 slowdown_distance: float = 0.0, turn_speed: float = math.pi / 3,
                 stop_duration: float = 0.3):
        if len(waypoints) < 2:
            raise ValueError("A patrol route needs at least two waypoints")
        self.waypoints: List[Vec2] = [tuple(map(float, w)) for w in waypoints]
        self.speed = float(speed)
        self.slowdown_distance = float(slowdown_distance)
        self.turn_speed = float(turn_speed)
        self.stop_duration = float(stop_duration)
        if (not all(math.isfinite(v) for v in (self.speed, self.slowdown_distance,
                                                self.turn_speed, self.stop_duration))
                or self.speed < 0 or self.slowdown_distance < 0
                or self.turn_speed <= 0 or self.stop_duration < 0):
            raise ValueError("Invalid patrol speed, slowdown distance, turn speed or stop duration")
        if any(math.dist(a, b) <= 1e-12 for a, b in
               zip(self.waypoints, self.waypoints[1:] + self.waypoints[:1])):
            raise ValueError("Consecutive patrol waypoints must be distinct")
        self.reset()

    @property
    def loop_length(self) -> float:
        """Length of one full lap of the (closed) route, in metres."""
        n = len(self.waypoints)
        return sum(
            math.hypot(self.waypoints[(i + 1) % n][0] - self.waypoints[i][0],
                       self.waypoints[(i + 1) % n][1] - self.waypoints[i][1])
            for i in range(n)
        )

    def reset(self, start_distance: float = 0.0) -> None:
        """Place the sentinel ``start_distance`` metres along the route in motion.

        ``start_distance`` lets the environment start a sentinel at any point of its
        (fixed) route, e.g. a random point each episode.
        """
        if not math.isfinite(start_distance) or start_distance < 0:
            raise ValueError("start_distance must be finite and nonnegative")
        remaining = start_distance % self.loop_length
        self._next = 1
        self.position = self.waypoints[0]
        while remaining >= math.dist(self.position, self.waypoints[self._next]):
            remaining -= math.dist(self.position, self.waypoints[self._next])
            self.position = self.waypoints[self._next]
            self._next = (self._next + 1) % len(self.waypoints)
        origin = self.position
        target = self.waypoints[self._next]
        length = math.dist(origin, target)
        self.heading = self._bearing_to(target)
        self.position = (origin[0] + remaining / length * (target[0] - origin[0]),
                         origin[1] + remaining / length * (target[1] - origin[1]))
        self.state = "moving"
        self._pause_left = 0.0
        self._turn_left = 0.0
        self._motion_time = 0.0
        if self.slowdown_distance and self.speed:
            lo, hi = 0.0, self._profile()[0]
            for _ in range(50):
                mid = (lo + hi) / 2
                if self._travel(mid)[0] < remaining:
                    lo = mid
                else:
                    hi = mid
            self._motion_time = (lo + hi) / 2
        self.current_speed = self._travel(self._motion_time)[1] if self.slowdown_distance else self.speed

    def _bearing_to(self, p: Vec2) -> float:
        return math.atan2(p[1] - self.position[1], p[0] - self.position[0])

    def _legacy_step(self, dt: float) -> None:
        """Advance ``speed * dt`` metres along the route (may pass several waypoints)."""
        remaining = self.speed * dt
        while remaining > 1e-12:
            target = self.waypoints[self._next]
            dx, dy = target[0] - self.position[0], target[1] - self.position[1]
            seg = math.hypot(dx, dy)
            if seg <= remaining:
                self.position = target
                remaining -= seg
                self._next = (self._next + 1) % len(self.waypoints)
                self.heading = self._bearing_to(self.waypoints[self._next])
            else:
                self.position = (
                    self.position[0] + dx / seg * remaining,
                    self.position[1] + dy / seg * remaining,
                )
                self.heading = math.atan2(dy, dx)
                remaining = 0.0

    def _profile(self):
        length = math.dist(self.waypoints[(self._next - 1) % len(self.waypoints)],
                           self.waypoints[self._next])
        acceleration = self.speed ** 2 / (2 * self.slowdown_distance)
        ramp_distance = min(self.slowdown_distance, length / 2)
        peak = math.sqrt(2 * acceleration * ramp_distance)
        ramp_time = peak / acceleration
        cruise_time = max(0.0, length - 2 * ramp_distance) / peak
        return 2 * ramp_time + cruise_time, ramp_time, cruise_time, acceleration, peak, length

    def _travel(self, t):
        if not self.speed:
            return 0.0, 0.0
        total, ramp, cruise, acceleration, peak, length = self._profile()
        if t < ramp:
            return 0.5 * acceleration * t * t, acceleration * t
        if t <= ramp + cruise:
            return 0.5 * acceleration * ramp * ramp + peak * (t - ramp), peak
        left = max(0.0, total - t)
        return length - 0.5 * acceleration * left * left, acceleration * left

    def step(self, dt: float) -> None:
        """Move, brake to rest, pause, turn in place, then accelerate again.

        slowdown_distance=0 preserves the original instantaneous-turn behavior.
        Otherwise motion uses an exact trapezoidal speed profile, including a
        triangular profile for short segments. Large dt can cross multiple states.
        """
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        if not self.speed or dt == 0:
            return
        if not self.slowdown_distance:
            self._legacy_step(dt)
            return
        while dt > 1e-12:
            if self.state == "moving":
                total = self._profile()[0]
                used = min(dt, total - self._motion_time)
                self._motion_time += used
                dt -= used
                travelled, self.current_speed = self._travel(self._motion_time)
                origin = self.waypoints[(self._next - 1) % len(self.waypoints)]
                target = self.waypoints[self._next]
                length = math.dist(origin, target)
                self.position = (origin[0] + (target[0] - origin[0]) * travelled / length,
                                 origin[1] + (target[1] - origin[1]) * travelled / length)
                if total - self._motion_time < 1e-12:
                    self.position = target
                    self.current_speed = 0.0
                    self._next = (self._next + 1) % len(self.waypoints)
                    desired = self._bearing_to(self.waypoints[self._next])
                    angle = (desired - self.heading + math.pi) % (2 * math.pi) - math.pi
                    # Exact U-turns always turn counterclockwise.
                    self._turn_left = math.pi if abs(abs(angle) - math.pi) < 1e-10 else angle
                    self._target_heading = desired
                    self._pause_left = self.stop_duration
                    self.state = "stopped"
            elif self.state == "stopped":
                used = min(dt, self._pause_left)
                dt -= used
                self._pause_left -= used
                if self._pause_left < 1e-12:
                    self.state = "turning"
            else:
                used = min(dt, abs(self._turn_left) / self.turn_speed)
                angle = math.copysign(self.turn_speed * used, self._turn_left)
                self.heading = (self.heading + angle + math.pi) % (2 * math.pi) - math.pi
                self._turn_left -= angle
                dt -= used
                if abs(self._turn_left) < 1e-12:
                    self.heading = self._target_heading
                    self.state = "moving"
                    self._motion_time = 0.0
