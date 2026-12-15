"""Pure (Webots-free) logic: geometry, detection, observation and reward.

Nothing in this module imports Webots, so it can be unit-tested with plain
pytest (see ``tests/test_logic.py``).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from config import RewardConfig

Vec2 = Tuple[float, float]
Box = Tuple[float, float, float, float]  # centre x, centre y, size x, size y

NUM_IR_SENSORS = 8
IR_MAX_VALUE = 4096.0  # e-puck proximity sensors return roughly 0..4095
ROBOT_RADIUS = 0.037  # m, e-puck body
CONTACT_MARGIN = 0.005  # m, a gap smaller than this counts as touching
SENTINEL_SLOT_SIZE = 5  # present flag, dx, dy, sin(rel heading), cos(rel heading)


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def distance(a: Vec2, b: Vec2) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def to_robot_frame(robot_xy: Vec2, robot_heading: float, point_xy: Vec2) -> Vec2:
    """Express a world point in the robot frame (x forward, y left)."""
    dx = point_xy[0] - robot_xy[0]
    dy = point_xy[1] - robot_xy[1]
    c, s = math.cos(robot_heading), math.sin(robot_heading)
    return (c * dx + s * dy, -s * dx + c * dy)


def in_fov_cone(
    observer_xy: Vec2,
    observer_heading: float,
    target_xy: Vec2,
    max_range: float,
    half_angle: float,
) -> bool:
    """True if ``target_xy`` lies inside the observer's vision cone.

    Obstacles are ignored here; use ``can_see`` for the check with line of sight.
    """
    d = distance(observer_xy, target_xy)
    if d > max_range:
        return False
    if d < 1e-9:
        return True
    bearing = math.atan2(target_xy[1] - observer_xy[1], target_xy[0] - observer_xy[0])
    return abs(wrap_angle(bearing - observer_heading)) <= half_angle


def segment_hits_box(a: Vec2, b: Vec2, box: Box) -> bool:
    """True if the segment a-b crosses the axis-aligned box (slab / Liang-Barsky test)."""
    cx, cy, sx, sy = box
    lo = (cx - sx / 2.0, cy - sy / 2.0)
    hi = (cx + sx / 2.0, cy + sy / 2.0)
    t0, t1 = 0.0, 1.0
    for k in range(2):
        d = b[k] - a[k]
        if abs(d) < 1e-12:
            if a[k] < lo[k] or a[k] > hi[k]:
                return False
            continue
        ta, tb = (lo[k] - a[k]) / d, (hi[k] - a[k]) / d
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return False
    return True


def line_of_sight(a: Vec2, b: Vec2, obstacles: Optional[Sequence[Box]] = None) -> bool:
    """True if no obstacle blocks the straight line between a and b."""
    return not any(segment_hits_box(a, b, box) for box in (obstacles or ()))


def can_see(
    observer_xy: Vec2,
    observer_heading: float,
    target_xy: Vec2,
    max_range: float,
    half_angle: float,
    obstacles: Optional[Sequence[Box]] = None,
) -> bool:
    """Vision cone check plus line of sight (obstacles hide the target)."""
    return in_fov_cone(observer_xy, observer_heading, target_xy, max_range, half_angle) and line_of_sight(
        observer_xy, target_xy, obstacles
    )


def sensor_observation_size(lidar_rays: int) -> int:
    return NUM_IR_SENSORS + 3 + 3 + 1 + lidar_rays


def build_sensor_observation(
    ir_values: Sequence[float],
    checkpoint_from_robot: Vec2,
    exit_from_robot: Vec2,
    checkpoint_reached: bool,
    lidar: Sequence[float],
    arena_half_size: float,
) -> np.ndarray:
    """Stage 3c: only what the robot could measure. Neither its own pose nor a sentinel is an argument.

    Infrared (0..1) | checkpoint, exit: distance, sin and cos of the direction | checkpoint reached | lidar.
    The goals are given in the robot frame, as a signal from each of them would be measured.
    """
    diag = 2.0 * math.sqrt(2.0) * arena_half_size
    obs = np.clip(np.asarray(ir_values, dtype=np.float64) / IR_MAX_VALUE, 0.0, 1.0).tolist()
    for x, y in (checkpoint_from_robot, exit_from_robot):
        bearing = math.atan2(y, x)
        obs.extend([math.hypot(x, y) / diag, math.sin(bearing), math.cos(bearing)])
    obs.append(1.0 if checkpoint_reached else 0.0)
    obs.extend(float(v) for v in lidar)
    return np.asarray(obs, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Virtual lidar (stage 3): 2D ray casting against walls, obstacles and sentinels
# --------------------------------------------------------------------------- #
def ray_box_distance(origin: Vec2, angle: float, box: Box) -> float:
    """Distance along the ray (origin, angle) to the axis-aligned box, ``inf`` if missed.

    Slab test, like ``segment_hits_box``. An origin inside the box returns 0.
    """
    cx, cy, sx, sy = box
    lo = (cx - sx / 2.0, cy - sy / 2.0)
    hi = (cx + sx / 2.0, cy + sy / 2.0)
    d = (math.cos(angle), math.sin(angle))
    t0, t1 = 0.0, math.inf
    for k in range(2):
        if abs(d[k]) < 1e-12:
            if origin[k] < lo[k] or origin[k] > hi[k]:
                return math.inf
            continue
        ta, tb = (lo[k] - origin[k]) / d[k], (hi[k] - origin[k]) / d[k]
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return math.inf
    return t0


def ray_circle_distance(origin: Vec2, angle: float, centre: Vec2, radius: float) -> float:
    """Distance along the ray to a circle (e.g. a sentinel body), ``inf`` if missed."""
    dx, dy = math.cos(angle), math.sin(angle)
    ox, oy = origin[0] - centre[0], origin[1] - centre[1]
    b = ox * dx + oy * dy
    c = ox * ox + oy * oy - radius * radius
    if c <= 0.0:
        return 0.0  # origin inside the circle
    disc = b * b - c
    if disc < 0.0:
        return math.inf
    t = -b - math.sqrt(disc)
    return t if t >= 0.0 else math.inf


def ray_arena_distance(origin: Vec2, angle: float, half_size: float) -> float:
    """Distance along the ray to the inner face of the square arena walls (+-half_size)."""
    best = math.inf
    for k, d in enumerate((math.cos(angle), math.sin(angle))):
        if abs(d) < 1e-12:
            continue
        wall = half_size if d > 0 else -half_size
        best = min(best, max(0.0, (wall - origin[k]) / d))
    return best


def rays_to_arena(ox, oy, dx, dy, half_size: float) -> np.ndarray:
    """``ray_arena_distance`` for many rays at once (origins and unit directions)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(np.abs(dx) < 1e-12, np.inf, np.maximum(0.0, (np.copysign(half_size, dx) - ox) / dx))
        ty = np.where(np.abs(dy) < 1e-12, np.inf, np.maximum(0.0, (np.copysign(half_size, dy) - oy) / dy))
    return np.minimum(tx, ty)


def rays_to_boxes(ox, oy, dx, dy, boxes: Optional[Sequence[Box]]) -> np.ndarray:
    """``ray_box_distance`` to the nearest box for many rays at once (``inf`` where every box is missed)."""
    if not boxes:
        return np.full(np.shape(dx), np.inf)
    b = np.asarray(boxes, dtype=np.float64)[:, :, None]
    # A ray parallel to a side gets a tiny slope instead: same result, no division by zero.
    dx = np.where(np.abs(dx) < 1e-12, 1e-12, dx)
    dy = np.where(np.abs(dy) < 1e-12, 1e-12, dy)
    x0, x1 = (b[:, 0] - b[:, 2] / 2 - ox) / dx, (b[:, 0] + b[:, 2] / 2 - ox) / dx
    y0, y1 = (b[:, 1] - b[:, 3] / 2 - oy) / dy, (b[:, 1] + b[:, 3] / 2 - oy) / dy
    enter = np.maximum(np.maximum(np.minimum(x0, x1), np.minimum(y0, y1)), 0.0)
    leave = np.minimum(np.maximum(x0, x1), np.maximum(y0, y1))
    return np.where(enter <= leave, enter, np.inf).min(axis=0)


def rays_to_circles(ox, oy, dx, dy, centres: Optional[Sequence[Vec2]], radius: float) -> np.ndarray:
    """``ray_circle_distance`` to the nearest circle for many rays at once."""
    if not centres:
        return np.full(np.shape(dx), np.inf)
    c = np.asarray(centres, dtype=np.float64)[:, :, None]
    rx, ry = ox - c[:, 0], oy - c[:, 1]
    along, outside = rx * dx + ry * dy, rx * rx + ry * ry - radius * radius
    disc = along * along - outside
    t = -along - np.sqrt(np.maximum(disc, 0.0))
    t = np.where((disc < 0.0) | (t < 0.0), np.inf, t)
    return np.where(outside <= 0.0, 0.0, t).min(axis=0)


def wall_distance(xy: Vec2, half_size: float, obstacles: Optional[Sequence[Box]] = None) -> float:
    """Distance from a point to the nearest arena wall or obstacle, in any direction."""
    d = min(half_size - abs(xy[0]), half_size - abs(xy[1]))
    for cx, cy, sx, sy in obstacles or ():
        d = min(d, math.hypot(max(abs(xy[0] - cx) - sx / 2.0, 0.0), max(abs(xy[1] - cy) - sy / 2.0, 0.0)))
    return d


def touches_wall(xy: Vec2, half_size: float, obstacles: Optional[Sequence[Box]] = None) -> bool:
    """True if the robot body touches a wall/obstacle, from its position (not from the IR sensors)."""
    return wall_distance(xy, half_size, obstacles) <= ROBOT_RADIUS + CONTACT_MARGIN


def wall_closeness(xy: Vec2, half_size: float, obstacles: Optional[Sequence[Box]], reach: float) -> float:
    """0 when the nearest wall/obstacle is ``reach`` m or more from the robot centre, 1 at contact."""
    contact = ROBOT_RADIUS + CONTACT_MARGIN
    gap = wall_distance(xy, half_size, obstacles)
    return float(min(1.0, max(0.0, (reach - gap) / (reach - contact))))


def lidar_angles(num_rays: int) -> np.ndarray:
    """Ray angles relative to the robot heading: ray 0 straight ahead, counter-clockwise."""
    return np.arange(num_rays) * (2.0 * math.pi / num_rays)


def cast_rays(
    robot_xy: Vec2,
    robot_heading: float,
    num_rays: int,
    max_range: float,
    half_size: float,
    obstacles: Optional[Sequence[Box]] = None,
    sentinel_xys: Optional[Sequence[Vec2]] = None,
    sentinel_radius: float = 0.035,
) -> np.ndarray:
    """Raw ray distances in metres, clipped to ``max_range`` (``max_range`` = nothing hit)."""
    a = robot_heading + lidar_angles(num_rays)
    ray = (robot_xy[0], robot_xy[1], np.cos(a), np.sin(a))
    d = np.minimum(rays_to_arena(*ray, half_size), rays_to_boxes(*ray, obstacles))
    d = np.minimum(d, rays_to_circles(*ray, sentinel_xys, sentinel_radius))
    return np.minimum(d, max_range)


def cast_lidar(
    robot_xy: Vec2,
    robot_heading: float,
    lidar_cfg,
    half_size: float,
    obstacles: Optional[Sequence[Box]] = None,
    sentinel_xys: Optional[Sequence[Vec2]] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """The lidar observation: ``num_rays`` distances / max_range in [0, 1] (1 = nothing in range)."""
    raw = cast_rays(
        robot_xy, robot_heading, lidar_cfg.num_rays, lidar_cfg.max_range, half_size, obstacles,
        sentinel_xys if lidar_cfg.sees_sentinels else None, lidar_cfg.sentinel_radius,
    )
    if lidar_cfg.noise_std > 0.0 and rng is not None:
        raw = raw + rng.normal(0.0, lidar_cfg.noise_std, size=raw.shape)
    return np.clip(raw / lidar_cfg.max_range, 0.0, 1.0)


def front_clearance(
    robot_xy: Vec2,
    robot_heading: float,
    half_size: float,
    obstacles: Optional[Sequence[Box]],
    clearance_distance: float,
    half_angle: float,
    num_rays: int = 9,
) -> float:
    """How close the nearest wall/obstacle in front is, in [0, 1].

    0 when nothing is closer than ``clearance_distance`` within +-``half_angle`` of the heading,
    rising linearly to 1 at contact. Sentinels are ignored (walls only).
    """
    a = robot_heading + np.linspace(-half_angle, half_angle, num_rays)
    ray = (robot_xy[0], robot_xy[1], np.cos(a), np.sin(a))
    nearest = float(min(rays_to_arena(*ray, half_size).min(), rays_to_boxes(*ray, obstacles).min()))
    if clearance_distance <= 0.0:
        return 0.0
    return float(max(0.0, 1.0 - nearest / clearance_distance))


class PathDistance:
    """Shortest-path distance to a goal that goes AROUND the obstacles.

    Dijkstra on a 16-connected grid (``resolution`` metres per cell) where cells inside an
    obstacle inflated by ``margin`` (about the robot radius) are blocked. Used for the
    progress reward: moving around a wall counts as progress, unlike the straight-line distance.
    """

    def __init__(self, goal: Vec2, half_size: float, obstacles: Sequence[Box],
                 resolution: float = 0.02, margin: float = 0.05):
        self.half, self.res = half_size, resolution
        n = self.n = int(round(2 * half_size / resolution))
        centres = (np.arange(n) + 0.5) * resolution - half_size
        xs, ys = np.meshgrid(centres, centres, indexing="ij")
        blocked = np.zeros((n, n), dtype=bool)
        for cx, cy, sx, sy in obstacles:
            blocked |= (np.abs(xs - cx) <= sx / 2 + margin) & (np.abs(ys - cy) <= sy / 2 + margin)
        self.blocked = blocked
        dist = np.full((n, n), np.inf)
        g = self._cell(goal)
        dist[g] = 0.0
        heap = [(0.0, g)]
        # 16-connected moves (8 neighbours + knight moves): within ~3% of the true distance.
        moves = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        moves += [(dx, dy) for dx in (-2, -1, 1, 2) for dy in (-2, -1, 1, 2) if abs(dx) != abs(dy)]
        steps = [(dx, dy, resolution * math.hypot(dx, dy)) for dx, dy in moves]
        while heap:
            d, (i, j) = heapq.heappop(heap)
            if d > dist[i, j]:
                continue
            for dx, dy, w in steps:
                a, b = i + dx, j + dy
                if not (0 <= a < n and 0 <= b < n) or blocked[a, b]:
                    continue
                if (abs(dx) == 2 or abs(dy) == 2) and blocked[i + dx // 2 if abs(dx) == 2 else i,
                                                               j + dy // 2 if abs(dy) == 2 else j]:
                    continue  # knight move must not jump over a blocked cell
                if d + w < dist[a, b]:
                    dist[a, b] = d + w
                    heapq.heappush(heap, (d + w, (a, b)))
        # Blocked cells (robot touching an obstacle): use the distance of the nearest free cell.
        free = np.isfinite(dist)
        if (~free).any() and free.any():
            fi, fj = np.nonzero(free)
            for i, j in zip(*np.nonzero(~free)):
                k = np.argmin((fi - i) ** 2 + (fj - j) ** 2)
                dist[i, j] = dist[fi[k], fj[k]] + resolution * math.hypot(fi[k] - i, fj[k] - j)
        self.dist = dist
        self.goal = goal

    def _cell(self, xy: Vec2) -> Tuple[int, int]:
        i = int((xy[0] + self.half) / self.res)
        j = int((xy[1] + self.half) / self.res)
        return min(max(i, 0), self.n - 1), min(max(j, 0), self.n - 1)

    def __call__(self, xy: Vec2) -> float:
        """Path distance from ``xy`` to the goal (never shorter than the straight line)."""
        return max(float(self.dist[self._cell(xy)]), distance(xy, self.goal))


def danger_level(
    observer_xy: Vec2,
    observer_heading: float,
    target_xy: Vec2,
    danger_range: float,
    danger_half_angle: float,
    obstacles: Optional[Sequence[Box]] = None,
) -> float:
    """How close ``target_xy`` is to being seen, in [0, 1].

    0 outside the (wide) danger cone or behind an obstacle, rising linearly to 1 at the observer.
    """
    if danger_range <= 0.0 or not can_see(observer_xy, observer_heading, target_xy,
                                           danger_range, danger_half_angle, obstacles):
        return 0.0
    return max(0.0, 1.0 - distance(observer_xy, target_xy) / danger_range)


# --------------------------------------------------------------------------- #
# Observation
# --------------------------------------------------------------------------- #
def observation_size(max_sentinels: int, lidar_rays: int = 0) -> int:
    # IR + (x, y, sin, cos) + (dist, sin, cos to target) + checkpoint flag + sentinel slots
    # (+ lidar rays at the END, stage 3, so indices of the older stages never move)
    return NUM_IR_SENSORS + 4 + 3 + 1 + SENTINEL_SLOT_SIZE * max_sentinels + lidar_rays


def build_observation(
    ir_values: Sequence[float],
    robot_xy: Vec2,
    robot_heading: float,
    target_xy: Vec2,
    checkpoint_reached: bool,
    sentinels: Sequence[Optional[Tuple[Vec2, float]]],
    max_sentinels: int,
    arena_half_size: float,
    lidar: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Build the continuous, roughly [-1, 1]-normalized observation vector.

    ``lidar`` (stage 3): normalized ray distances appended at the end of the vector.
    """
    obs = []

    # 1) proximity sensors
    ir = np.clip(np.asarray(ir_values, dtype=np.float64) / IR_MAX_VALUE, 0.0, 1.0)
    obs.extend(ir.tolist())

    # 2) own pose
    obs.extend(
        [
            robot_xy[0] / arena_half_size,
            robot_xy[1] / arena_half_size,
            math.sin(robot_heading),
            math.cos(robot_heading),
        ]
    )

    # 3) current target (checkpoint, then exit) in the robot frame
    diag = 2.0 * math.sqrt(2.0) * arena_half_size
    lx, ly = to_robot_frame(robot_xy, robot_heading, target_xy)
    bearing = math.atan2(ly, lx)
    obs.extend([math.hypot(lx, ly) / diag, math.sin(bearing), math.cos(bearing)])

    # 4) progress flag
    obs.append(1.0 if checkpoint_reached else 0.0)

    # 5) sentinels (fixed number of slots, zero-padded)
    for i in range(max_sentinels):
        if i < len(sentinels) and sentinels[i] is not None:
            s_xy, s_heading = sentinels[i]
            sx, sy = to_robot_frame(robot_xy, robot_heading, s_xy)
            rel = wrap_angle(s_heading - robot_heading)
            obs.extend(
                [1.0, sx / (2 * arena_half_size), sy / (2 * arena_half_size), math.sin(rel), math.cos(rel)]
            )
        else:
            obs.extend([0.0] * SENTINEL_SLOT_SIZE)

    # 6) virtual lidar (stage 3 only)
    if lidar is not None:
        obs.extend(float(v) for v in lidar)

    return np.asarray(obs, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Reward
# --------------------------------------------------------------------------- #
def wall_penalty_trigger(ir_values, action, threshold, mode="legacy") -> bool:
    """Use actual clipped commands; a stop/retreat/pivot is exempt in drive mode.

    ps0 and ps7 are the forward-facing pair, verified by the controlled wall
    calibration. The 5% command deadband excludes effectively stationary targets.
    """
    if mode == "legacy":
        return bool(max(ir_values) / IR_MAX_VALUE > threshold)
    if mode == "drive":
        return bool(max(ir_values[0], ir_values[7]) / IR_MAX_VALUE > threshold
                    and min(action) > .05)
    raise ValueError(f"Unknown wall penalty mode: {mode}")


@dataclass
class StepEvents:
    prev_target_dist: float
    target_dist: float
    reached_checkpoint: bool = False  # became true on this step
    reached_exit: bool = False
    detected: bool = False
    near_wall: bool = False
    danger: float = 0.0  # max danger_level over all sentinels, in [0, 1]
    front_clearance: float = 0.0  # stage 3: closeness of the wall in front, in [0, 1]
    body_contact: bool = False  # stage 3: the body touches a wall (geometry)
    wall_approach: float = 0.0  # stage 3c: change of wall_closeness this step (> 0 = closer)
    collided: bool = False  # stage 3b: touched a wall, which ends the episode


def compute_reward(ev: StepEvents, cfg: RewardConfig) -> Tuple[float, bool]:
    """Return ``(reward, terminated)`` for one step."""
    reward = cfg.step_penalty
    reward += cfg.progress_scale * (ev.prev_target_dist - ev.target_dist)
    if ev.near_wall:
        reward += cfg.wall_penalty
    if ev.front_clearance > 0.0:
        reward += cfg.clearance_penalty * ev.front_clearance
    reward += cfg.wall_approach_penalty * ev.wall_approach
    if ev.body_contact:
        reward += cfg.contact_penalty
    if ev.danger > 0.0 and not ev.detected:
        reward += cfg.danger_penalty * ev.danger
    if ev.reached_checkpoint:
        reward += cfg.checkpoint_bonus

    terminated = False
    if ev.detected:
        reward += cfg.detected_penalty
        terminated = True
    elif ev.collided:
        reward += cfg.collision_penalty
        terminated = True
    elif ev.reached_exit:
        reward += cfg.exit_bonus
        terminated = True
    return reward, terminated
