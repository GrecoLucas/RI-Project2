"""Tests for the project stage presets and the sentinel random start phase."""

import math

import numpy as np
import pytest

from config import STAGE1_ROUTE, STAGES, EnvConfig, make_stage_config
from env import SentinelEscapeEnv
from logic import distance, in_fov_cone, observation_size
from sentinels import WaypointSentinel
from test_env_fake import FakeSupervisor


# --------------------------------------------------------------------------- #
# WaypointSentinel.reset(start_distance)
# --------------------------------------------------------------------------- #
def test_loop_length_back_and_forth():
    s = WaypointSentinel([(0, 0), (1, 0)], speed=0.1)
    assert s.loop_length == pytest.approx(2.0)  # there and back


def test_reset_with_start_distance():
    s = WaypointSentinel([(0, 0), (1, 0)], speed=0.1)
    s.reset(0.25)
    assert s.position == pytest.approx((0.25, 0.0))
    assert s.heading == pytest.approx(0.0)
    s.reset(1.5)  # past the far end, coming back
    assert s.position == pytest.approx((0.5, 0.0))
    assert abs(s.heading) == pytest.approx(math.pi)
    s.reset(2.25)  # wraps around a full lap
    assert s.position == pytest.approx((0.25, 0.0))


def test_reset_default_is_waypoint_zero():
    s = WaypointSentinel([(0, 0), (1, 0)], speed=0.1)
    s.reset(0.7)
    s.reset()
    assert s.position == (0.0, 0.0)


# --------------------------------------------------------------------------- #
# Stage presets
# --------------------------------------------------------------------------- #
def test_stage_presets():
    assert set(STAGES) >= {"0", "1"}
    s0 = make_stage_config("0")
    assert s0.sentinels.num_sentinels == 0
    s1 = make_stage_config(1)
    assert s1.sentinels.num_sentinels == 1
    assert s1.sentinels.random_start_phase
    assert s1.sentinels.routes == [list(STAGE1_ROUTE)]
    with pytest.raises(ValueError):
        make_stage_config("99")


def test_stage_presets_keep_layout_and_obs_size():
    """Stage 1 must not change what stage-0 models see (same layout, same obs size)."""
    s0, s1 = make_stage_config("0"), make_stage_config("1")
    assert s0.arena == s1.arena
    assert s0.sentinels.max_sentinels == s1.sentinels.max_sentinels
    assert observation_size(s0.sentinels.max_sentinels) == 31


def test_default_config_unchanged():
    """Without --stage the behaviour is exactly as before."""
    assert EnvConfig().sentinels.random_start_phase is False


def test_stage1_route_crosses_robot_corridor():
    a = make_stage_config("1").arena
    (x0, y), (x1, _) = STAGE1_ROUTE
    # Straight line checkpoint -> exit crosses the patrol line inside the route.
    t = (y - a.checkpoint[1]) / (a.exit[1] - a.checkpoint[1])
    x_cross = a.checkpoint[0] + t * (a.exit[0] - a.checkpoint[0])
    assert 0.0 < t < 1.0
    assert min(x0, x1) < x_cross < max(x0, x1)


def test_stage1_spawn_never_visible_at_start():
    cfg = make_stage_config("1")
    s = WaypointSentinel(STAGE1_ROUTE, cfg.sentinels.speed)
    for d in np.linspace(0, s.loop_length, 200, endpoint=False):
        s.reset(float(d))
        assert not in_fov_cone(s.position, s.heading, cfg.arena.spawn,
                               cfg.sentinels.detection_range, cfg.sentinels.detection_half_angle)
        assert distance(s.position, cfg.arena.spawn) > cfg.sentinels.detection_range


# --------------------------------------------------------------------------- #
# Random start phase inside the env
# --------------------------------------------------------------------------- #
def _start_positions(seed, n=5):
    env = SentinelEscapeEnv(FakeSupervisor(), make_stage_config("1"))
    env.reset(seed=seed)
    out = [env.sentinels[0].position]
    for _ in range(n - 1):
        env.reset()
        out.append(env.sentinels[0].position)
    return out


def test_random_start_phase_varies_and_is_reproducible():
    a = _start_positions(seed=1)
    b = _start_positions(seed=1)
    c = _start_positions(seed=2)
    assert a == b  # same seed -> same starts
    assert a != c  # different seed -> different starts
    assert len({round(p[0], 3) for p in a}) > 1  # starts vary across episodes


def test_stage0_env_has_no_sentinel_and_31_obs():
    env = SentinelEscapeEnv(FakeSupervisor(), make_stage_config("0"))
    obs, _ = env.reset(seed=0)
    assert env.sentinels == []
    assert obs.shape == (31,)


# --------------------------------------------------------------------------- #
# Danger zone (stage 1 reward shaping)
# --------------------------------------------------------------------------- #
def test_danger_level():
    from logic import danger_level

    r, half = 0.7, math.radians(45)
    assert danger_level((0, 0), 0.0, (0.35, 0.0), r, half) == pytest.approx(0.5)
    assert danger_level((0, 0), 0.0, (0.8, 0.0), r, half) == 0.0  # too far
    assert danger_level((0, 0), 0.0, (-0.2, 0.0), r, half) == 0.0  # behind
    assert danger_level((0, 0), 0.0, (0.3, 0.3), r, half) > 0.0  # 45 deg, edge of the wide cone
    assert danger_level((0, 0), 0.0, (0.3, 0.0), 0.0, half) == 0.0  # disabled


def test_danger_penalty_in_reward():
    from config import RewardConfig
    from logic import StepEvents, compute_reward

    cfg = RewardConfig(danger_penalty=-0.1)
    base, _ = compute_reward(StepEvents(0.5, 0.5), cfg)
    r, term = compute_reward(StepEvents(0.5, 0.5, danger=0.5), cfg)
    assert not term and r == pytest.approx(base - 0.05)
    # Not added on top of the detection penalty.
    r_det, _ = compute_reward(StepEvents(0.5, 0.5, danger=1.0, detected=True), cfg)
    assert r_det == pytest.approx(base + cfg.detected_penalty)


def test_danger_penalty_only_in_stage1():
    assert make_stage_config("0").rewards.danger_penalty == 0.0
    assert EnvConfig().rewards.danger_penalty == 0.0
    assert make_stage_config("1").rewards.danger_penalty < 0.0


# --------------------------------------------------------------------------- #
# Stage 2: obstacles (line of sight) and three sentinels
# --------------------------------------------------------------------------- #
def _inflate(box, margin):
    cx, cy, sx, sy = box
    return (cx, cy, sx + 2 * margin, sy + 2 * margin)


def test_segment_hits_box_and_line_of_sight():
    from logic import line_of_sight, segment_hits_box

    box = (0.0, 0.0, 0.2, 0.2)
    assert segment_hits_box((-1, 0), (1, 0), box)  # straight through
    assert not segment_hits_box((-1, 0.5), (1, 0.5), box)  # passes above
    assert not segment_hits_box((-1, 0), (-0.5, 0), box)  # stops before it
    assert segment_hits_box((-1, -1), (1, 1), box)  # diagonal
    assert segment_hits_box((0, 0), (0, 0), box)  # point inside
    assert line_of_sight((-1, 0), (1, 0), [])
    assert not line_of_sight((-1, 0), (1, 0), [box])


def test_obstacle_hides_robot_from_sentinel():
    from logic import can_see

    wall = (0.2, 0.0, 0.05, 0.4)
    assert can_see((0, 0), 0.0, (0.35, 0.0), 0.4, math.radians(30))
    assert not can_see((0, 0), 0.0, (0.35, 0.0), 0.4, math.radians(30), [wall])


def test_stage2_preset():
    from config import STAGE2_OBSTACLES, STAGE2_ROUTES

    cfg = make_stage_config("2")
    assert cfg.sentinels.num_sentinels == 3 <= cfg.sentinels.max_sentinels
    assert cfg.arena.obstacles == STAGE2_OBSTACLES
    assert cfg.sentinels.routes == STAGE2_ROUTES
    assert cfg.sentinels.random_start_phase
    # Stages 0 and 1 have no obstacles, so their models and results are unchanged.
    assert make_stage_config("0").arena.obstacles == []
    assert make_stage_config("1").arena.obstacles == []


def test_stage2_obstacles_keep_pads_and_routes_free():
    from logic import segment_hits_box

    cfg = make_stage_config("2")
    a = cfg.arena
    robot_r, sentinel_r = 0.04, 0.035
    for box in a.obstacles:
        for point, r in ((a.spawn, robot_r), (a.checkpoint, a.checkpoint_radius), (a.exit, a.exit_radius)):
            assert not segment_hits_box(point, point, _inflate(box, r + 0.02))
        for route in cfg.sentinels.routes:
            for p, q in zip(route, route[1:] + route[:1]):
                assert not segment_hits_box(p, q, _inflate(box, sentinel_r))
        # inside the arena
        cx, cy, sx, sy = box
        assert abs(cx) + sx / 2 <= a.half_size and abs(cy) + sy / 2 <= a.half_size


def test_stage2_direct_path_is_blocked():
    """The memorized stage-0/1 straight line spawn -> checkpoint now hits a wall."""
    from logic import line_of_sight

    a = make_stage_config("2").arena
    assert not line_of_sight(a.spawn, a.checkpoint, a.obstacles)


def test_stage2_spawn_never_visible_at_start():
    from logic import can_see

    cfg = make_stage_config("2")
    s_cfg = cfg.sentinels
    for route in s_cfg.routes:
        s = WaypointSentinel(route, s_cfg.speed)
        for d in np.linspace(0, s.loop_length, 200, endpoint=False):
            s.reset(float(d))
            assert not can_see(s.position, s.heading, cfg.arena.spawn, s_cfg.detection_range,
                               s_cfg.detection_half_angle, cfg.arena.obstacles)


def test_stage2_env_creates_obstacles_and_sentinels():
    sup = FakeSupervisor()
    env = SentinelEscapeEnv(sup, make_stage_config("2"))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (31,)  # same observation size -> can continue from stage-1 models
    assert len(env.sentinels) == 3
    for i, (cx, cy, _, _) in enumerate(make_stage_config("2").arena.obstacles):
        x, y, z = sup.getFromDef(f"OBSTACLE_{i}").getPosition()
        assert (x, y) == pytest.approx((cx, cy)) and z > 0
    for _ in range(20):
        obs, *_ = env.step(env.action_space.sample())
    assert obs.shape == (31,)


def test_path_distance_goes_around_walls():
    import time

    from logic import PathDistance, distance

    a = make_stage_config("2").arena
    t = time.perf_counter()
    field = PathDistance(a.checkpoint, a.half_size, a.obstacles)
    assert time.perf_counter() - t < 5.0  # computed once per env, must stay cheap
    assert field(a.checkpoint) == pytest.approx(0.0, abs=0.03)
    # Behind the bottom wall: the path is clearly longer than the straight line.
    behind = (-0.15, -0.85)
    assert field(behind) > distance(behind, a.checkpoint) + 0.3
    # Going up along the wall (around it) is progress, unlike in straight-line distance.
    up = (-0.15, -0.35)
    assert field(up) < field(behind)
    # Without obstacles it equals the straight line (within the grid resolution).
    free = PathDistance(a.checkpoint, a.half_size, [])
    assert free(a.spawn) == pytest.approx(distance(a.spawn, a.checkpoint), abs=0.08)


def test_path_progress_only_in_stage2():
    assert not make_stage_config("0").rewards.path_progress
    assert not make_stage_config("1").rewards.path_progress
    assert make_stage_config("2").rewards.path_progress
