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
