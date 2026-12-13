"""Stage 3: virtual lidar, front-clearance reward, stage preset and model expansion."""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from config import LidarConfig, RewardConfig, STAGES, make_stage_config
from env import SentinelEscapeEnv
from logic import (
    StepEvents,
    cast_lidar,
    cast_rays,
    compute_reward,
    front_clearance,
    observation_size,
    ray_arena_distance,
    ray_box_distance,
    ray_circle_distance,
    touches_wall,
)
from test_env_fake import FakeSupervisor

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Ray primitives
# --------------------------------------------------------------------------- #
def test_ray_arena_distance():
    assert ray_arena_distance((0, 0), 0.0, 1.0) == pytest.approx(1.0)
    assert ray_arena_distance((0.5, 0), math.pi, 1.0) == pytest.approx(1.5)
    assert ray_arena_distance((0, 0), math.pi / 4, 1.0) == pytest.approx(math.sqrt(2))


def test_ray_box_distance_hit_miss_inside():
    box = (0.5, 0.0, 0.2, 0.2)  # spans x 0.4..0.6
    assert ray_box_distance((0, 0), 0.0, box) == pytest.approx(0.4)
    assert ray_box_distance((0, 0), math.pi, box) == math.inf  # pointing away
    assert ray_box_distance((0, 0.5), 0.0, box) == math.inf  # passes above
    assert ray_box_distance((0.5, 0), 0.0, box) == 0.0  # origin inside


def test_ray_circle_distance():
    assert ray_circle_distance((0, 0), 0.0, (0.5, 0), 0.05) == pytest.approx(0.45)
    assert ray_circle_distance((0, 0), math.pi / 2, (0.5, 0), 0.05) == math.inf
    assert ray_circle_distance((0, 0), math.pi, (0.5, 0), 0.05) == math.inf


# --------------------------------------------------------------------------- #
# Full scan
# --------------------------------------------------------------------------- #
def test_ray_zero_follows_heading_and_rays_go_counter_clockwise():
    # Facing +y from the centre; a box straight ahead at y = 0.3.
    box = (0.0, 0.35, 0.4, 0.1)
    rays = cast_rays((0, 0), math.pi / 2, 4, 2.0, 1.0, [box])
    assert rays[0] == pytest.approx(0.3)  # ahead
    assert rays[1] == pytest.approx(1.0)  # left of the robot = -x = arena wall
    assert rays[2] == pytest.approx(1.0)  # behind
    assert rays[3] == pytest.approx(1.0)  # right


def test_cast_lidar_normalized_and_clipped_to_max_range():
    cfg = LidarConfig(enabled=True, num_rays=8, max_range=0.5)
    scan = cast_lidar((0, 0), 0.0, cfg, 1.0)
    assert scan.shape == (8,)
    assert np.all(scan == 1.0)  # arena walls are 1 m away, beyond 0.5 m
    near_wall = cast_lidar((0.8, 0), 0.0, cfg, 1.0)
    assert near_wall[0] == pytest.approx(0.2 / 0.5)


def test_cast_lidar_sees_sentinels_only_if_enabled():
    sees = LidarConfig(enabled=True, num_rays=4, max_range=1.0)
    blind = replace(sees, sees_sentinels=False)
    s = [(0.5, 0.0)]
    assert cast_lidar((0, 0), 0.0, sees, 1.0, None, s)[0] == pytest.approx(0.5 - 0.035)
    assert cast_lidar((0, 0), 0.0, blind, 1.0, None, s)[0] == pytest.approx(1.0)


def test_cast_lidar_noise_stays_in_range():
    cfg = LidarConfig(enabled=True, num_rays=64, max_range=1.0, noise_std=0.5)
    scan = cast_lidar((0.9, 0.9), 0.3, cfg, 1.0, rng=np.random.default_rng(0))
    assert np.all((scan >= 0.0) & (scan <= 1.0))


# --------------------------------------------------------------------------- #
# Front-clearance reward
# --------------------------------------------------------------------------- #
def test_front_clearance_only_counts_walls_in_front():
    far = front_clearance((0, 0), 0.0, 1.0, [], 0.15, math.radians(45))
    assert far == 0.0
    # 0.05 m from the right wall, facing it -> 1 - 0.05 / 0.15
    facing = front_clearance((0.95, 0), 0.0, 1.0, [], 0.15, math.radians(45))
    assert facing == pytest.approx(1 - 0.05 / 0.15)
    # same spot, back to the wall -> nothing in front
    assert front_clearance((0.95, 0), math.pi, 1.0, [], 0.15, math.radians(45)) == 0.0
    # an obstacle in front counts too
    box = (0.1, 0.0, 0.05, 0.4)  # near face at x = 0.075
    assert front_clearance((0, 0), 0.0, 1.0, [box], 0.15, math.radians(45)) == pytest.approx(0.5)


def test_clearance_reward_term():
    ev = StepEvents(prev_target_dist=1.0, target_dist=1.0, front_clearance=0.5)
    base = compute_reward(replace(ev, front_clearance=0.0), RewardConfig(clearance_penalty=-0.2))[0]
    with_wall = compute_reward(ev, RewardConfig(clearance_penalty=-0.2))[0]
    assert with_wall - base == pytest.approx(-0.1)
    # disabled by default -> older stages are unaffected
    assert compute_reward(ev, RewardConfig())[0] == pytest.approx(base)


# --------------------------------------------------------------------------- #
# Real wall contact (geometry)
# --------------------------------------------------------------------------- #
def test_touches_wall_from_any_side():
    box = (0.0, 0.0, 0.2, 0.2)  # faces at +-0.1
    assert touches_wall((0.96, 0.0), 1.0)  # arena wall, whatever the heading
    assert not touches_wall((0.95, 0.0), 1.0)
    assert touches_wall((0.14, 0.0), 1.0, [box]) and touches_wall((0.0, -0.14), 1.0, [box])
    assert not touches_wall((0.14, 0.14), 1.0, [box])  # diagonal gap to the corner: 5.7 cm


def _step_against_wall(mode):
    """Robot pressed against the right wall while the fake IR sensors read 0, as in the videos."""
    cfg = make_stage_config("3")
    cfg.wall_penalty_mode = mode
    cfg.arena.spawn = (0.965, -0.9)
    env = SentinelEscapeEnv(FakeSupervisor(), cfg)
    env.reset(seed=0)
    _, reward, _, _, info = env.step(np.zeros(2, dtype=np.float32))
    return reward, info


def test_contact_penalty_fires_where_the_ir_penalty_did_not():
    old, old_info = _step_against_wall("legacy")
    new, new_info = _step_against_wall("contact")
    assert not old_info["near_wall"] and old_info["body_contact"] and new_info["body_contact"]
    assert new - old == pytest.approx(RewardConfig().contact_penalty)


def test_ir_penalty_is_replaced_not_added_in_contact_mode():
    rewards = {}
    for mode in ("legacy", "contact"):
        cfg = make_stage_config("3")
        cfg.wall_penalty_mode = mode
        robot = FakeSupervisor()
        robot.devices["ps0"].getValue = lambda: 4000.0  # IR on, but nothing within 5 mm
        env = SentinelEscapeEnv(robot, cfg)
        env.reset(seed=0)
        rewards[mode] = env.step(np.zeros(2, dtype=np.float32))[1]
    assert rewards["contact"] - rewards["legacy"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# Stage 3 preset and environment
# --------------------------------------------------------------------------- #
def test_stage3_is_stage2_plus_lidar_and_clearance():
    s2, s3 = make_stage_config("2"), make_stage_config("3")
    assert "3" in STAGES
    assert s3.lidar.enabled and not s2.lidar.enabled
    assert s3.rewards.clearance_penalty < 0 and s2.rewards.clearance_penalty == 0
    assert s3.arena == s2.arena and s3.sentinels == s2.sentinels
    assert replace(s3.rewards, clearance_penalty=0.0) == s2.rewards
    assert s3.wall_penalty_mode == "contact" and s2.wall_penalty_mode == "legacy"


@pytest.mark.parametrize("stage", ["0", "1", "2"])
def test_older_stages_keep_31_inputs(stage):
    env = SentinelEscapeEnv(FakeSupervisor(), make_stage_config(stage))
    assert env.observation_space.shape == (31,)


def test_stage3_env_observation_and_info():
    cfg = make_stage_config("3")
    env = SentinelEscapeEnv(FakeSupervisor(), cfg)
    n = cfg.lidar.num_rays
    assert env.observation_space.shape == (observation_size(3, n),) == (31 + n,)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (31 + n,)
    lidar = obs[31:]
    assert np.all((lidar >= 0) & (lidar <= 1))
    # spawn (-0.8, -0.8) facing +x: the wall behind (ray n/2) is 0.2 m away
    assert lidar[n // 2] == pytest.approx(0.2 / cfg.lidar.max_range, abs=1e-3)
    obs, _, _, _, info = env.step(np.array([0.5, 0.5], dtype=np.float32))
    assert obs.shape == (31 + n,)
    assert 0.0 <= info["front_clearance"] <= 1.0
    assert info["lidar_min"] > 0


def test_clearance_without_lidar_is_rejected():
    cfg = make_stage_config("2")
    cfg.rewards.clearance_penalty = -0.2
    with pytest.raises(ValueError):
        SentinelEscapeEnv(FakeSupervisor(), cfg)


# --------------------------------------------------------------------------- #
# Model expansion (stage-2 model -> stage-3 initial model)
# --------------------------------------------------------------------------- #
def test_expanded_model_acts_like_the_original(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    from expand_model_obs import expand_model, stage_obs_dim

    src = ROOT / "models" / "stage2_gradual_best.zip"
    if not src.exists():
        pytest.skip("stage-2 model not available")
    dim = stage_obs_dim("3")
    old, new = expand_model(src, tmp_path / "stage3_init.zip", dim)
    rng = np.random.default_rng(0)
    base = rng.uniform(-1, 1, size=(16, 31)).astype(np.float32)
    lidar = rng.uniform(0, 1, size=(16, dim - 31)).astype(np.float32)
    a_old, _ = old.predict(base, deterministic=True)
    a_new, _ = new.predict(np.hstack([base, lidar]), deterministic=True)
    np.testing.assert_allclose(a_new, a_old, atol=1e-6)
    import torch

    with torch.no_grad():
        v_old = old.policy.predict_values(torch.as_tensor(base))
        v_new = new.policy.predict_values(torch.as_tensor(np.hstack([base, lidar])))
    np.testing.assert_allclose(v_new.numpy(), v_old.numpy(), atol=1e-6)
