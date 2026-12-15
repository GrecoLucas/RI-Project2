"""Stage 3c: sensors only (no absolute pose), and getting closer to a wall costs points."""
import math

import numpy as np
import pytest

from config import make_stage_config
from logic import PathDistance, StepEvents, compute_reward, to_robot_frame, wall_closeness, wall_distance
from pysim import make_python_env

IR, RAYS = 8, 24


def make_env(sentinels=0):
    cfg = make_stage_config("3c")
    cfg.sentinels.num_sentinels = sentinels
    return make_python_env(cfg)


def put_robot(env, xy, heading=0.0):
    env.trans_field.setSFVec3f([*xy, 0.0])
    env.rot_field.setSFRotation([0.0, 0.0, 1.0, heading])


def test_observation_size_and_range():
    env = make_env()
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (IR + 3 + 3 + 1 + RAYS,) == (39,)
    for _ in range(40):
        obs, *_ = env.step([0.3, 0.25])
    assert np.isfinite(obs).all() and np.abs(obs).max() <= 1.0


def test_the_robot_pose_is_not_an_input():
    import inspect
    from logic import build_sensor_observation

    params = set(inspect.signature(build_sensor_observation).parameters)
    assert not params & {"robot_xy", "robot_heading", "sentinels"}


def test_sentinels_do_not_change_the_observation_except_through_the_lidar():
    env = make_env(sentinels=3)
    env.reset(seed=0)
    env.robot._infrared = np.zeros(IR)
    put_robot(env, (-0.8, -0.8), 0.0)
    for s in env.sentinels:  # far away: out of lidar range
        s.position, s.heading = (0.9, 0.9), 0.0
    first = env._observe()
    for s in env.sentinels:
        s.position, s.heading = (0.85, 0.95), 2.5
    assert np.array_equal(first, env._observe())


def test_knows_where_the_checkpoint_and_the_exit_are():
    env = make_env()
    env.reset(seed=0)
    put_robot(env, (0.1, -0.2), 0.7)
    obs = env._observe()
    arena = env.cfg.arena
    for start, goal in ((IR, arena.checkpoint), (IR + 3, arena.exit)):
        distance, sin, cos = obs[start:start + 3]
        distance *= 2 * math.sqrt(2) * arena.half_size
        assert (distance * cos, distance * sin) == pytest.approx(to_robot_frame((0.1, -0.2), 0.7, goal), abs=1e-5)


def test_closeness_goes_from_zero_to_one():
    arena = make_stage_config("3c").arena
    assert wall_closeness((0.0, 0.0), arena.half_size, [], 0.15) == 0.0
    assert wall_closeness((1.0 - 0.15, 0.0), arena.half_size, [], 0.15) == 0.0
    assert wall_closeness((1.0 - 0.042, 0.0), arena.half_size, [], 0.15) == pytest.approx(1.0)
    middle = wall_closeness((1.0 - 0.09, 0.0), arena.half_size, [], 0.15)
    assert 0.3 < middle < 0.7


def test_getting_closer_costs_and_moving_away_gives_it_back():
    env = make_env()
    env.reset(seed=0)

    def step_at(xy):
        """Reward of one step that ends at xy, without the progress reward."""
        put_robot(env, xy)
        env.prev_target_dist = env._progress_dist(xy)
        _, reward, terminated, _, _ = env.step([0.0, 0.0])
        assert not terminated
        return reward - env.cfg.rewards.step_penalty

    step_at((-0.8, -0.6))  # 20 cm from the left wall: no cost
    closer = step_at((-0.9, -0.6))  # 10 cm
    closest = step_at((-0.94, -0.6))  # 6 cm
    away = step_at((-0.8, -0.6))
    assert closer < 0 and closest < 0 and away > 0
    assert closer + closest + away == pytest.approx(0.0, abs=1e-6)  # back and forth adds up to nothing
    assert -(closer + closest) < -env.cfg.rewards.wall_approach_penalty


def test_the_wall_cost_is_bounded():
    rewards = make_stage_config("3c").rewards
    full_approach, _ = compute_reward(StepEvents(1.0, 1.0, wall_approach=1.0), rewards)
    assert full_approach == pytest.approx(rewards.step_penalty + rewards.wall_approach_penalty)
    assert rewards.wall_approach_penalty > rewards.collision_penalty  # never worse than touching


def test_touching_a_wall_still_ends_the_episode():
    env = make_env()
    env.reset(seed=0)
    for _ in range(200):  # straight ahead: the first wall is in the way
        *_, terminated, _, info = env.step([1.0, 1.0])
        if terminated:
            break
    assert info["collided"] and not info["is_success"]


def test_the_progress_path_never_brings_the_robot_near_a_wall():
    """Following the progress reward downhill must never cost wall points."""
    cfg = make_stage_config("3c")
    a = cfg.arena
    for goal in (a.checkpoint, a.exit):
        path = PathDistance(goal, a.half_size, a.obstacles, margin=cfg.rewards.path_margin)
        start = a.spawn if goal == a.checkpoint else a.checkpoint
        i, j = path._cell(start)
        nearest = 9.0
        while path.dist[i, j] > 0.03:
            around = [(path.dist[p, q], p, q) for p in range(max(0, i - 2), min(path.n, i + 3))
                      for q in range(max(0, j - 2), min(path.n, j + 3))]
            _, i, j = min(around)
            xy = ((i + 0.5) * path.res - path.half, (j + 0.5) * path.res - path.half)
            nearest = min(nearest, wall_distance(xy, a.half_size, a.obstacles))
        assert nearest > 0.13, goal


def test_older_stages_are_unchanged():
    old = make_stage_config("3b")
    assert old.observation == "privileged" and old.sentinels.num_sentinels == 3
    assert old.rewards.wall_approach_penalty == 0.0 and old.rewards.path_margin == 0.05
    assert old.rewards.clearance_penalty == -0.05
    assert make_python_env(old).observation_space.shape == (55,)
