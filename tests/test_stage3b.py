"""Stage 3b: touching a wall ends the episode, like being detected."""
import math

from config import make_stage_config
from logic import StepEvents, compute_reward
from pysim import make_python_env


def drive_into_the_wall(stage):
    cfg = make_stage_config(stage)
    cfg.sentinels.num_sentinels = 0
    env = make_python_env(cfg)
    env.reset(seed=0)
    for step in range(200):  # straight ahead: the bottom wall is in the way
        *_, reward, terminated, _, info = env.step([1.0, 1.0])
        if terminated:
            return step, reward, info
    return None


def test_touching_a_wall_ends_the_episode_only_in_stage_3b():
    step, reward, info = drive_into_the_wall("3b")
    assert info["collided"] and info["body_contact"] and not info["is_success"] and not info["detected"]
    assert reward < -24
    assert drive_into_the_wall("3") is None


def test_touching_a_wall_while_reaching_the_exit_is_not_a_success():
    rewards = make_stage_config("3b").rewards
    reward, terminated = compute_reward(StepEvents(1.0, 1.0, reached_exit=True, collided=True), rewards)
    assert terminated and reward < 0


def test_shaping_never_costs_more_than_ending_the_episode():
    """The flaw of stage 3: staying near walls cost more than giving up."""
    cfg = make_stage_config("3b")
    worst_step = cfg.rewards.clearance_penalty * (1 - 0.042 / cfg.rewards.clearance_distance) + cfg.rewards.step_penalty
    discounted = worst_step / (1 - 0.99)
    assert discounted > cfg.rewards.collision_penalty / 2
    assert cfg.rewards.collision_penalty == cfg.rewards.detected_penalty


def test_stage_3_is_unchanged():
    rewards = make_stage_config("3").rewards
    assert (rewards.collision_penalty, rewards.contact_penalty, rewards.clearance_penalty) == (0.0, -0.1, -0.15)
    assert make_stage_config("3b").arena == make_stage_config("3").arena
    assert math.isclose(rewards.detected_penalty, -25.0)
