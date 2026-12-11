"""Protect safe waiting and isolate the opt-in proximity/action penalty."""
import pytest

from config import make_stage_config
from env import SentinelEscapeEnv
from logic import wall_penalty_trigger
from sentinel_agent import parse_args
from test_env_fake import FakeSupervisor


@pytest.mark.parametrize("action,active", [([1, 1], True), ([.3, .7], True),
    ([0, 0], False), ([-1, -1], False), ([-1, 1], False), ([1, -1], False),
    ([0, 1], False), ([.05, .05], False)])
def test_drive_penalty_allows_stationary_shelter_retreat_and_pivot(action, active):
    ir = [500, 0, 0, 0, 0, 0, 0, 500]
    assert wall_penalty_trigger(ir, action, .0561, "drive") is active


def test_side_wall_and_free_space_do_not_trigger_drive_penalty():
    assert not wall_penalty_trigger([70] * 8, [1, 1], .0561, "drive")
    ir = [70] * 8
    ir[2] = 3000
    assert not wall_penalty_trigger(ir, [1, 1], .0561, "drive")
    assert wall_penalty_trigger(ir, [0, 0], .2, "legacy")


def test_opt_in_reward_only_changes_penalty_not_motion():
    def episode(mode, action):
        cfg = make_stage_config("0")
        cfg.wall_penalty_mode = mode
        cfg.wall_ir_threshold = .0561 if mode == "drive" else .2
        robot = FakeSupervisor()
        robot.devices["ps0"].getValue = lambda: 500.0
        env = SentinelEscapeEnv(robot, cfg)
        env.reset(seed=0)
        obs, reward, term, trunc, info = env.step(action)
        return obs, reward, term, trunc, info
    old, new = episode("legacy", [1, 1]), episode("drive", [1, 1])
    assert new[1] - old[1] == pytest.approx(-.5)
    assert (old[0] == new[0]).all() and old[2:4] == new[2:4]
    assert new[4]["near_wall"] and not old[4]["near_wall"]
    old, new = episode("legacy", [0, 0]), episode("drive", [0, 0])
    assert new[1] == old[1] and not new[4]["near_wall"]


@pytest.mark.parametrize("extra", [["--wall-penalty-mode", "drive"],
    ["--wall-ir-threshold", "nan"], ["--wall-ir-threshold", "-1"],
    ["--mode", "calibrate-wall", "--stage", "1", "--results-file", "x.json"]])
def test_invalid_wall_experiment_cli(extra):
    with pytest.raises(SystemExit):
        parse_args(extra)
