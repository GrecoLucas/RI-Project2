"""Protect curriculum transfer and evaluation comparability."""

from types import SimpleNamespace

import numpy as np
import pytest

from config import make_stage_config
from env import SentinelEscapeEnv
from evaluation import TRAJECTORY_FIELDS, evaluate, summarize
from sentinel_agent import parse_args
from test_env_fake import FakeSupervisor


def test_vertical_subset_preserves_slot_and_phase_stream():
    cfg = make_stage_config("2")
    cfg.sentinels.active_ids = [1]
    alone = SentinelEscapeEnv(FakeSupervisor(), cfg)
    full = SentinelEscapeEnv(FakeSupervisor(), make_stage_config("2"))
    for seed in (1000, None, None):
        obs, _ = alone.reset(seed=seed)
        reference, _ = full.reset(seed=seed)
        assert alone.sentinel_ids == [1]
        assert alone.sentinels[0].position == full.sentinels[1].position
        np.testing.assert_array_equal(obs[21:26], reference[21:26])
        np.testing.assert_array_equal(obs[16:21], np.zeros(5))
        np.testing.assert_array_equal(obs[26:31], np.zeros(5))


def test_phase_override_changes_only_requested_sentinel():
    env = SentinelEscapeEnv(FakeSupervisor(), make_stage_config("2"))
    env.reset(seed=17, options={"sentinel_phases": {1: 0.0}})
    positions = [s.position for s in env.sentinels]
    env.reset(seed=17, options={"sentinel_phases": {1: 0.5}})
    assert env.sentinels[0].position == positions[0]
    assert env.sentinels[2].position == positions[2]
    assert env.sentinels[1].position != positions[1]
    with pytest.raises(ValueError):
        env.reset(options={"sentinel_phases": {1: 1.0}})


@pytest.mark.parametrize("ids", [[-1], [3], [1, 1]])
def test_invalid_subset_rejected(ids):
    cfg = make_stage_config("2")
    cfg.sentinels.active_ids = ids
    with pytest.raises(ValueError):
        SentinelEscapeEnv(FakeSupervisor(), cfg)


def test_detector_reports_population_id_in_subset():
    cfg = make_stage_config("2")
    cfg.sentinels.active_ids = [1]
    env = SentinelEscapeEnv(FakeSupervisor(), cfg)
    env.reset(options={"sentinel_phases": {1: 0.0}})
    env.robot.agent.fields["translation"].value = [0.25, -0.75, 0]
    _, _, terminated, _, info = env.step([0, 0])
    assert terminated and info["detected_by"] == [1]


def test_summary_uses_successful_durations_only():
    eps = [{"outcome": "success", "steps": 100, "detected_by": []},
           {"outcome": "detected", "steps": 20, "detected_by": [1]},
           {"outcome": "timeout", "steps": 1500, "detected_by": []}]
    result = summarize(eps, 0.064)
    assert result["success_rate"] == pytest.approx(1 / 3)
    assert result["successful_duration_mean_s"] == pytest.approx(6.4)
    assert result["detected_by"] == {"1": 1}
    assert result["success_wilson_95"][0] < 1 / 3 < result["success_wilson_95"][1]
    assert summarize(eps[1:], 0.064)["successful_duration_mean_s"] is None


def test_evaluation_seeds_match_between_policy_modes():
    class StationaryPolicy:
        def set_random_seed(self, seed):
            pass

        def predict(self, obs, deterministic):
            return np.zeros(2), None

    cfg = make_stage_config("1")
    cfg.max_episode_steps = 2
    env = SentinelEscapeEnv(FakeSupervisor(), cfg)
    args = SimpleNamespace(eval_seeds=[1000, 2000], seed=1000, phase_sweep=None,
                           episodes=2, stochastic=False, trajectory_file=None, stage="1")
    before = evaluate(env, StationaryPolicy(), args)
    args.stochastic = True
    after = evaluate(env, StationaryPolicy(), args)
    assert [ep["initial_sentinels"] for ep in before["episodes"]] == [
        ep["initial_sentinels"] for ep in after["episodes"]]
    assert after["summary"]["episodes"] == 4
    assert after["summary"]["timeout"] == 4
    assert set(after["by_seed"]) == {"1000", "2000"}


def test_cli_rejects_ambiguous_curriculum():
    with pytest.raises(SystemExit):
        parse_args(["--sentinels", "1", "--sentinel-ids", "1"])
    with pytest.raises(SystemExit):
        parse_args(["--episodes", "0"])
    with pytest.raises(SystemExit):
        parse_args(["--eval-seeds", "1000", "1000"])


def test_trajectory_commands_align_with_motion_and_do_not_change_evaluation():
    """Clipped commands, stopped steps and in-place turns must remain distinguishable."""
    class ScriptedPolicy:
        def __init__(self):
            self.actions = iter(([2, .5], [-2, 2], [0, 0]))

        def predict(self, obs, deterministic):
            return next(self.actions), None

    cfg = make_stage_config("0")
    cfg.max_episode_steps = 3
    args = SimpleNamespace(eval_seeds=[1000], seed=1000, phase_sweep=None,
                           episodes=1, stochastic=False, trajectory_file="trace.json", stage="0")
    supervisor = FakeSupervisor()
    supervisor.devices["ps0"].getValue = lambda: 2048.0
    env = SentinelEscapeEnv(supervisor, cfg)
    recorded = evaluate(env, ScriptedPolicy(), args)
    ep = recorded["episodes"][0]
    assert recorded["meta"]["trajectory_schema_version"] == 3
    assert len(ep["robot_headings"]) == len(ep["robot"]) == 4
    np.testing.assert_allclose(ep["wheel_commands_rad_s"], [[6.28, 3.14], [-6.28, 6.28], [0, 0]])
    assert ep["ir_max_normalized"] == [.5] * 3
    assert ep["front_ir_normalized"] == [.5] * 3
    assert ep["near_wall"] == [True] * 3
    assert ep["robot"][1] != ep["robot"][0]
    assert ep["robot"][1] == ep["robot"][2] == ep["robot"][3]
    assert ep["robot_headings"][1] != ep["robot_headings"][2]
    assert ep["robot_headings"][2] == ep["robot_headings"][3]
    args.trajectory_file = None
    plain = evaluate(env, ScriptedPolicy(), args)
    assert plain["summary"] == recorded["summary"]
    assert plain["episodes"][0] == {k: v for k, v in ep.items() if k not in TRAJECTORY_FIELDS}


def test_encounter_starts_safe_mixed_and_reproducible():
    from logic import can_see, segment_hits_box
    cfg = make_stage_config('2')
    cfg.arena.encounter_start_probability = 0.6
    env = SentinelEscapeEnv(FakeSupervisor(), cfg)
    def sample():
        rows = []
        for k in range(100):
            _, info = env.reset(seed=123 if k == 0 else None)
            xy, heading = env._robot_pose()
            rows.append((xy, heading, info['encounter_start']))
            assert not env.checkpoint_reached
            if info['encounter_start']:
                assert -0.35 <= xy[0] <= -0.18 and -0.70 <= xy[1] <= -0.48
                for cx, cy, sx, sy in cfg.arena.obstacles:
                    assert not segment_hits_box(xy, xy, (cx, cy, sx + .14, sy + .14))
                assert not any(can_see(s.position, s.heading, xy, cfg.sentinels.detection_range,
                                      cfg.sentinels.detection_half_angle, cfg.arena.obstacles)
                               for s in env.sentinels)
            else:
                assert xy == cfg.arena.spawn
            _, _, _, _, step_info = env.step([0, 0])
            assert step_info["encounter_start"] == info["encounter_start"]
        return rows
    rows = sample()
    assert rows == sample()
    assert 40 < sum(r[2] for r in rows) < 80


def test_local_starts_cannot_leak_into_cli_evaluation():
    with pytest.raises(SystemExit):
        parse_args(['--mode', 'eval', '--stage', '2', '--encounter-start-probability', '.6'])
    with pytest.raises(SystemExit):
        parse_args(['--mode', 'train', '--stage', '1', '--encounter-start-probability', '.6'])
