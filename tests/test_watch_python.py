"""The live viewer must show the simulator's own state, and a person must be able to drive."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("PIL")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from config import make_stage_config  # noqa: E402
from pysim import make_python_env  # noqa: E402
from watch_python import SIZE, Canvas, Player  # noqa: E402


def test_person_can_drive_and_the_picture_follows_the_robot():
    player = Player(make_python_env(make_stage_config("3")))
    (x, y), _ = player.env._robot_pose()
    player.wheels = (1.0, 1.0)
    for _ in range(20):
        player.step()
    (x2, y2), _ = player.env._robot_pose()
    assert x2 > x + 0.1 and y2 == pytest.approx(y, abs=1e-6)
    picture = player.picture()
    assert picture.size == (SIZE, SIZE)
    # just behind the centre, away from the white heading mark
    px, py = Canvas(1.0).at(x2 - 0.02, y2)
    assert max(picture.getpixel((round(px / 2), round(py / 2)))) < 80


def test_episodes_driven_by_a_person_do_not_count_for_the_model():
    player = Player(make_python_env(make_stage_config("0")))
    player.env.cfg.max_episode_steps = 3
    for _ in range(3):
        player.step()
    assert player.outcome == "TIME OUT" and player.finished == 0
