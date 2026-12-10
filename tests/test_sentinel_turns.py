"""Patrol timing and vision heading during gradual turns."""
import math
import pytest
from sentinels import WaypointSentinel


def patrol():
    return WaypointSentinel([(0, 0), (1, 0)], speed=0.1,
                            slowdown_distance=0.1, turn_speed=math.pi / 3,
                            stop_duration=0.3)


def test_brake_stop_turn_and_resume():
    s = patrol()
    s.reset(0.85)
    s.step(.5)
    assert s.position[0] == pytest.approx(.9)
    assert s.current_speed == pytest.approx(.1)
    s.step(1)
    assert s.position[0] == pytest.approx(.975)
    assert s.current_speed == pytest.approx(.05)
    s.step(1)
    assert s.position == pytest.approx((1, 0))
    assert s.current_speed == pytest.approx(0)
    assert s.state == 'stopped'
    assert s.heading == pytest.approx(0)
    s.step(.3)
    assert s.state == 'turning'
    s.step(1.5)
    assert s.heading == pytest.approx(math.pi / 2)
    assert s.position == pytest.approx((1, 0))
    assert s.current_speed == 0
    s.step(1.5)
    assert s.state == 'moving'
    assert abs(s.heading) == pytest.approx(math.pi)
    s.step(1)
    assert s.position[0] == pytest.approx(.975)
    assert s.current_speed == pytest.approx(.05)


def test_large_step_matches_small_steps_across_full_patrol():
    a, b = patrol(), patrol()
    a.step(40)
    for _ in range(4000):
        b.step(.01)
    assert a.position == pytest.approx(b.position, abs=1e-9)
    assert a.heading == pytest.approx(b.heading, abs=1e-9)
    assert a.current_speed == pytest.approx(b.current_speed, abs=1e-9)
    assert a.state == b.state


def test_reset_distance_preserved_with_gradual_turns():
    s = patrol()
    s.step(13)
    s.reset(1.5)
    assert s.position == pytest.approx((.5, 0))
    assert abs(s.heading) == pytest.approx(math.pi)
    assert s.state == 'moving'
    s.step(1)
    assert s.position == pytest.approx((.4, 0))


def test_short_route_and_stationary_sentinel():
    s = WaypointSentinel([(0, 0), (.02, 0)], .1, slowdown_distance=.1)
    s.step(10)
    assert 0 <= s.position[0] <= .02
    assert s.current_speed <= .1
    stopped = WaypointSentinel([(0, 0), (1, 0)], 0, slowdown_distance=.1)
    stopped.step(100)
    assert stopped.position == (0, 0)


@pytest.mark.parametrize('points', [[(0, 0), (0, 0)], [(0, 0), (1, 0), (0, 0)]])
def test_repeated_waypoints_rejected(points):
    with pytest.raises(ValueError):
        WaypointSentinel(points, .1)


def test_vision_cone_sweeps_during_stationary_turn():
    from logic import can_see
    s = patrol()
    s.reset(.85)
    s.step(2.5 + .3 + 1.5)
    assert s.state == 'turning'
    assert s.position == pytest.approx((1, 0))
    assert can_see(s.position, s.heading, (1, .2), .4, math.pi / 6)
    assert not can_see(s.position, s.heading, (1.2, 0), .4, math.pi / 6)
