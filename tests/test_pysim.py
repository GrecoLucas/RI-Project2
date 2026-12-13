"""Python simulator (pysim.py): wheels, walls, infrared sensors and the full environment on top of it."""

import math

import numpy as np
import pytest

from config import ArenaConfig, make_stage_config
from logic import (ray_arena_distance, ray_box_distance, ray_circle_distance, rays_to_arena, rays_to_boxes,
                   rays_to_circles, wall_distance)
from pysim import BODY_RADIUS, PySupervisor, make_python_env


def place(sim, x, y, heading):
    sim.robot.translation.setSFVec3f([x, y, 0.0])
    sim.robot.rotation.setSFRotation([0, 0, 1, heading])


def drive(sim, left, right, steps):
    sim.left.setVelocity(left)
    sim.right.setVelocity(right)
    for _ in range(steps):
        sim.step(64)
    x, y, _ = sim.robot.getPosition()
    return x, y, sim.robot.rotation.value[3]


def test_straight_line_and_turn_in_place():
    sim = PySupervisor()
    place(sim, 0, 0, math.pi / 2)
    x, y, heading = drive(sim, 5.0, 5.0, 50)
    assert (x, y, heading) == pytest.approx((0.0, 0.02 * 5 * 3.2, math.pi / 2))
    place(sim, 0, 0, 0)
    x, y, heading = drive(sim, -2.0, 2.0, 10)
    assert (x, y) == pytest.approx((0, 0)) and heading == pytest.approx(0.02 * 4 / 0.0569 * 0.64)


def test_wall_stops_the_robot_head_on_and_lets_it_slide_at_an_angle():
    sim = PySupervisor(ArenaConfig(obstacles=[(0.5, 0.0, 0.1, 1.0)]))
    place(sim, 0.3, 0.0, 0.0)
    assert drive(sim, 6, 6, 60)[:2] == pytest.approx((0.45 - BODY_RADIUS, 0.0))
    place(sim, 0.3, -0.2, math.radians(45))
    x, y, _ = drive(sim, 6, 6, 60)
    assert x == pytest.approx(0.45 - BODY_RADIUS) and y > 0.05


def test_robot_never_enters_a_wall():
    boxes = [(0.2, 0.1, 0.3, 0.1), (0.3, 0.2, 0.1, 0.3), (-0.4, -0.95, 0.5, 0.1)]
    sim = PySupervisor(ArenaConfig(obstacles=boxes))
    rng = np.random.default_rng(0)
    place(sim, 0, -0.2, 0)
    for _ in range(3000):
        x, y, _ = drive(sim, *rng.uniform(-3, 6.28, 2), 1)
        assert wall_distance((x, y), 1.0, boxes) > BODY_RADIUS - 1e-3


def test_many_rays_at_once_match_the_single_ray_functions():
    rng = np.random.default_rng(1)
    boxes = [(0.0, -0.75, 0.1, 0.5), (0.35, 0.45, 0.5, 0.1), (-0.5, 0.35, 0.3, 0.3)]
    circles = [(0.3, 0.1), (-0.2, -0.4)]
    for _ in range(100):
        o = tuple(rng.uniform(-0.95, 0.95, 2))
        a = np.concatenate([rng.uniform(-4, 4, 20), [0, math.pi / 2, math.pi, -math.pi / 2]])
        ray = (*o, np.cos(a), np.sin(a))
        np.testing.assert_allclose(rays_to_arena(*ray, 1.0), [ray_arena_distance(o, x, 1.0) for x in a], atol=1e-9)
        np.testing.assert_allclose(rays_to_boxes(*ray, boxes),
                                   [min(ray_box_distance(o, x, b) for b in boxes) for x in a], atol=1e-9)
        np.testing.assert_allclose(rays_to_circles(*ray, circles, 0.035),
                                   [min(ray_circle_distance(o, x, c, 0.035) for c in circles) for x in a], atol=1e-9)


def test_infrared_sees_a_near_wall_on_the_right_side_and_is_one_reading_per_step():
    sim = PySupervisor()
    place(sim, 0.95, 0.0, 0.0)  # the arena wall is straight ahead
    sim.step(8)
    values = [sim.getDevice(f"ps{i}").getValue() for i in range(8)]
    assert min(values[0], values[7]) > 200 > max(values[2:6])
    assert values == [sim.getDevice(f"ps{i}").getValue() for i in range(8)]


@pytest.mark.parametrize("stage,size", [("0", 31), ("2", 31), ("3", 55)])
def test_every_stage_runs_and_repeats_with_the_same_seed(stage, size):
    def episode():
        env = make_python_env(make_stage_config(stage), seed=3)
        obs, _ = env.reset(seed=4)
        out = [obs]
        for k in range(40):
            out.append(env.step(np.array([math.sin(k), 1.0]))[0])
        return np.array(out)

    first = episode()
    assert first.shape == (41, size) and np.isfinite(first).all()
    np.testing.assert_array_equal(first, episode())


def test_a_new_room_takes_effect_without_rebuilding_the_simulator():
    arena = ArenaConfig(obstacles=[])
    sim = PySupervisor(arena)
    arena.obstacles = [(0.3, 0.0, 0.1, 1.0)]
    place(sim, 0, 0, 0)
    assert drive(sim, 6, 6, 60)[0] == pytest.approx(0.25 - BODY_RADIUS)


def test_pushing_a_wall_head_on_pins_the_robot_until_one_wheel_reverses():
    sim = PySupervisor()
    place(sim, 0.9, 0.0, 0.0)
    drive(sim, 6, 6, 20)
    assert drive(sim, 6, 2, 20)[2] == pytest.approx(0.0, abs=1e-6)  # both wheels push: pinned
    assert drive(sim, 6, -2, 5)[2] < -0.5  # one wheel reversed: free
    place(sim, 0.9, 0.0, math.radians(-15))
    drive(sim, 6, 6, 20)
    assert drive(sim, 6, 2, 5)[2] < math.radians(-25)  # leaning away from the wall: it can turn
