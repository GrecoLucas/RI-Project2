"""Measure all IR sensors at controlled poses, without a policy or reward feedback."""
import dataclasses
import math

from logic import IR_MAX_VALUE


def calibrate(env):
    # Distances are robot-centre to obstacle face, avoiding assumptions about
    # the exact collision body radius. Stage 2's bottom wall has left face x=-.05.
    distances = [.036, .04, .045, .05, .06, .08, .12, .20]
    angles = [-90, -60, -30, -15, 0, 15, 30, 60, 90, 180]
    rows = []
    for distance in distances:
        for angle in angles:
            env.reset(seed=38000)
            env.trans_field.setSFVec3f([-.05 - distance, -.70, env.spawn_z])
            env.rot_field.setSFRotation([0, 0, 1, math.radians(angle)])
            env.self_node.resetPhysics()
            for _ in range(10):
                env._sim_step()
            readings, poses = [], []
            for _ in range(30):
                env._sim_step()
                xy, heading = env._robot_pose()
                readings.append([v / IR_MAX_VALUE for v in env._ir_values()])
                poses.append([*xy, heading])
            rows.append({"centre_distance_m": distance, "heading_deg": angle,
                         "ir_normalized": readings, "poses": poses})
    return {"meta": {"stage": 2, "config": dataclasses.asdict(env.cfg), "seed": 38000,
                     "motors_rad_s": [0, 0], "settle_steps": 10, "samples_per_pose": 30,
                     "dt": env.dt, "face_x": -.05, "robot_y": -.7}, "poses": rows}
