"""Replay open-loop wheel commands and record what the simulator does with them.

Used to compare Webots with the Python simulator (pysim.py): the same trials run in both, without a
policy or a reward. A trial is {"name", "pose": [x, y, heading], "commands": [[left, right], ...]}
(commands in rad/s); the obstacles are those of the chosen stage.
"""
import math

from logic import IR_MAX_VALUE


def record_motion(env, trials):
    rows = []
    for trial in trials:
        x, y, heading = trial["pose"]
        env.left_motor.setVelocity(0.0)
        env.right_motor.setVelocity(0.0)
        env.trans_field.setSFVec3f([x, y, env.spawn_z])
        env.rot_field.setSFRotation([0.0, 0.0, 1.0, heading])
        env.self_node.resetPhysics()
        env._sim_step()
        states, ir = [], []

        def record():
            p, r = env.self_node.getPosition(), env.self_node.getOrientation()
            # x, y, heading, height and how far the robot leans (angle of its vertical axis)
            states.append([p[0], p[1], math.atan2(r[3], r[0]), p[2], math.acos(max(-1.0, min(1.0, r[8])))])
            ir.append([v / IR_MAX_VALUE for v in env._ir_values()])

        record()
        for left, right in trial["commands"]:
            env.left_motor.setVelocity(left)
            env.right_motor.setVelocity(right)
            env._sim_step()
            record()
        rows.append({**trial, "states": states, "ir": ir})
    return {"meta": {"dt": env.dt, "obstacles": env.cfg.arena.obstacles,
                     "state": ["x", "y", "heading", "z", "tilt"]}, "trials": rows}
