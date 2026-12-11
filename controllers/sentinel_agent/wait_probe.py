"""Evaluation-only scripted wait probe; not a learned policy or safety guarantee."""
import math
import numpy as np
from logic import line_of_sight


class WaitProbe:
    def __init__(self, policy, env):
        self.policy, self.env = policy, env
        self.records = []

    def set_random_seed(self, seed):
        self.policy.set_random_seed(seed)

    def predict(self, obs, deterministic):
        action, state = self.policy.predict(obs, deterministic=deterministic)
        env = self.env
        if env.steps == 0:
            self.released = False
            self.records.append({"wait_steps": 0, "triggered": False, "release": None})
        row = self.records[-1]
        xy, _ = env._robot_pose()
        if self.released or env.checkpoint_reached:
            return action, state
        s = env.sentinels[env.sentinel_ids.index(1)]
        zone = -.15 <= xy[0] <= -.07 and -.58 <= xy[1] <= -.50
        hidden = not line_of_sight(s.position, xy, env.cfg.arena.obstacles)
        if not (zone and hidden):
            return action, state
        row["triggered"] = True
        # A downward-facing moving S1 below the wall lip is moving away from
        # this crossing. The policy still controls the entire subsequent path.
        window = s.state == "moving" and math.sin(s.heading) < -.9 and s.position[1] < -.55
        limit = row["wait_steps"] * env.dt >= 16
        if window or limit:
            self.released = True
            row["release"] = "window" if window else "limit"
            return action, state
        row["wait_steps"] += 1
        return np.zeros(2), state
