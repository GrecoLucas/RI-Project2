from types import SimpleNamespace
import math
import numpy as np
from config import make_stage_config
from wait_probe import WaitProbe


def test_wait_stops_only_in_cover_and_releases_once_then_resets():
    class Policy:
        def predict(self, obs, deterministic): return np.ones(2), None
    s = SimpleNamespace(position=(.25, -.7), heading=math.pi/2, state="moving")
    env = SimpleNamespace(steps=0, dt=.064, checkpoint_reached=False, sentinel_ids=[1],
                          sentinels=[s], cfg=make_stage_config("2"), _robot_pose=lambda: ((-.09,-.55),0))
    p = WaitProbe(Policy(), env)
    assert (p.predict(None, False)[0] == 0).all()
    env.steps = 1
    s.heading = -math.pi/2
    assert (p.predict(None, False)[0] == 1).all()
    s.heading = math.pi/2
    assert (p.predict(None, False)[0] == 1).all()
    env.steps = 0
    assert (p.predict(None, False)[0] == 0).all()
    env.steps = 1
    env._robot_pose = lambda: ((.1,-.4),0)
    assert (p.predict(None, False)[0] == 1).all()
