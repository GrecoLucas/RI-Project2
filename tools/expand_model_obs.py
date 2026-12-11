"""Grow a trained PPO model's observation with new inputs that start with zero weight.

Stage 3 appends the lidar rays at the END of the stage-2 observation (indices 0-30 are
unchanged). This tool copies every weight of a stage-2 model into a new model with the
larger observation space; the columns of the first layer that read the new inputs start
at zero. The new model therefore acts exactly like the old one (it ignores the lidar
until training teaches it to use it), which makes the "before" of stage 3 a fair one.

Runs without Webots:
    python tools/expand_model_obs.py                       # stage2_gradual_best -> stage3_init
    python tools/expand_model_obs.py --src A.zip --dst B.zip --stage 3
"""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "controllers" / "sentinel_agent"))

from config import make_stage_config  # noqa: E402
from logic import observation_size  # noqa: E402

FIRST_LAYERS = ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight")


class _SpacesOnlyEnv(gym.Env):
    """Carries the spaces so SB3 can build the policy; it is never stepped."""

    def __init__(self, obs_dim: int, action_space):
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = action_space

    def reset(self, *, seed=None, options=None):
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        raise RuntimeError("spaces-only env")


def stage_obs_dim(stage: str) -> int:
    cfg = make_stage_config(stage)
    rays = cfg.lidar.num_rays if cfg.lidar.enabled else 0
    return observation_size(cfg.sentinels.max_sentinels, rays)


def expand_model(src: Path, dst: Path, new_obs_dim: int):
    from stable_baselines3 import PPO

    old = PPO.load(str(src), device="cpu")
    old_dim = old.observation_space.shape[0]
    if new_obs_dim < old_dim:
        raise ValueError(f"new observation ({new_obs_dim}) is smaller than the old one ({old_dim})")
    new = PPO(
        "MlpPolicy",
        _SpacesOnlyEnv(new_obs_dim, old.action_space),
        learning_rate=old.learning_rate,
        n_steps=old.n_steps,
        batch_size=old.batch_size,
        n_epochs=old.n_epochs,
        gamma=old.gamma,
        gae_lambda=old.gae_lambda,
        ent_coef=old.ent_coef,
        seed=0,
        device="cpu",
    )
    old_state = old.policy.state_dict()
    new_state = new.policy.state_dict()
    if set(old_state) != set(new_state):
        raise ValueError("policy architectures differ; only the input size may change")
    for key, value in old_state.items():
        if key in FIRST_LAYERS:
            grown = torch.zeros_like(new_state[key])
            grown[:, :old_dim] = value
            new_state[key] = grown
        else:
            if new_state[key].shape != value.shape:
                raise ValueError(f"unexpected shape change in {key}")
            new_state[key] = value.clone()
    new.policy.load_state_dict(new_state)
    dst.parent.mkdir(parents=True, exist_ok=True)
    new.save(str(dst))
    return old, new


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", default="models/stage2_gradual_best.zip")
    p.add_argument("--dst", default="models/stage3_init.zip")
    p.add_argument("--stage", default="3", help="stage whose observation size the new model gets")
    args = p.parse_args(argv)
    dim = stage_obs_dim(args.stage)
    old, _ = expand_model(ROOT / args.src, ROOT / args.dst, dim)
    print(f"expanded {args.src} ({old.observation_space.shape[0]} inputs) -> {args.dst} ({dim} inputs)")


if __name__ == "__main__":
    main()
