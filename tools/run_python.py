"""Train, evaluate or check in the Python simulator, without Webots. Same arguments as the controller.

python tools/run_python.py --mode eval --stage 3 --model models/stage3_init.zip --noise-scale 1 \
    --episodes 50 --eval-seeds 31000 --results-file logs/python_eval.json
"""
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "controllers" / "sentinel_agent"))
import torch  # noqa: E402

from pysim import make_python_env  # noqa: E402
from sentinel_agent import LOGS_DIR, MONITOR_KEYS, build_configs, parse_args, run_check, run_eval, run_train  # noqa: E402


def monitored_env(env_cfg, seed, path):
    """Run in a worker process: one room with its own random stream and episode log."""
    from stable_baselines3.common.monitor import Monitor

    return Monitor(make_python_env(env_cfg, seed), filename=path, info_keywords=MONITOR_KEYS)


def main(argv=None):
    args = parse_args(argv)
    if args.mode not in ("check", "train", "eval"):
        raise SystemExit("run_python.py supports --mode check, train and eval")
    if args.show_lidar:
        raise SystemExit("--show-lidar draws in the Webots 3D view; open a demo world in Webots instead")
    torch.set_num_threads(1)  # small networks are faster on one thread
    env_cfg, ppo_cfg = build_configs(args)
    if args.mode == "train" and args.envs > 1:
        from stable_baselines3.common.vec_env import SubprocVecEnv
        LOGS_DIR.mkdir(exist_ok=True)
        env = SubprocVecEnv([partial(monitored_env, env_cfg, 1000 * args.train_seed + i,
                                     str(LOGS_DIR / f"{args.run_name}_{i}.monitor.csv")) for i in range(args.envs)])
        try:
            run_train(env, args, ppo_cfg)
        finally:
            env.close()
        return
    env = make_python_env(env_cfg, args.train_seed if args.mode == "train" else args.seed)
    if args.mode == "check":
        run_check(env, args.episodes)
    elif args.mode == "train":
        run_train(env, args, ppo_cfg)
    else:
        run_eval(env, args)


if __name__ == "__main__":
    main()
