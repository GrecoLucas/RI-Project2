"""Webots controller entry point for the Dynamic Sentinel Experiment.

Webots starts this file as the controller of the e-puck ``AGENT`` robot (which
has ``supervisor TRUE``). Arguments come from the robot's ``controllerArgs``
field in the world file, or from the command line when the controller is
started as an extern controller (``webots-controller``).

Modes:
    check  - random actions for a few episodes + Gymnasium API check (no training)
    train  - train PPO (optionally continue from --model)
    record-motion - replay wheel commands and record the motion (see motion_recording.py)
    eval   - evaluate deterministic or sampled actions and save statistics

Examples (controllerArgs):
    "--mode" "eval" "--stage" "1" "--model" "models/stage1_final.zip"
    "--mode" "train" "--timesteps" "300000" "--sentinels" "0"
    "--mode" "eval" "--model" "models/ppo_sentinel_final.zip" "--episodes" "20"
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from config import STAGES, EnvConfig, PPOConfig, make_stage_config
from env import SentinelEscapeEnv, SimulationEnded

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
LOGS_DIR = REPO_ROOT / "logs"
MONITOR_KEYS = ("is_success", "detected", "collided", "checkpoint_reached", "encounter_start")


def parse_args(argv):
    p = argparse.ArgumentParser(description="Dynamic Sentinel Experiment controller")
    p.add_argument("--mode", choices=["check", "train", "eval", "calibrate-wall", "record-motion"], default="check")
    p.add_argument("--stage", choices=sorted(STAGES), default=None,
                   help="project stage preset (see docs/stages); without it the config.py defaults are used")
    p.add_argument("--map", default=None,
                   help="stage 4 only: hand-made room 00-09 (see MAPS in config.py); default 00")
    p.add_argument("--patrol-motion", choices=["gradual", "instant"], default="gradual",
                   help="sentinel braking/turning profile; instant reproduces historical motion")
    p.add_argument("--wall-penalty-mode", choices=["legacy", "drive", "contact"], default=None,
                   help="override the stage's wall penalty (stages 0-2: legacy, stage 3: contact)")
    p.add_argument("--wall-ir-threshold", type=float, default=None,
                   help="normalized IR threshold; required for opt-in drive penalty")
    p.add_argument("--sentinels", type=int, default=None, help="override number of active sentinels")
    p.add_argument("--sentinel-ids", type=int, nargs="+", default=None,
                   help="activate only these population IDs, preserving their observation slots")
    p.add_argument("--encounter-start-probability", type=float, default=0.0, help="train Stage 2: fraction of local starts near the bottom-wall encounter")
    p.add_argument("--checkpoint-every", type=int, default=25000, help="training steps between saved checkpoints")
    p.add_argument("--envs", type=int, default=1,
                   help="train: rooms simulated in parallel (only in tools/run_python.py)")
    p.add_argument("--train-seed", type=int, default=0, help="RNG seed for new/continued training")
    p.add_argument("--timesteps", type=int, default=None, help="override PPO total timesteps")
    p.add_argument("--ent-coef", type=float, default=None,
                   help="override PPO entropy coefficient (more exploration), also when continuing a model")
    p.add_argument("--model", type=str, default=None, help="model .zip to load (eval, or continue training)")
    p.add_argument("--episodes", type=int, default=10, help="episodes for check/eval")
    p.add_argument("--run-name", type=str, default="ppo_sentinel", help="prefix for saved models/logs")
    p.add_argument("--realtime", action="store_true", help="train in real-time instead of fast mode")
    p.add_argument("--fast", action="store_true", help="run check/eval in fast mode (headless evaluations)")
    p.add_argument("--stochastic", action="store_true",
                   help="eval: sample actions from the policy instead of always taking the mean action")
    p.add_argument("--wait-probe", action="store_true", help="evaluation-only scripted S1 wait diagnostic")
    p.add_argument("--show-lidar", action="store_true",
                   help="stage 3+: draw the virtual lidar rays in the 3D view (visual only, for demos)")
    p.add_argument("--trajectory-file", type=str, default=None,
                   help="eval: save every episode's robot/sentinel positions to this JSON file "
                        "(plot it with tools/plot_trajectories.py)")
    p.add_argument("--noise-scale", type=float, default=None, help="eval: scale learned action standard deviation (0..1)")
    p.add_argument("--seed", type=int, default=1000,
                   help="seed of the eval episodes (same seed -> same sentinel start points)")
    p.add_argument("--eval-seeds", type=int, nargs="+", default=None,
                   help="evaluate --episodes per seed; save per-seed and pooled statistics")
    p.add_argument("--trials-file", type=str, default=None,
                   help="record-motion: JSON list of start poses and wheel commands to replay")
    p.add_argument("--results-file", type=str, default=None, help="compact evaluation JSON")
    p.add_argument("--phase-sweep", type=int, default=None, metavar="SENTINEL_ID",
                   help="sweep this sentinel's starting phase over --episodes; fix all others")
    p.add_argument("--quit", action="store_true", help="quit Webots when done (useful for headless runs)")
    p.add_argument("--log-file", type=str, default=None,
                   help="also write all output (incl. errors) to this file - useful for headless runs")
    args = p.parse_args(argv)
    if args.map is not None and args.stage != "4":
        p.error("--map needs --stage 4")
    if args.wait_probe and (args.mode != "eval" or args.stage != "2" or args.sentinels is not None or args.sentinel_ids is not None):
        p.error("--wait-probe requires evaluation of full Stage 2")
    if args.wall_ir_threshold is not None and not 0 < args.wall_ir_threshold < 1:
        p.error("--wall-ir-threshold must be in (0, 1)")
    if args.wall_penalty_mode == "drive" and args.wall_ir_threshold is None:
        p.error("--wall-penalty-mode drive requires an explicit --wall-ir-threshold")
    if args.mode == "calibrate-wall" and (args.stage != "2" or not args.results_file):
        p.error("wall calibration requires --stage 2 --results-file PATH")
    if args.mode == "record-motion" and not (args.trials_file and args.results_file):
        p.error("record-motion requires --trials-file PATH --results-file PATH")
    if args.noise_scale is not None and not 0 <= args.noise_scale <= 1:
        p.error("--noise-scale must be in [0, 1]")
    if not 0 <= args.encounter_start_probability <= 1:
        p.error("--encounter-start-probability must be in [0, 1]")
    if args.encounter_start_probability and (args.mode != "train" or args.stage != "2"):
        p.error("local encounter starts require --mode train --stage 2")
    if args.checkpoint_every < 1:
        p.error("--checkpoint-every must be positive")
    if args.envs < 1 or 2048 % args.envs:
        p.error("--envs must divide 2048 (1, 2, 4, 8, 16)")
    if args.episodes < 1:
        p.error("--episodes must be positive")
    if args.sentinels is not None and args.sentinel_ids is not None:
        p.error("use --sentinels or --sentinel-ids, not both")
    if args.eval_seeds and len(set(args.eval_seeds)) != len(args.eval_seeds):
        p.error("--eval-seeds must be distinct")
    return args


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def run_check(env: SentinelEscapeEnv, episodes: int) -> None:
    from stable_baselines3.common.env_checker import check_env

    check_env(env, warn=True)
    print("[check] Gymnasium API check passed")
    for ep in range(episodes):
        obs, _ = env.reset()
        total, done, info = 0.0, False, {}
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            total += r
            done = term or trunc
        print(f"[check] episode {ep}: return={total:.2f} steps={info['steps']} "
              f"checkpoint={info['checkpoint_reached']} detected={info['detected']} success={info['is_success']}")


def run_train(env: SentinelEscapeEnv, args, ppo_cfg: PPOConfig) -> None:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.monitor import Monitor

    MODELS_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)
    if args.envs > 1:
        menv = env  # parallel rooms, already monitored (tools/run_python.py)
    else:
        menv = Monitor(env, filename=str(LOGS_DIR / f"{args.run_name}.monitor.csv"), info_keywords=MONITOR_KEYS)
    # Parallel rooms share one rollout of the same total size, so PPO updates equally often.
    rollout = ppo_cfg.n_steps // args.envs

    # TensorBoard is optional: without it SB3 would crash at learn(), so fall back to console logs.
    tb_log = str(LOGS_DIR)
    if importlib.util.find_spec("tensorboard") is None:
        print("[train] WARNING: tensorboard not installed -> no TensorBoard logs "
              "(pip install -r requirements.txt to enable them)")
        tb_log = None

    if args.model:
        print(f"[train] continuing from {args.model}")
        model = PPO.load(resolve(args.model), env=menv, device=ppo_cfg.device, tensorboard_log=tb_log,
                         ent_coef=ppo_cfg.ent_coef, seed=ppo_cfg.seed, n_steps=rollout)
        # A saved checkpoint also carries rolling episode statistics from its old task.
        # Start fresh logs so early curriculum metrics describe this environment.
        model.ep_info_buffer = None
        model.ep_success_buffer = None
    else:
        model = PPO(
            "MlpPolicy",
            menv,
            learning_rate=ppo_cfg.learning_rate,
            n_steps=rollout,
            batch_size=ppo_cfg.batch_size,
            n_epochs=ppo_cfg.n_epochs,
            gamma=ppo_cfg.gamma,
            gae_lambda=ppo_cfg.gae_lambda,
            ent_coef=ppo_cfg.ent_coef,
            seed=ppo_cfg.seed,
            device=ppo_cfg.device,
            tensorboard_log=tb_log,
            verbose=1,
        )

    callback = CheckpointCallback(
        save_freq=max(1, ppo_cfg.checkpoint_every // args.envs), save_path=str(MODELS_DIR), name_prefix=args.run_name
    )
    model.learn(
        total_timesteps=ppo_cfg.total_timesteps,
        callback=callback,
        tb_log_name=args.run_name,
        reset_num_timesteps=not bool(args.model),
    )
    out = MODELS_DIR / f"{args.run_name}_final.zip"
    model.save(out)
    print(f"[train] saved final model to {out}")


def run_eval(env: SentinelEscapeEnv, args) -> None:
    from stable_baselines3 import PPO

    if not args.model:
        raise SystemExit("[eval] --model is required")
    model = PPO.load(resolve(args.model), device="cpu")
    from evaluation import TRAJECTORY_FIELDS, evaluate
    if args.noise_scale is not None:
        import math
        import torch
        args.stochastic = args.noise_scale > 0
        if 0 < args.noise_scale < 1:
            with torch.no_grad():
                model.policy.log_std.add_(math.log(args.noise_scale))

    if args.wait_probe:
        from wait_probe import WaitProbe
        model = WaitProbe(model, env)
    data = evaluate(env, model, args)
    if args.wait_probe:
        for episode, record in zip(data["episodes"], model.records):
            episode["wait_probe"] = record
    data["meta"]["wait_probe"] = args.wait_probe
    data["meta"]["noise_scale"] = args.noise_scale
    data["meta"]["model"] = args.model
    data["meta"]["model_sha256"] = hashlib.sha256(resolve(args.model).read_bytes()).hexdigest()
    for path, trajectories in ((args.results_file, False), (args.trajectory_file, True)):
        if path:
            out = resolve(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            result = data if trajectories else {
                **data, "episodes": [{k: v for k, v in ep.items()
                                      if k not in TRAJECTORY_FIELDS}
                                     for ep in data["episodes"]]}
            out.write_text(json.dumps(result, indent=None if trajectories else 2), encoding="utf-8")
            print(f"[eval] saved {out}", flush=True)
    print("[eval] " + json.dumps(data["summary"]), flush=True)


class _Tee:
    """Duplicate a stream into a log file (line-buffered)."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, data):
        self.stream.write(data)
        self.log.write(data)
        self.log.flush()

    def flush(self):
        self.stream.flush()
        self.log.flush()


def build_configs(args):
    """Environment and PPO settings chosen by the command line (same for Webots and the Python simulator)."""
    env_cfg = make_stage_config(args.stage, args.map) if args.stage is not None else EnvConfig()
    ppo_cfg = PPOConfig()
    if args.sentinels is not None:
        env_cfg.sentinels.num_sentinels = args.sentinels
    if args.patrol_motion == "instant":
        env_cfg.sentinels.slowdown_distance = 0.0
    env_cfg.arena.encounter_start_probability = args.encounter_start_probability
    if args.wall_penalty_mode is not None:
        env_cfg.wall_penalty_mode = args.wall_penalty_mode
    if args.wall_ir_threshold is not None:
        env_cfg.wall_ir_threshold = args.wall_ir_threshold
    env_cfg.sentinels.active_ids = args.sentinel_ids
    if args.show_lidar:
        if env_cfg.lidar.enabled:
            env_cfg.lidar.draw = True
        else:
            print("[main] --show-lidar ignored: this stage has no lidar (use --stage 3)")
    ppo_cfg.seed = args.train_seed
    ppo_cfg.checkpoint_every = args.checkpoint_every
    if args.ent_coef is not None:
        ppo_cfg.ent_coef = args.ent_coef
    if args.timesteps is not None:
        ppo_cfg.total_timesteps = args.timesteps
    return env_cfg, ppo_cfg


def main() -> None:
    from controller import Supervisor  # provided by Webots; CLI helpers remain testable

    args = parse_args(sys.argv[1:])
    if args.envs > 1:
        raise SystemExit("--envs needs the Python simulator: use tools/run_python.py")
    if args.log_file:
        log_path = resolve(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "a", encoding="utf-8")
        sys.stdout = _Tee(sys.stdout, log)
        sys.stderr = _Tee(sys.stderr, log)
    robot = Supervisor()

    env_cfg, ppo_cfg = build_configs(args)

    fast = (args.mode == "train" and not args.realtime) or args.fast
    robot.simulationSetMode(
        Supervisor.SIMULATION_MODE_FAST if fast else Supervisor.SIMULATION_MODE_REAL_TIME
    )

    env = SentinelEscapeEnv(robot, env_cfg)
    stage_desc = f"{args.stage} ({STAGES[args.stage]})" if args.stage is not None else "none (config.py defaults)"
    print(f"[main] stage={stage_desc}" + (f" map={args.map or '00'}" if args.stage == "4" else ""))
    print(f"[main] mode={args.mode} sentinel_ids={env.sentinel_ids} "
          f"random_start_phase={env_cfg.sentinels.random_start_phase} "
          f"obs_dim={env.observation_space.shape[0]}")
    try:
        if args.mode == "check":
            run_check(env, args.episodes)
        elif args.mode == "train":
            run_train(env, args, ppo_cfg)
        elif args.mode == "calibrate-wall":
            from wall_calibration import calibrate
            out = resolve(args.results_file)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(calibrate(env), indent=2) + "\n")
            print(f"[calibrate-wall] saved {out}", flush=True)
        elif args.mode == "record-motion":
            from motion_recording import record_motion
            out = resolve(args.results_file)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(record_motion(env, json.loads(resolve(args.trials_file).read_text()))))
            print(f"[record-motion] saved {out}", flush=True)
        else:
            run_eval(env, args)
    except SimulationEnded:
        print("[main] simulation ended by Webots")
        return
    finally:
        env.close()

    if args.quit:
        robot.simulationQuit(0)
    else:
        robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)


if __name__ == "__main__":
    main()
