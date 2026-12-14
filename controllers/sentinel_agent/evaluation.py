"""Evaluation records and diagnostics; no Webots import required."""

from __future__ import annotations

import dataclasses
import math
import statistics

from logic import distance, line_of_sight

TRAJECTORY_FIELDS = frozenset({
    "robot", "robot_headings", "sentinels", "sentinel_headings", "sentinel_states",
    "sentinel_speeds", "wheel_commands_rad_s", "ir_max_normalized", "front_ir_normalized", "near_wall",
})


def summarize(episodes, dt):
    n = len(episodes)
    counts = {key: sum(ep["outcome"] == key for ep in episodes)
              for key in ("success", "detected", "collision", "timeout")}
    successes = [ep["steps"] * dt for ep in episodes if ep["outcome"] == "success"]
    # Wilson interval describes evaluation sampling, not variation between trained models.
    p, z = counts["success"] / n, 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    detections = {}
    for ep in episodes:
        for i in ep["detected_by"]:
            detections[str(i)] = detections.get(str(i), 0) + 1
    contact = (sum(ep["body_contact_s"] for ep in episodes)
               if all("body_contact_s" in ep for ep in episodes) else None)
    return {"episodes": n, **counts, "success_rate": p,
            "success_wilson_95": [centre - radius, centre + radius],
            "successful_duration_mean_s": statistics.mean(successes) if successes else None,
            "successful_duration_median_s": statistics.median(successes) if successes else None,
            "detected_by": detections,
            # Real wall contact, from the robot position (the IR flag misses ~92% of it).
            # None for records made before this was measured, never a misleading 0.
            "body_contact_mean_s": contact / n if contact is not None else None,
            "body_contact_fraction": (contact / (sum(ep["steps"] for ep in episodes) * dt)
                                      if contact is not None else None),
            "detections_during_turn": sum(any(state == "turning" for state in
                ep.get("detected_states", {}).values()) for ep in episodes),
            "detector_state_counts": {state: sum(value == state for ep in episodes
                for value in ep.get("detected_states", {}).values())
                for state in ("moving", "stopped", "turning")}}


def evaluate(env, model, args):
    seeds = args.eval_seeds or [args.seed]
    sweep = args.phase_sweep
    if sweep is not None and sweep not in env.sentinel_ids:
        raise ValueError("--phase-sweep must identify an active sentinel")
    episodes, by_seed = [], {}
    dt = env.dt
    for seed in seeds:
        if args.stochastic:
            model.set_random_seed(seed)
        block = []
        for ep in range(args.episodes):
            phase = ep / args.episodes if sweep is not None else None
            options = {"sentinel_phases": {sweep: phase}} if sweep is not None else None
            # Sweep: every other sentinel starts identically. Multi-seed evaluation:
            # preserve the legacy stream of patrol phases within each seed block.
            obs, _ = env.reset(seed=seed if ep == 0 or sweep is not None else None, options=options)
            if args.stochastic and (args.eval_seeds or sweep is not None):
                # Common action RNG seed per episode, independent of previous episode length.
                model.set_random_seed(seed + ep if sweep is None else seed)
            initial = [{"id": i, "position": list(s.position), "heading": s.heading}
                       for i, s in zip(env.sentinel_ids, env.sentinels)]
            robot_xy, sentinel_xy, headings, states, speeds = [], [], [], [], []
            robot_headings, wheel_commands, ir_max, near_walls = [], [], [], []
            front_ir = []

            def record():
                if args.trajectory_file:
                    xy, heading = env._robot_pose()
                    robot_xy.append([round(v, 5) for v in xy])
                    robot_headings.append(heading)
                    sentinel_xy.append([[round(v, 5) for v in s.position] for s in env.sentinels])
                    headings.append([s.heading for s in env.sentinels])
                    states.append([s.state for s in env.sentinels])
                    speeds.append([s.current_speed for s in env.sentinels])

            record()
            done, total = False, 0.0
            path_length, approach_slow_steps, hidden_slow_steps = 0.0, 0, 0
            crossed_wall_step = None
            body_contact_steps = 0
            prev_xy, _ = env._robot_pose()
            while not done:
                action, _ = model.predict(obs, deterministic=not args.stochastic)
                obs, reward, terminated, truncated, info = env.step(action)
                if args.trajectory_file:
                    # Commands at index k produced the transition from state k to k+1.
                    # IR and wall flags describe the state at the END of that interval.
                    wheel_commands.append(info["wheel_commands_rad_s"])
                    ir_max.append(info["ir_max_normalized"])
                    front_ir.append(info["front_ir_normalized"])
                    near_walls.append(info["near_wall"])
                done, total = terminated or truncated, total + reward
                body_contact_steps += info["body_contact"]
                xy, _ = env._robot_pose()
                moved = distance(prev_xy, xy)
                path_length += moved
                # Stage-2 approach to the bottom wall. Slow movement is only a proxy:
                # it can mean waiting, rotating or being stuck, not necessarily deliberate hiding.
                approach = not env.checkpoint_reached and -0.3 <= xy[0] <= 0.15 and xy[1] < -0.35
                if approach and moved / dt < 0.01:
                    approach_slow_steps += 1
                    for i, s in zip(env.sentinel_ids, env.sentinels):
                        if i == 1 and not line_of_sight(s.position, xy, env.cfg.arena.obstacles):
                            hidden_slow_steps += 1
                if crossed_wall_step is None and xy[0] >= 0.1:
                    crossed_wall_step = info["steps"]
                prev_xy = xy
                record()
            outcome = "success" if info["is_success"] else ("detected" if info["detected"] else
                       "collision" if info["collided"] else "timeout")
            row = {"episode": ep, "seed": seed, "outcome": outcome, "steps": info["steps"],
                   "return": total, "checkpoint_reached": info["checkpoint_reached"],
                   "detected_by": info["detected_by"], "detected_states": info.get("detected_states", {}), "initial_sentinels": initial,
                   "phase": phase, "final_position": list(xy), "path_length_m": path_length,
                   "approach_slow_s": approach_slow_steps * dt,
                   "approach_hidden_slow_s": hidden_slow_steps * dt,
                   "crossed_wall_step": crossed_wall_step,
                   "body_contact_s": body_contact_steps * dt}
            if args.trajectory_file:
                row.update(robot=robot_xy, sentinels=sentinel_xy, sentinel_headings=headings,
                           sentinel_states=states, sentinel_speeds=speeds,
                           robot_headings=robot_headings, wheel_commands_rad_s=wheel_commands,
                           ir_max_normalized=ir_max, front_ir_normalized=front_ir, near_wall=near_walls)
            block.append(row)
            print(f"[eval] seed={seed} episode={ep}: {outcome:8s} steps={info['steps']} "
                  f"detected_by={info['detected_by']}", flush=True)
        episodes.extend(block)
        by_seed[str(seed)] = summarize(block, dt)
    import gymnasium
    import stable_baselines3
    import torch

    cfg = env.cfg
    return {"meta": {"stage": args.stage, "stochastic": args.stochastic, "seed": args.seed, "seeds": seeds,
                     "trajectory_schema_version": 3,
                     "phase_sweep": sweep, "control_period_s": dt,
                     "action_seed_protocol": "per_episode" if args.eval_seeds or sweep is not None else "legacy_stream",
                     "versions": {"gymnasium": gymnasium.__version__,
                                  "stable_baselines3": stable_baselines3.__version__, "torch": torch.__version__},
                     "arena": dataclasses.asdict(cfg.arena), "config": dataclasses.asdict(cfg),
                     "sentinels": {"ids": env.sentinel_ids,
                                   "routes": [s.waypoints for s in env.sentinels],
                                   "detection_range": cfg.sentinels.detection_range,
                                   "detection_half_angle": cfg.sentinels.detection_half_angle}},
            "summary": summarize(episodes, dt), "by_seed": by_seed, "episodes": episodes}
