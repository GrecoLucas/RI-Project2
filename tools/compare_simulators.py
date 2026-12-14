"""Compare the Python simulator with Webots.

python tools/compare_simulators.py motion     # the same wheel commands in both
python tools/compare_simulators.py success    # the same trained models in both (200 episodes each)
python tools/compare_simulators.py paths      # picture of both paths, from the last motion run

Motion trials (stage-3 room, no sentinels, no policy running):
  random   random commands, held for a few steps, from random poses
  wall     driving into an obstacle at many angles
  policy   commands that a trained robot really used, from recorded episodes (includes wall contact)

Needs Webots on PATH (see tools/run_webots.py).
Output: docs/stages/results/python-simulator/
"""
import gzip
import json
import math
import sys
import time

import numpy as np

import run_python
from run_webots import ROOT, run

sys.path.insert(0, str(ROOT / "controllers" / "sentinel_agent"))
from config import STAGE2_OBSTACLES, make_stage_config  # noqa: E402
from logic import wall_distance  # noqa: E402
from motion_recording import record_motion  # noqa: E402
from pysim import make_python_env  # noqa: E402

OUT = ROOT / "docs" / "stages" / "results" / "python-simulator"
RECORDED = ROOT / "docs" / "stages" / "results" / "stage3-lidar" / "holdout_reference_trajectories.json.gz"
VMAX, STEPS = 6.28, 94  # 94 steps = 6 s


def make_trials():
    rng = np.random.default_rng(2026)
    trials = []
    while len(trials) < 40:
        p = rng.uniform(-0.9, 0.9, 2)
        if wall_distance(p, 1.0, STAGE2_OBSTACLES) > 0.1:
            commands = np.repeat(rng.uniform(-0.3, 1.0, (STEPS // 5 + 1, 2)) * VMAX, 5, axis=0)[:STEPS]
            trials.append({"name": "random", "pose": [*map(float, p), float(rng.uniform(-3.1, 3.1))],
                           "commands": commands.tolist()})
    for degrees in range(-85, 90, 10):
        left, right = rng.uniform(0.7, 1.0, 2) * VMAX
        trials.append({"name": "wall", "pose": [-0.12, -0.75, math.radians(degrees)],
                       "commands": [[float(left), float(right)]] * 47})
    episodes = json.load(gzip.open(RECORDED))["episodes"]
    for k in range(40):
        e = episodes[5 * k]
        start = int(rng.integers(0, max(1, len(e["wheel_commands_rad_s"]) - STEPS)))
        trials.append({"name": "policy", "pose": [*e["robot"][start], e["robot_headings"][start]],
                       "commands": e["wheel_commands_rad_s"][start:start + STEPS]})
    return trials


def compare(webots, python):
    """Position and heading error after 1, 3 and 6 seconds, and infrared error, per kind of trial."""
    report = {}
    for name in ("random", "wall", "policy"):
        rows = {}
        pairs = [(a, b) for a, b in zip(webots, python, strict=True) if a["name"] == name]
        for seconds in (1, 3, 6):
            k = round(seconds / 0.064)
            kept = [(np.array(a["states"]), np.array(b["states"])) for a, b in pairs if len(a["states"]) > k]
            if not kept:
                continue
            position = [math.hypot(*(a[k, :2] - b[k, :2])) * 100 for a, b in kept]
            heading = [abs(math.degrees(math.remainder(a[k, 2] - b[k, 2], 2 * math.pi))) for a, b in kept]
            travelled = [np.hypot(*np.diff(a[:k + 1, :2], axis=0).T).sum() * 100 for a, _ in kept]
            rows[f"after_{seconds}s"] = {
                "trials": len(kept), "position_error_cm_median": float(np.median(position)),
                "position_error_cm_p90": float(np.percentile(position, 90)),
                "heading_error_deg_median": float(np.median(heading)),
                "distance_travelled_cm_median": float(np.median(travelled))}
        report[name] = rows
    return report


def compare_success():
    """Same models, sentinel starts and action seeds in Webots (8 ms physics) and in Python."""
    rows = []
    for model in ("stage3_init", "stage3_lidar_50000_steps", "stage3_lidar_final"):
        row = {"model": model}
        for where in ("python", "webots"):
            path = ROOT / "logs" / f"success_{model}_{where}.json"
            args = ["--mode", "eval", "--stage", "3", "--model", f"models/{model}.zip", "--noise-scale", "1",
                    "--episodes", "50", "--eval-seeds", "51000", "52000", "53000", "54000",
                    "--results-file", str(path)]
            start = time.perf_counter()
            if where == "python":
                run_python.main(args)
            else:
                run(f"success_{model}", args, basic_timestep=8)
            summary = json.loads(path.read_text())["summary"]
            row[where] = {k: summary[k] for k in ("episodes", "success", "detected", "timeout", "success_wilson_95",
                                                  "successful_duration_mean_s", "body_contact_fraction")}
            row[where]["evaluation_seconds"] = round(time.perf_counter() - start, 1)
        rows.append(row)
        print("RESULT " + json.dumps(row), flush=True)
    (OUT / "success.json").write_text(json.dumps(rows, indent=2) + "\n")


def draw_paths(trials=12):
    """Same wheel commands, both simulators, in one picture (uses the files of the last motion run)."""
    from PIL import Image, ImageDraw, ImageFont
    from watch_python import SIZE, Canvas

    webots = json.loads((ROOT / "logs" / "compare_webots.json").read_text())["trials"]
    cfg = make_stage_config("3")
    cfg.sentinels.num_sentinels = 0
    python = record_motion(make_python_env(cfg), webots)["trials"]
    sheet = Image.new("RGB", (2 * SIZE, SIZE + 40), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=20)
    for column, (name, label) in enumerate((("random", "random commands"), ("policy", "commands of a trained robot"))):
        canvas = Canvas(cfg.arena.half_size)
        canvas.room(cfg.arena)
        # the first ones, not the best ones
        for a, b in [(a, b) for a, b in zip(webots, python) if a["name"] == name][:trials]:
            canvas.line([s[:2] for s in a["states"]], (240, 130, 20), 5)
            canvas.line([s[:2] for s in b["states"]], (20, 60, 200), 1.5)
            canvas.circle(a["states"][0][:2], 0.012, fill=(20, 20, 20))
        sheet.paste(canvas.result(), (column * SIZE, 40))
        draw.text((column * SIZE + 24, 12), f"{label}:  orange = Webots,  blue = Python", fill=(20, 20, 20), font=font)
    path = OUT / "paths.png"
    sheet.save(path)
    print(f"saved {path}")


def compare_motion():
    trials_file, webots_file = ROOT / "logs" / "compare_trials.json", ROOT / "logs" / "compare_webots.json"
    trials = make_trials()
    trials_file.write_text(json.dumps(trials))
    cfg = make_stage_config("3")
    cfg.sentinels.num_sentinels = 0
    python = record_motion(make_python_env(cfg), trials)["trials"]
    results = {}
    for step in (32, 8):
        run(f"compare_{step}ms", ["--mode", "record-motion", "--stage", "3", "--sentinels", "0",
                                  "--trials-file", str(trials_file), "--results-file", str(webots_file)],
            basic_timestep=step)
        webots = json.loads(webots_file.read_text())["trials"]
        results[f"webots_{step}ms_vs_python"] = compare(webots, python)
    (OUT / "motion.json").write_text(json.dumps(results, indent=2) + "\n")
    for key, report in results.items():
        print(key)
        for name, rows in report.items():
            for when, r in rows.items():
                print(f"  {name:7s}{when:9s} position {r['position_error_cm_median']:6.2f} cm (p90 "
                      f"{r['position_error_cm_p90']:6.2f}) heading {r['heading_error_deg_median']:6.2f} deg, "
                      f"travelled {r['distance_travelled_cm_median']:.0f} cm")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    modes = {"motion": compare_motion, "success": compare_success, "paths": draw_paths}
    if len(sys.argv) != 2 or sys.argv[1] not in modes:
        raise SystemExit(__doc__)
    modes[sys.argv[1]]()
