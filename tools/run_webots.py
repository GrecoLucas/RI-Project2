"""Run the project controller in a disposable world, using this Python's environment.

Example: python tools/run_webots.py --name smoke -- --mode eval --stage 2
         --model models/stage2_final.zip --episodes 2 --results-file logs/smoke.json
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def run(name, controller_args, timeout=7200, basic_timestep=32):
    """Run one headless simulation. ``basic_timestep`` (ms) is the physics step; the old stages use 32."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("name must contain only letters, digits, underscores or hyphens")
    webots = shutil.which("webots")
    if not webots:
        raise RuntimeError("Webots executable not found on PATH")
    log_dir = ROOT / "logs" / "vertical_curriculum"
    log_dir.mkdir(parents=True, exist_ok=True)
    console = log_dir / f"{name}.webots.log"
    controller_log = log_dir / f"{name}.controller.log"
    world = ROOT / "worlds" / f"_experiment_{name}.wbt"
    args = [*controller_args, "--fast", "--quit", "--log-file", str(controller_log)]
    source = (ROOT / "worlds" / "stage2_demo.wbt").read_text()
    source = re.sub(r"controllerArgs\s*\[.*?\]",
                    lambda _: "controllerArgs [\n    " + " ".join(json.dumps(a, ensure_ascii=False) for a in args) + "\n  ]",
                    source, flags=re.DOTALL)
    source = source.replace("basicTimeStep 32", f"basicTimeStep {basic_timestep}\n  randomSeed 0")
    world.write_text(source)
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    # Small MLPs suffer from thread oversubscription on many-core hosts.
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    command = [webots, "--mode=fast", "--no-rendering", "--batch", "--minimize", "--stdout", "--stderr", str(world)]
    manifest = {"name": name, "controller_args": args, "python": sys.executable,
                "command": command, "status": "running"}
    manifest_path = log_dir / f"{name}.run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    controller_log.write_text("")
    print(f"Starting {name}; log: {controller_log}", flush=True)
    start = time.monotonic()
    try:
        with console.open("w") as output:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    if time.monotonic() - start > timeout:
                        raise TimeoutError(f"{name} exceeded {timeout}s; see {console}")
                    content = controller_log.read_text()
                    if "Traceback (most recent call last)" in content:
                        raise RuntimeError(f"Controller failed; see {controller_log}")
                    time.sleep(2)
                if process.returncode:
                    raise RuntimeError(f"Webots exited {process.returncode}; see {console}")
                content = controller_log.read_text()
                mode = args[args.index("--mode") + 1] if "--mode" in args else "check"
                marker = {"train": "[train] saved final model", "eval": '[eval] {"episodes"',
                          "check": "[check] episode", "calibrate-wall": "[calibrate-wall] saved",
                          "record-motion": "[record-motion] saved"}[mode]
                if marker not in content:
                    raise RuntimeError(f"Controller did not complete; see {console}")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        manifest["status"] = "complete"
    except BaseException:
        manifest["status"] = "failed"
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        manifest_path.write_text(json.dumps(manifest, indent=2))
        world.unlink(missing_ok=True)
    print(f"Completed {name} in {manifest['elapsed_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("controller_args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    args = options.controller_args
    run(options.name, args[1:] if args and args[0] == "--" else args, options.timeout)
