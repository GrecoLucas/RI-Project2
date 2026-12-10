"""Reproduce the vertical-sentinel curriculum experiment in Webots.

Run with the project's virtualenv Python. Outputs go to logs/vertical_curriculum;
existing stage models are never overwritten. --part chooses an independent phase.
"""

import argparse
import json

from run_webots import ROOT, run

OUTPUT = "logs/vertical_curriculum"
SEEDS = ["1000", "2000", "3000", "4000"]


def evaluation_jobs(label, model):
    base = ["--mode", "eval", "--stage", "2", "--model", model]
    for mode in ("stochastic", "deterministic"):
        name = f"{label}_{mode}"
        yield name, base + ["--episodes", "50", "--eval-seeds", *SEEDS,
                            "--results-file", f"{OUTPUT}/{name}.json"] + (
                                ["--stochastic"] if mode == "stochastic" else [])
    name = f"{label}_phase_sweep"
    yield name, base + ["--episodes", "20", "--seed", "5000", "--phase-sweep", "1",
                       "--results-file", f"{OUTPUT}/{name}.json",
                       "--trajectory-file", f"{OUTPUT}/{name}_trajectories.json"]


def jobs(part):
    if part in ("all", "baseline"):
        yield from evaluation_jobs("baseline", "models/stage2_final.zip")
    if part in ("all", "train"):
        yield "vertical_warmup", ["--mode", "train", "--stage", "2", "--sentinel-ids", "1",
                                  "--model", "models/stage1_final.zip", "--timesteps", "300000",
                                  "--ent-coef", "0.01", "--train-seed", "0",
                                  "--run-name", "stage2_vertical_warmup"]
        yield "vertical_full", ["--mode", "train", "--stage", "2",
                                "--model", "models/stage2_vertical_warmup_final.zip",
                                "--timesteps", "400000", "--ent-coef", "0.005",
                                "--train-seed", "0", "--run-name", "stage2_vertical"]
    if part in ("all", "evaluate"):
        yield from evaluation_jobs("vertical", "models/stage2_vertical_final.zip")


def complete(name, args):
    manifest = ROOT / OUTPUT / f"{name}.run.json"
    if not manifest.exists():
        return False
    data = json.loads(manifest.read_text())
    def arguments(tokens):
        result = {}
        for token in tokens:
            if token.startswith("--"):
                key = token
                result[key] = []
            else:
                result[key].append(token)
        return result

    if data["status"] != "complete" or arguments(data["controller_args"][:len(args)]) != arguments(args):
        return False
    if "--results-file" in args:
        return (ROOT / args[args.index("--results-file") + 1]).exists()
    return (ROOT / "models" / (args[args.index("--run-name") + 1] + "_final.zip")).exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["all", "baseline", "train", "evaluate"], default="all")
    parser.add_argument("--resume", action="store_true", help="skip completed jobs with matching arguments")
    options = parser.parse_args()
    for name, args in jobs(options.part):
        if options.resume and complete(name, args):
            print(f"Skipping completed {name}", flush=True)
        else:
            run(name, args)
