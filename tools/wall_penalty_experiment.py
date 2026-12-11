"""Calibrate, train matched reward/control arms, select on validation, then hold out."""
import gzip
import hashlib
import json
import shutil

import numpy as np

from run_webots import ROOT, run

OUT = ROOT / "docs/stages/results/wall-penalty"
BASE = "models/stage2_gradual_best.zip"
VAL_SEEDS = [39000, 40000]
TEST_SEEDS = [41000, 42000, 43000, 44000]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_threshold():
    path = OUT / "calibration.json"
    if not path.exists():
        run("wall_calibration", ["--mode", "calibrate-wall", "--stage", "2", "--sentinels", "0",
                                 "--results-file", str(path)])
    data = json.loads(path.read_text())
    near, far = [], []
    for row in data["poses"]:
        front = np.asarray(row["ir_normalized"])[:, [0, 7]].max(axis=1)
        if row["centre_distance_m"] <= .04 and abs(row["heading_deg"]) <= 30:
            near.append(float(np.quantile(front, .05)))
        if row["centre_distance_m"] >= .045:
            far.append(float(np.quantile(front, .95)))
    lower, upper = max(far), min(near)
    assert lower < upper, "No calibration gap: do not automatically select a threshold"
    threshold = round((lower + upper) / 2, 4)
    result = {"threshold": threshold, "max_far_q95": lower, "min_near_q05": upper,
              "rule": "midpoint: max per-pose far q95 and min per-pose near q05; rounded to 4 decimals",
              "near": "centre distance <=0.04 m and abs(heading)<=30 degrees",
              "far": "centre distance >=0.045 m, all sampled headings",
              "calibration_sha256": sha(path)}
    (OUT / "calibration_selection.json").write_text(json.dumps(result, indent=2) + "\n")
    return threshold


def evaluate(name, model, seeds, episodes, trace=False):
    path = OUT / (name + (".json.gz" if trace else ".json"))
    raw = OUT / (name + ".json")
    if not path.exists():
        # Common scoring environment. Rewards never enter predict() and do not
        # affect physics or success; evaluate all policies under legacy reward.
        run("wall_" + name, ["--mode", "eval", "--stage", "2", "--patrol-motion", "gradual",
            "--model", model, "--noise-scale", "1", "--episodes", str(episodes),
            "--eval-seeds", *map(str, seeds), "--trajectory-file" if trace else "--results-file", str(raw)])
        if trace:
            path.write_bytes(gzip.compress(raw.read_bytes(), mtime=0))
            raw.unlink()
    data = json.loads(gzip.decompress(path.read_bytes()) if trace else path.read_text())
    assert data["meta"]["model_sha256"] == sha(ROOT / model)
    assert data["meta"]["seeds"] == seeds and len(data["episodes"]) == len(seeds) * episodes
    assert data["meta"]["config"]["wall_penalty_mode"] == "legacy"
    assert data["meta"]["noise_scale"] == 1
    return data


def starts(data):
    return [(e["seed"], e["episode"], e["initial_sentinels"]) for e in data["episodes"]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    threshold = select_threshold()
    protocol = {"base": BASE, "base_sha256": sha(ROOT / BASE), "threshold": threshold,
                "train_seed": 7, "requested_steps_per_arm": 150000, "checkpoint_every": 50000,
                "entropy": .005, "validation_seeds": VAL_SEEDS, "validation_episodes_per_seed": 40,
                "holdout_seeds": TEST_SEEDS, "holdout_episodes_per_seed": 50,
                "selection": "best trained snapshot per arm: successes, then fewer timeouts, then earliest; baseline separate",
                "arms": {"control": "legacy max-IR >0.2; penalty -0.5",
                         "drive": f"front max-IR >{threshold} and both clipped commands >0.05; penalty -0.5"},
                "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in
                    sorted((ROOT / "controllers/sentinel_agent").glob("*.py"))}}
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, "Protocol changed; use a new result directory"
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    base = evaluate("validation_base", BASE, VAL_SEEDS, 40)
    selections = {}
    for arm in ["control", "drive"]:
        prefix = f"stage2_wall_{arm}"
        final = ROOT / f"models/{prefix}_final.zip"
        if not final.exists():
            args = ["--mode", "train", "--stage", "2", "--patrol-motion", "gradual", "--model", BASE,
                    "--timesteps", "150000", "--train-seed", "7", "--ent-coef", "0.005",
                    "--checkpoint-every", "50000", "--run-name", prefix]
            if arm == "drive":
                args += ["--wall-penalty-mode", "drive", "--wall-ir-threshold", str(threshold)]
            run("wall_train_" + arm, args)
        snapshots = sorted((ROOT / "models").glob(prefix + "_*_steps.zip"),
                           key=lambda p: int(p.stem.split("_")[-2]))
        assert len(snapshots) == 3, "Expected three 50k snapshots"
        candidates = [*snapshots, final]
        rows = []
        for i, candidate in enumerate(candidates):
            model = str(candidate.relative_to(ROOT))
            data = evaluate(f"validation_{arm}_{i}", model, VAL_SEEDS, 40)
            assert starts(data) == starts(base)
            rows.append({"model": model, "sha256": sha(candidate), "summary": data["summary"]})
        winner = max(rows, key=lambda row: (row["summary"]["success"], -row["summary"]["timeout"]))
        best_path = ROOT / f"models/{prefix}_best.zip"
        shutil.copyfile(ROOT / winner["model"], best_path)
        selections[arm] = {"candidates": rows, "selected": winner,
                           "best_model": str(best_path.relative_to(ROOT))}
        (OUT / "selection.json").write_text(json.dumps(selections, indent=2) + "\n")
    # Both selections frozen before any holdout results are read.
    holdout = {"base": evaluate("holdout_base", BASE, TEST_SEEDS, 50, trace=True)}
    for arm in ["control", "drive"]:
        holdout[arm] = evaluate("holdout_" + arm, selections[arm]["best_model"], TEST_SEEDS, 50, trace=True)
        assert starts(holdout[arm]) == starts(holdout["base"])
    summary = {"validation_base": base["summary"], "selection": selections,
               "holdout": {key: value["summary"] for key, value in holdout.items()}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("DONE", json.dumps(summary["holdout"]), flush=True)


if __name__ == "__main__":
    main()
