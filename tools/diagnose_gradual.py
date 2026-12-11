"""Record matched, fresh Stage-2 trajectories for behavioral diagnosis, not selection."""
import gzip
import hashlib
import json

from run_webots import ROOT, run

OUT = ROOT / "docs/stages/results/gradual-diagnosis"
MODELS = {"reference": "models/stage2_final.zip",
          "adapted": "models/stage2_gradual_best.zip"}
SEEDS = [35000, 36000]


def main(out=OUT, run_prefix="gradual_diagnosis"):
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, model in MODELS.items():
        path = out / f"{name}.json.gz"
        raw = out / f"{name}.json"
        if not path.exists():
            run(f"{run_prefix}_{name}", [
                "--mode", "eval", "--stage", "2", "--patrol-motion", "gradual",
                "--model", model, "--noise-scale", "1", "--episodes", "20",
                "--eval-seeds", *map(str, SEEDS), "--trajectory-file", str(raw)])
            # Keep full-resolution evidence in the repository without large text diffs.
            path.write_bytes(gzip.compress(raw.read_bytes(), mtime=0))
            raw.unlink()
        data = json.loads(gzip.decompress(path.read_bytes()))
        assert data["meta"]["model_sha256"] == hashlib.sha256((ROOT / model).read_bytes()).hexdigest()
        assert data["meta"]["seeds"] == SEEDS and len(data["episodes"]) == 40
        assert data["meta"]["noise_scale"] == 1
        assert data["meta"]["config"]["sentinels"]["slowdown_distance"] == 0.12
        assert all(len(e["robot"]) == e["steps"] + 1 for e in data["episodes"])
        records[name] = data
    keys = lambda data: [(e["seed"], e["episode"], e["initial_sentinels"]) for e in data["episodes"]]
    assert keys(records["reference"]) == keys(records["adapted"])
    assert records["reference"]["meta"]["config"] == records["adapted"]["meta"]["config"]
    print(json.dumps({name: data["summary"] for name, data in records.items()}, indent=2))
    # Controlled diagnostic: vary only S1's starting phase. Other starts and
    # the action RNG seed are fixed across all 24 phases by evaluation.py.
    for name, model in MODELS.items():
        path = out / f"sweep_{name}.json.gz"
        raw = out / f"sweep_{name}.json"
        if not path.exists():
            run(f"{run_prefix}_sweep_{name}", [
                "--mode", "eval", "--stage", "2", "--patrol-motion", "gradual",
                "--model", model, "--noise-scale", "1", "--episodes", "24",
                "--eval-seeds", "37000", "--phase-sweep", "1", "--trajectory-file", str(raw)])
            path.write_bytes(gzip.compress(raw.read_bytes(), mtime=0))
            raw.unlink()
        data = json.loads(gzip.decompress(path.read_bytes()))
        assert data["meta"]["model_sha256"] == hashlib.sha256((ROOT / model).read_bytes()).hexdigest()
        assert data["meta"]["phase_sweep"] == 1 and len(data["episodes"]) == 24
        assert data["meta"]["seeds"] == [37000]
        fixed = lambda ep: [s for s in ep["initial_sentinels"] if s["id"] != 1]
        assert all(fixed(e) == fixed(data["episodes"][0]) for e in data["episodes"])
        records[f"sweep_{name}"] = data
    assert keys(records["sweep_reference"]) == keys(records["sweep_adapted"])


if __name__ == "__main__":
    main()
