"""Replay the gradual-patrol diagnosis with commanded wheels and robot heading."""
import gzip
import json

from diagnose_gradual import ROOT, OUT as PREVIOUS, main as record

OUT = ROOT / "docs/stages/results/wheel-diagnosis"


def main():
    record(out=OUT, run_prefix="wheel_diagnosis")
    comparison = {}
    for path in sorted(OUT.glob("*.json.gz")):
        current = json.loads(gzip.decompress(path.read_bytes()))
        previous = json.loads(gzip.decompress((PREVIOUS / path.name).read_bytes()))
        assert current["meta"]["trajectory_schema_version"] >= 2
        # Older archives predate the optional drive penalty; absent mode means legacy.
        old_config = {"wall_penalty_mode": "legacy", **previous["meta"]["config"]}
        new_config = {"wall_penalty_mode": "legacy", **current["meta"]["config"]}
        assert new_config == old_config
        assert current["meta"]["model_sha256"] == previous["meta"]["model_sha256"]
        assert len(current["episodes"]) == len(previous["episodes"])
        same = {"outcomes": 0, "positions": 0, "legacy_fields": 0}
        for new, old in zip(current["episodes"], previous["episodes"]):
            assert (new["seed"], new["episode"], new["initial_sentinels"]) == (
                old["seed"], old["episode"], old["initial_sentinels"])
            assert len(new["robot_headings"]) == len(new["robot"]) == new["steps"] + 1
            assert all(len(new[key]) == new["steps"] for key in (
                "wheel_commands_rad_s", "ir_max_normalized", "near_wall"))
            same["outcomes"] += new["outcome"] == old["outcome"]
            same["positions"] += new["robot"] == old["robot"]
            same["legacy_fields"] += all(new[key] == value for key, value in old.items())
        comparison[path.name] = {"episodes": len(current["episodes"]), "identical": same}
    (OUT / "replay_verification.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
