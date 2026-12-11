"""Fixed scripted-wait diagnostic: 200 matched episodes per arm, no selection."""
import gzip
import hashlib
import json
from run_webots import ROOT, run

OUT = ROOT / "docs/stages/results/wait-probe"
MODEL = "models/stage2_gradual_best.zip"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for arm in ["base", "wait"]:
        path = OUT / f"{arm}.json.gz"
        raw = OUT / f"{arm}.json"
        if not path.exists():
            args = ["--mode", "eval", "--stage", "2", "--model", MODEL,
                    "--patrol-motion", "gradual", "--noise-scale", "1", "--episodes", "50",
                    "--eval-seeds", "46000", "47000", "48000", "49000", "--trajectory-file", str(raw)]
            if arm == "wait": args += ["--wait-probe"]
            run("wait_probe_" + arm, args)
            path.write_bytes(gzip.compress(raw.read_bytes(), mtime=0))
            raw.unlink()
        data[arm] = json.loads(gzip.decompress(path.read_bytes()))
        assert data[arm]["meta"]["model_sha256"] == hashlib.sha256((ROOT / MODEL).read_bytes()).hexdigest()
        assert data[arm]["meta"]["wait_probe"] == (arm == "wait")
    a, b = data["base"]["episodes"], data["wait"]["episodes"]
    assert [(e["seed"], e["episode"], e["initial_sentinels"]) for e in a] == [(e["seed"], e["episode"], e["initial_sentinels"]) for e in b]
    result = {k: v["summary"] for k,v in data.items()}
    result["paired"] = {"gained": sum(x["outcome"] != "success" and y["outcome"] == "success" for x,y in zip(a,b)),
                        "lost": sum(x["outcome"] == "success" and y["outcome"] != "success" for x,y in zip(a,b))}
    result["probe"] = {"triggered": sum(e["wait_probe"]["triggered"] for e in b),
                       "waited": sum(e["wait_probe"]["wait_steps"] > 0 for e in b),
                       "limit_releases": sum(e["wait_probe"]["release"] == "limit" for e in b)}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
