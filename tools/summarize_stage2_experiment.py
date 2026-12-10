"""Archive completed evaluation evidence and plot the curriculum comparison."""

import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "logs" / "vertical_curriculum"
OUTPUT = ROOT / "docs" / "stages" / "results" / "vertical-curriculum"


def main():
    runs = {}
    for label in ("baseline", "vertical"):
        for mode in ("stochastic", "deterministic", "phase_sweep"):
            name = f"{label}_{mode}"
            runs[name] = json.loads((SOURCE / f"{name}.json").read_text())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = {name: {k: v for k, v in data.items() if k != "episodes"}
               for name, data in runs.items()}
    paired = {}
    for mode in ("stochastic", "deterministic"):
        before, after = runs[f"baseline_{mode}"], runs[f"vertical_{mode}"]
        b = {(ep["seed"], ep["episode"]): ep for ep in before["episodes"]}
        a = {(ep["seed"], ep["episode"]): ep for ep in after["episodes"]}
        if a.keys() != b.keys() or any(a[k]["initial_sentinels"] != b[k]["initial_sentinels"] for k in a):
            raise ValueError(f"Initial sentinel conditions differ for {mode}")
        paired[mode] = {
            "gained_successes": sum(a[k]["outcome"] == "success" and b[k]["outcome"] != "success" for k in a),
            "lost_successes": sum(b[k]["outcome"] == "success" and a[k]["outcome"] != "success" for k in a),
            "success_difference_pp": 100 * (after["summary"]["success_rate"] - before["summary"]["success_rate"])}
    summary["paired_comparison"] = paired
    summary["training"] = {}
    training_fig, training_axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, (label, run_name) in zip(training_axes, (("warmup", "stage2_vertical_warmup"),
                                                  ("full", "stage2_vertical"))):
        path = ROOT / "logs" / f"{run_name}.monitor.csv"
        with path.open() as handle:
            next(handle)  # Monitor metadata comment
            training = list(csv.DictReader(handle))
        tail = training[-100:]
        model = ROOT / "models" / f"{run_name}_final.zip"
        summary["training"][label] = {
            "episodes": len(training),
            "last_100_success_rate": sum(row["is_success"] == "True" for row in tail) / len(tail),
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest()}
        shutil.copyfile(path, OUTPUT / path.name)
        steps, success, x, y = 0, [], [], []
        for row in training:
            steps += int(row["l"])
            success.append(row["is_success"] == "True")
            x.append(steps / 1000)
            recent = success[-50:]
            y.append(100 * sum(recent) / len(recent))
        ax.plot(x, y, color="#3268a8")
        ax.set(title="S1 only" if label == "warmup" else "All three sentinels",
               xlabel="Additional training steps (thousands)", ylim=(0, 100))
        ax.grid(alpha=0.2)
    training_axes[0].set_ylabel("Training success, last 50 episodes (%)")
    training_fig.suptitle("Candidate learning curves (training episodes, not evaluation)")
    training_fig.tight_layout()
    training_fig.savefig(OUTPUT / "training.png", dpi=160, bbox_inches="tight")
    for path in SOURCE.glob("*.run.json"):
        if path.stem.split(".")[0] != "smoke":
            shutil.copyfile(path, OUTPUT / path.name)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    rows = [{"run": name, **episode} for name, data in runs.items() for episode in data["episodes"]]
    with (OUTPUT / "episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    colors = {"success": "#2e9e44", "detected": "#d64747", "timeout": "#9ba2ad"}
    for ax, mode in zip(axes, ("stochastic", "deterministic")):
        bottom = [0.0, 0.0]
        for outcome, color in colors.items():
            values = [100 * runs[f"{label}_{mode}"]["summary"][outcome]
                      / runs[f"{label}_{mode}"]["summary"]["episodes"]
                      for label in ("baseline", "vertical")]
            ax.bar([0, 1], values, bottom=bottom, color=color, label=outcome, width=0.55)
            for i, value in enumerate(values):
                if value >= 3:
                    ax.text(i, bottom[i] + value / 2, f"{value:g}%", ha="center", va="center", color="white")
            bottom = [a + b for a, b in zip(bottom, values)]
        ax.set_xticks([0, 1], ["Original curriculum", "Vertical-first curriculum"])
        ax.set_ylim(0, 105)
        ax.set_title(mode.capitalize())
        ax.set_ylabel("Episodes (%)")
    axes[-1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    fig.suptitle("Stage 2: 200 episodes per model and policy mode · 4 matched evaluation seeds")
    fig.tight_layout()
    fig.savefig(OUTPUT / "comparison.png", dpi=160, bbox_inches="tight")
    for name, data in runs.items():
        s = data["summary"]
        print(f"{name}: {s['success']}/{s['episodes']} success, {s['detected']} detected, {s['timeout']} timeout")
    print(json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
