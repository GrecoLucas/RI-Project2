"""Rebuild calibration and experiment figures and paired holdout diagnostics."""
import argparse
import gzip
import json
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wall_penalty_experiment import ROOT, OUT, BASE
from summarize_wheel_diagnosis import measure, signals
from plot_trajectories import draw_arena, draw_episode


def calibration_plot():
    data = json.loads((OUT / "calibration.json").read_text())
    selection = json.loads((OUT / "calibration_selection.json").read_text())
    groups = {"near_facing": [], "far_all_headings": [], "near_parallel_or_away": []}
    for row in data["poses"]:
        values = np.asarray(row["ir_normalized"])
        if row["centre_distance_m"] <= .04 and abs(row["heading_deg"]) <= 30:
            groups["near_facing"].extend(values.tolist())
        if row["centre_distance_m"] >= .045:
            groups["far_all_headings"].extend(values.tolist())
        if row["centre_distance_m"] <= .04 and abs(row["heading_deg"]) >= 90:
            groups["near_parallel_or_away"].extend(values.tolist())
    coverage = {}
    for key, rows in groups.items():
        values = np.asarray(rows)
        close = values[:, [0, 7]].max(axis=1) > selection["threshold"]
        coverage[key] = {"samples": len(rows),
                         "legacy_trigger_fraction": float(np.mean(values.max(axis=1) > .2)),
                         "drive_trigger_fraction_if_both_wheels_forward": float(np.mean(close)),
                         "drive_trigger_fraction_with_actual_stopped_commands": 0.0}
    (OUT / "calibration_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(9, 5))
    for angle in [0, 15, 30, 60, 90, 180]:
        rows = [r for r in data["poses"] if r["heading_deg"] == angle]
        front = [np.asarray(r["ir_normalized"])[:, [0, 7]].max(axis=1) for r in rows]
        dist = [r["centre_distance_m"] * 100 for r in rows]
        line, = ax.plot(dist, [np.median(v) for v in front], "o-", label=f"{angle} degrees")
        ax.fill_between(dist, [np.quantile(v, .05) for v in front], [np.quantile(v, .95) for v in front],
                        alpha=.12, color=line.get_color())
    ax.axhline(.2, ls=":", color="red", label="legacy threshold 0.2 (all sensors)")
    ax.axhline(selection["threshold"], ls="--", color="black", label=f"front threshold {selection['threshold']}")
    ax.set_xlabel("Robot centre to obstacle face (cm)")
    ax.set_ylabel("max(ps0, ps7) / 4096")
    ax.set_xlim(3.4, 8.2)
    ax.set_title("Stationary wall calibration: front sensor pair\nMedian and 5th–95th sample percentiles; zero wheel commands")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=140)
    plt.close(fig)


def timesteps(model):
    with zipfile.ZipFile(ROOT / model) as archive:
        return json.loads(archive.read("data"))["num_timesteps"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    calibration_plot()
    if args.calibration_only:
        return
    experiment = json.loads((OUT / "summary.json").read_text())
    threshold = json.loads((OUT / "calibration_selection.json").read_text())["threshold"]
    records = {name: json.loads(gzip.decompress((OUT / f"holdout_{name}.json.gz").read_bytes()))
               for name in ["base", "control", "drive"]}
    metrics, diagnostic = {}, {}
    for name, data in records.items():
        rows = [measure(e, data["meta"]) for e in data["episodes"]]
        for row, ep in zip(rows, data["episodes"]):
            s = signals(ep, data["meta"])
            front = np.asarray(ep["front_ir_normalized"])
            active = (front > threshold) & (np.min(s["commands"], axis=1) > .05)
            row["drive_trigger_s"] = float(np.sum(active) * data["meta"]["control_period_s"])
        metrics[name] = rows
        diagnostic[name] = {
            "episodes": len(rows),
            "checkpoint_reached": sum(e["checkpoint_reached"] for e in data["episodes"]),
            "median_wall_s": float(np.median([r["wall_s"] for r in rows])),
            "mean_wall_s": float(np.mean([r["wall_s"] for r in rows])),
            "total_slow_wall_s": sum(r["wall_slow_s"] for r in rows),
            "episodes_with_1s_stop_before_checkpoint": sum(r["before_checkpoint_longest_stop_command_s"] >= 1 for r in rows),
            "mean_drive_trigger_s": float(np.mean([r["drive_trigger_s"] for r in rows])),
            "by_outcome": {outcome: {
                "episodes": sum(e["outcome"] == outcome for e in rows),
                "median_wall_s": float(np.median([r["wall_s"] for r in rows if r["outcome"] == outcome]))
                    if any(r["outcome"] == outcome for r in rows) else None}
                for outcome in ["success", "detected", "timeout"]}}
    paired = {}
    rng = np.random.default_rng(48000)
    for reference, candidate in [("base", "control"), ("base", "drive"), ("control", "drive")]:
        a, b = records[reference]["episodes"], records[candidate]["episodes"]
        assert [(e["seed"], e["episode"], e["initial_sentinels"]) for e in a] == [
            (e["seed"], e["episode"], e["initial_sentinels"]) for e in b]
        delta = np.array([int(y["outcome"] == "success") - int(x["outcome"] == "success") for x, y in zip(a, b)])
        samples = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
        paired[f"{candidate}_vs_{reference}"] = {
            "gained": int(np.sum(delta == 1)), "lost": int(np.sum(delta == -1)),
            "net_successes": int(delta.sum()), "difference_percentage_points": float(delta.mean() * 100),
            "paired_bootstrap_95_percentage_points": (np.quantile(samples, [.025, .975]) * 100).tolist()}
        successful = [(x, y) for x, y in zip(a, b) if x["outcome"] == y["outcome"] == "success"]
        paired[f"{candidate}_vs_{reference}"]["both_successful_episodes"] = len(successful)
        paired[f"{candidate}_vs_{reference}"]["median_duration_change_on_shared_successes_s"] = (
            float(np.median([(y["steps"] - x["steps"]) * records[reference]["meta"]["control_period_s"]
                             for x, y in successful])) if successful else None)
        paired[f"{candidate}_vs_{reference}"]["median_wall_time_change_on_shared_successes_s"] = (
            float(np.median([my["wall_s"] - mx["wall_s"] for x, y, mx, my in
                             zip(a, b, metrics[reference], metrics[candidate])
                             if x["outcome"] == y["outcome"] == "success"])) if successful else None)
    result = {"holdout": experiment["holdout"], "diagnostic": diagnostic, "paired": paired,
              "bootstrap": "10000 paired episode resamples, RNG 48000; sampling uncertainty for fixed trained policies"}
    (OUT / "diagnostic_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "holdout_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    base_steps = timesteps(BASE)
    colors = {"control": "#4679bd", "drive": "#cd6e27"}
    for arm, selection in experiment["selection"].items():
        rows = selection["candidates"]
        x = [timesteps(r["model"]) - base_steps for r in rows]
        axes[0].plot(x, [r["summary"]["success_rate"] * 100 for r in rows], "o-", label=arm, color=colors[arm])
        axes[1].plot(x, [r["summary"]["timeout"] for r in rows], "o-", label=arm, color=colors[arm])
        log = ROOT / f"logs/stage2_wall_{arm}.monitor.csv"
        shutil.copyfile(log, OUT / f"training_{arm}.monitor.csv")
    axes[0].axhline(experiment["validation_base"]["success_rate"] * 100, ls=":", color="black", label="starting policy")
    axes[0].set_ylabel("Validation success (%)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylabel("Validation timeouts / 80")
    for ax in axes:
        ax.set_xlabel("Additional training steps")
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("Validation selection / 80 matched episodes per candidate")
    fig.tight_layout()
    fig.savefig(OUT / "validation.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (name, data) in zip(axes, records.items()):
        draw_arena(ax, data["meta"])
        for ep in data["episodes"]:
            draw_episode(ax, ep, data["meta"], lw=.6, alpha=.25, detail=False)
        ax.set_title(f"{name}: {data['summary']['success']}/200 successes\n"
                     f"{data['summary']['timeout']} timeouts; median wall {diagnostic[name]['median_wall_s']:.1f}s")
    fig.suptitle("Fresh matched holdout trajectories / green success, red detected, grey timeout")
    fig.tight_layout()
    fig.savefig(OUT / "holdout_trajectories.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    names = list(records)
    bottom = np.zeros(3)
    for outcome, color in [("success", "#39834b"), ("detected", "#c4483c"), ("timeout", "#888")]:
        values = [records[n]["summary"][outcome] / 2 for n in names]
        axes[0].bar(names, values, bottom=bottom, color=color, label=outcome)
        bottom += values
    axes[0].set_ylabel("Episodes (%)")
    axes[0].legend()
    axes[1].boxplot([[r["wall_s"] for r in metrics[n]] for n in names], tick_labels=names)
    axes[1].set_ylabel("Time beside bottom wall before checkpoint (s)")
    fig.suptitle("Holdout: 200 fresh matched episodes per policy")
    fig.tight_layout()
    fig.savefig(OUT / "holdout.png", dpi=140)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
