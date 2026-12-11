"""Distinguish low translation from commanded stops using Webots trace schema 2."""
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnose_wheel_commands import OUT


def load(name):
    return json.loads(gzip.decompress((OUT / f"{name}.json.gz").read_bytes()))


def longest(mask, dt):
    best = current = 0
    for value in mask:
        current = current + 1 if value else 0
        best = max(best, current)
    return best * dt


def signals(ep, meta):
    dt = meta["control_period_s"]
    xy = np.asarray(ep["robot"])
    headings = np.asarray(ep["robot_headings"])
    commands = np.asarray(ep["wheel_commands_rad_s"]) / meta["config"]["max_wheel_speed"]
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt
    angular = (np.diff(headings) + np.pi) % (2 * np.pi) - np.pi
    angular /= dt
    arena = meta["arena"]
    cp_hits = np.flatnonzero(np.linalg.norm(xy - arena["checkpoint"], axis=1) <= arena["checkpoint_radius"])
    before_cp = np.arange(1, len(xy)) < (cp_hits[0] if len(cp_hits) else len(xy))
    wall = ((xy[1:, 0] >= -.12) & (xy[1:, 0] <= -.05)
            & (xy[1:, 1] >= -.85) & (xy[1:, 1] <= -.5) & before_cp)
    s1 = np.asarray(ep["sentinels"])[:, meta["sentinels"]["ids"].index(1)]
    near_s1 = (np.linalg.norm(xy[1:] - s1[1:], axis=1) <= .6) & before_cp
    stopped = np.max(np.abs(commands), axis=1) <= .05
    forward = np.min(commands, axis=1) >= .5
    opposing = (commands[:, 0] * commands[:, 1] < 0) & ~stopped
    return {"xy": xy, "commands": commands, "speed": speed, "angular": angular,
            "wall": wall, "near_s1": near_s1, "before_cp": before_cp,
            "stopped": stopped, "forward": forward, "opposing": opposing,
            "other": ~(stopped | forward | opposing), "slow": speed < .01,
            "near_wall": np.asarray(ep["near_wall"], dtype=bool),
            "faces_wall": np.cos(headings[:-1]) >= .5}


def measure(ep, meta):
    s = signals(ep, meta)
    dt = meta["control_period_s"]
    seconds = lambda mask: float(np.count_nonzero(mask) * dt)
    row = {"seed": ep["seed"], "episode": ep["episode"], "outcome": ep["outcome"],
           "before_checkpoint_stop_command_s": seconds(s["before_cp"] & s["stopped"]),
           "before_checkpoint_longest_stop_command_s": longest(s["before_cp"] & s["stopped"], dt)}
    for region in ["wall", "near_s1"]:
        mask = s[region]
        row[f"{region}_s"] = seconds(mask)
        row[f"{region}_slow_s"] = seconds(mask & s["slow"])
        row[f"{region}_forward_s"] = seconds(mask & s["forward"])
        for kind in ["stopped", "forward", "opposing", "other"]:
            row[f"{region}_slow_{kind}_s"] = seconds(mask & s["slow"] & s[kind])
        row[f"{region}_slow_forward_ir_s"] = seconds(mask & s["slow"] & s["forward"] & s["near_wall"])
        row[f"{region}_slow_forward_faces_wall_s"] = seconds(mask & s["slow"] & s["forward"] & s["faces_wall"])
    if np.any(s["wall"]):
        row["wall_median_translation_m_s"] = float(np.median(s["speed"][s["wall"]]))
        row["wall_median_left_command_fraction"] = float(np.median(s["commands"][s["wall"], 0]))
        row["wall_median_right_command_fraction"] = float(np.median(s["commands"][s["wall"], 1]))
    return row


def main():
    records = {name: load(name) for name in ["reference", "adapted", "sweep_reference", "sweep_adapted"]}
    metrics = {name: [measure(ep, data["meta"]) for ep in data["episodes"]] for name, data in records.items()}
    summary = {}
    for name, rows in metrics.items():
        summary[name] = {"episodes": len(rows),
                         "episodes_with_stop_command": sum(r["before_checkpoint_stop_command_s"] > 0 for r in rows),
                         "episodes_with_1s_stop_command": sum(r["before_checkpoint_longest_stop_command_s"] >= 1 for r in rows),
                         "totals_s": {key: sum(r[key] for r in rows) for key in rows[0] if key.endswith("_s") and "median" not in key},
                         "median_wall_s": float(np.median([r["wall_s"] for r in rows]))}
        total = summary[name]["totals_s"]
        for region in ["wall", "near_s1"]:
            assert np.isclose(total[f"{region}_slow_s"], sum(total[f"{region}_slow_{kind}_s"]
                              for kind in ["stopped", "forward", "opposing", "other"]))
        data = records[name]
        wall_ir, wall_commands, wall_speeds, wall_angular = [], [], [], []
        for ep in data["episodes"]:
            s = signals(ep, data["meta"])
            wall_ir.extend(np.asarray(ep["ir_max_normalized"])[s["wall"]])
            wall_commands.extend(s["commands"][s["wall"]])
            wall_speeds.extend(s["speed"][s["wall"]])
            wall_angular.extend(np.abs(s["angular"][s["wall"]]))
        summary[name]["wall_samples"] = {
            "samples": len(wall_ir),
            "ir_quantiles_05_50_95": np.quantile(wall_ir, [.05, .5, .95]).tolist(),
            "ir_above_threshold_fraction": float(np.mean(np.asarray(wall_ir) > data["meta"]["config"]["wall_ir_threshold"])),
            "median_wheel_command_fractions": np.median(wall_commands, axis=0).tolist(),
            "median_translation_m_s": float(np.median(wall_speeds)),
            "median_abs_rotation_rad_s": float(np.median(wall_angular)),
        }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    kinds = [("stopped", "Both wheel magnitudes <=5%", "#39834b"),
             ("forward", "Both wheels forward >=50%", "#c4483c"),
             ("opposing", "Opposite signs", "#7d57a7"), ("other", "Other commands", "#aaa")]
    for ax, region in zip(axes, ["wall", "near_s1"]):
        bottom = np.zeros(2)
        for key, label, color in kinds:
            values = [summary[name]["totals_s"][f"{region}_slow_{key}_s"] for name in ["reference", "adapted"]]
            ax.bar(["Original", "Adapted"], values, bottom=bottom, color=color, label=label)
            bottom += values
        ax.set_title("Wall strip" if region == "wall" else "Within 0.6 m of S1")
        ax.set_ylabel("Total time with translation <0.01 m/s (s)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Wheel commands during slow movement before checkpoint\n40 matched episodes per model; regions overlap")
    fig.tight_layout()
    fig.savefig(OUT / "slow_commands.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True, sharey="row")
    for col, name in enumerate(["reference", "adapted"]):
        data = records[name]
        ep = next(e for e in data["episodes"] if e["seed"] == 35000 and e["episode"] == 4)
        meta = data["meta"]
        s = signals(ep, meta)
        t = np.arange(ep["steps"]) * meta["control_period_s"]
        axes[0, col].step(t, s["commands"][:, 0], where="post", label="Left", alpha=.8)
        axes[0, col].step(t, s["commands"][:, 1], where="post", label="Right", alpha=.8)
        axes[0, col].axhline(0, color="black", lw=.5)
        axes[0, col].set_ylabel("Wheel command / maximum")
        axes[0, col].set_title(name)
        axes[0, col].legend(fontsize=8)
        axes[1, col].plot(t, s["speed"])
        axes[1, col].axhline(.01, ls=":", color="black", label="slow proxy")
        axes[1, col].set_ylabel("Translation (m/s)")
        axes[1, col].legend(fontsize=8)
        axes[2, col].plot(t, np.degrees(np.asarray(ep["robot_headings"])[:-1]))
        axes[2, col].set_ylabel("Heading (degrees)")
        axes[3, col].plot(t, ep["ir_max_normalized"])
        axes[3, col].axhline(meta["config"]["wall_ir_threshold"], color="red", ls=":", label="near-wall threshold")
        axes[3, col].set_ylabel("Maximum IR / 4096")
        axes[3, col].set_xlabel("Interval start time (s)")
        axes[3, col].legend(fontsize=8)
        for ax in axes[:, col]:
            ax.fill_between(t, 0, 1, where=s["wall"], transform=ax.get_xaxis_transform(), alpha=.15, color="grey")
            ax.grid(alpha=.2)
    fig.suptitle("Matched success: seed 35000, episode 4 / grey: wall strip before checkpoint\n"
                 "Commands and heading at interval start; speed and IR measured over/after that interval")
    fig.tight_layout()
    fig.savefig(OUT / "commands_timing.png", dpi=140)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
