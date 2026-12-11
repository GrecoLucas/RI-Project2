"""Rebuild behavioral diagnostics from the archived Webots trajectories."""
import gzip
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnose_gradual import OUT, ROOT, MODELS
from plot_trajectories import draw_arena, draw_episode

sys.path.insert(0, str(ROOT / "controllers/sentinel_agent"))
from logic import line_of_sight


def longest_run(mask):
    best = current = 0
    for value in mask:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def measure(ep, meta):
    dt = meta["control_period_s"]
    robot = np.asarray(ep["robot"])
    sentinel = np.asarray(ep["sentinels"])[:, meta["sentinels"]["ids"].index(1)]
    speed = np.linalg.norm(np.diff(robot, axis=0), axis=1) / dt
    arena = meta["arena"]
    hits = np.flatnonzero(np.linalg.norm(robot - arena["checkpoint"], axis=1) <= arena["checkpoint_radius"])
    cp = int(hits[0]) if len(hits) else len(robot)
    before_cp = np.arange(1, len(robot)) < cp
    near = (np.linalg.norm(robot[1:] - sentinel[1:], axis=1) <= .6) & before_cp
    hidden = np.array([not line_of_sight(s, r, arena["obstacles"])
                       for s, r in zip(sentinel[1:], robot[1:])])
    slow = speed < .01
    wall_strip = ((robot[1:, 0] >= -.12) & (robot[1:, 0] <= -.05)
                  & (robot[1:, 1] >= -.85) & (robot[1:, 1] <= -.5) & before_cp)
    cross = ep["crossed_wall_step"]
    detector = "1" in ep["detected_states"]
    return {"seed": ep["seed"], "episode": ep["episode"], "outcome": ep["outcome"],
            "checkpoint_reached": ep["checkpoint_reached"],
            "crossed_wall_s": cross * dt if cross is not None else None,
            "crossed_wall_y": float(robot[cross, 1]) if cross is not None else None,
            "wall_strip_s": float(np.sum(wall_strip) * dt),
            "approach_slow_s": ep["approach_slow_s"],
            "near_s1_slow_s": float(np.sum(near & slow) * dt),
            "near_s1_hidden_slow_s": float(np.sum(near & slow & hidden) * dt),
            "near_s1_longest_slow_s": longest_run(near & slow) * dt,
            "s1_detected": detector, "s1_detection_state": ep["detected_states"].get("1"),
            "s1_detection_before_checkpoint": detector and not ep["checkpoint_reached"],
            "final_position": ep["final_position"], "path_length_m": ep["path_length_m"]}


def aggregate(rows):
    return {"episodes": len(rows),
            "checkpoint_reached": sum(r["checkpoint_reached"] for r in rows),
            "s1_detected": sum(r["s1_detected"] for r in rows),
            "s1_before_checkpoint": sum(r["s1_detection_before_checkpoint"] for r in rows),
            "near_s1_slow_at_least_1s": sum(r["near_s1_longest_slow_s"] >= 1 for r in rows),
            **{f"median_{key}": float(np.median([r[key] for r in rows if r[key] is not None]))
               if any(r[key] is not None for r in rows) else None
               for key in ["crossed_wall_s", "approach_slow_s", "near_s1_slow_s",
                           "near_s1_hidden_slow_s", "near_s1_longest_slow_s", "path_length_m",
                           "wall_strip_s", "crossed_wall_y"]}}


def main():
    records = {name: json.loads(gzip.decompress((OUT / f"{name}.json.gz").read_bytes())) for name in MODELS}
    rows = {name: [measure(ep, data["meta"]) for ep in data["episodes"]] for name, data in records.items()}
    pairs = list(zip(records["reference"]["episodes"], records["adapted"]["episodes"]))
    assert all((a["seed"], a["episode"], a["initial_sentinels"]) ==
               (b["seed"], b["episode"], b["initial_sentinels"]) for a, b in pairs)
    groups = {"gained": [], "lost": [], "both_success": [], "both_failed": []}
    for i, (a, b) in enumerate(pairs):
        sa, sb = a["outcome"] == "success", b["outcome"] == "success"
        groups["both_success" if sa and sb else "lost" if sa else "gained" if sb else "both_failed"].append(i)
    summary = {"protocol": {"seeds": [35000, 36000], "episodes_per_seed": 20,
                            "purpose": "behavioral diagnosis; not checkpoint selection"},
               "paired": {key: len(value) for key, value in groups.items()},
               "models": {name: {"evaluation": records[name]["summary"], "all": aggregate(rs),
                                   "by_outcome": {outcome: aggregate([r for r in rs if r["outcome"] == outcome])
                                                  for outcome in ["success", "detected", "timeout"]}}
                          for name, rs in rows.items()}}
    crossed_pairs = [(a, b) for a, b in zip(rows["reference"], rows["adapted"])
                     if a["crossed_wall_s"] is not None and b["crossed_wall_s"] is not None]
    summary["paired_crossings"] = {
        "episodes": len(crossed_pairs),
        "median_adapted_minus_reference_s": float(np.median([
            b["crossed_wall_s"] - a["crossed_wall_s"] for a, b in crossed_pairs]))}
    (OUT / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for col, (name, data) in enumerate(records.items()):
        ax = axes[0, col]
        draw_arena(ax, data["meta"])
        for ep in data["episodes"]:
            draw_episode(ax, ep, data["meta"], lw=.9, alpha=.5, detail=False)
        stats = data["summary"]
        ax.set_title(f"{name}: {stats['success']}/40 success, {stats['detected']} detected, {stats['timeout']} timeout")
        ax = axes[1, col]
        draw_arena(ax, data["meta"])
        for state, marker, color in [("moving", "x", "#c22"), ("turning", "o", "#8536a8"), ("stopped", "s", "#333")]:
            eps = [e for e in data["episodes"] if e["detected_states"].get("1") == state]
            ax.scatter([e["robot"][-1][0] for e in eps], [e["robot"][-1][1] for e in eps],
                       marker=marker, color=color, label=f"{state}: {len(eps)}", zorder=5)
        ax.legend(loc="upper left")
        ax.set_title("Robot positions at S1 detection")
    fig.suptitle("Gradual patrols / matched seeds 35000 and 36000\nGreen: success; red: detected; grey: timeout", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "overview.png", dpi=140)
    plt.close(fig)

    # First episode of each category: deterministic illustration, not best-looking cases.
    examples = [(key, ids[0]) for key, ids in groups.items() if ids]
    summary["examples"] = {key: {"seed": pairs[i][0]["seed"], "episode": pairs[i][0]["episode"]}
                           for key, i in examples}
    fig, axes = plt.subplots(len(examples), 2, figsize=(10, 4 * len(examples)), squeeze=False)
    for row, (category, i) in enumerate(examples):
        for col, (name, data) in enumerate(records.items()):
            ep, ax = data["episodes"][i], axes[row, col]
            draw_arena(ax, data["meta"])
            draw_episode(ax, ep, data["meta"])
            track = np.asarray(ep["robot"])
            stride = round(2 / data["meta"]["control_period_s"])
            ax.plot(track[::stride, 0], track[::stride, 1], ".", color="black", ms=3, zorder=7)
            ax.set_title(f"{category} | {name} | seed {ep['seed']}, ep {ep['episode']}\n"
                         f"{ep['outcome']}, {ep['steps'] * data['meta']['control_period_s']:.1f}s")
    fig.suptitle("First matched episode per outcome category; black dots every ~2 s", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "examples.png", dpi=130)
    plt.close(fig)

    # Show the same successful initial condition for both policies, not different
    # success subsets. This is a case study, not an estimate of average behavior.
    if groups["both_success"]:
        i = groups["both_success"][0]
        fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
        for col, (name, data) in enumerate(records.items()):
            ep, meta = data["episodes"][i], data["meta"]
            dt = meta["control_period_s"]
            robot = np.asarray(ep["robot"])
            sentinel = np.asarray(ep["sentinels"])[:, meta["sentinels"]["ids"].index(1)]
            t = np.arange(len(robot)) * dt
            speed = np.linalg.norm(np.diff(robot, axis=0), axis=1) / dt
            axes[0, col].plot(t, robot[:, 0], label="robot x")
            axes[0, col].plot(t, robot[:, 1], label="robot y")
            axes[0, col].plot(t, sentinel[:, 1], "--", label="S1 y")
            axes[0, col].set_ylabel("Position (m)")
            axes[0, col].set_title(name)
            axes[0, col].legend(fontsize=8)
            axes[1, col].plot(t[1:], speed, color="#246f46")
            axes[1, col].axhline(.01, ls=":", color="black", label="slow proxy: 0.01 m/s")
            axes[1, col].set_ylabel("Robot translation (m/s)")
            axes[1, col].legend(fontsize=8)
            axes[2, col].plot(t, np.linalg.norm(robot - sentinel, axis=1), label="distance to S1")
            axes[2, col].axhline(meta["sentinels"]["detection_range"], ls=":", color="red", label="detection range")
            hidden = [not line_of_sight(s, r, meta["arena"]["obstacles"]) for s, r in zip(sentinel, robot)]
            axes[2, col].fill_between(t, 0, 1, where=hidden, transform=axes[2, col].get_xaxis_transform(),
                                      alpha=.15, color="grey", label="obstacle blocks S1 view")
            axes[2, col].set_ylabel("Distance (m)")
            axes[2, col].set_xlabel("Time (s)")
            axes[2, col].legend(fontsize=8)
            for ax in axes[:, col]:
                ax.axvline(ep["crossed_wall_step"] * dt, ls="--", color="#a60", alpha=.6)
                ax.grid(alpha=.2)
        fig.suptitle(f"Matched success / seed {ep['seed']}, episode {ep['episode']}\n"
                     "Orange line: first x >= 0.1 m; distance alone does not determine detection")
        fig.tight_layout()
        fig.savefig(OUT / "timing.png", dpi=140)
        plt.close(fig)
    sweep_summary = {}
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, sharey=True)
    for ax, name in zip(axes, MODELS):
        data = json.loads(gzip.decompress((OUT / f"sweep_{name}.json.gz").read_bytes()))
        measured = [measure(ep, data["meta"]) for ep in data["episodes"]]
        sweep_summary[name] = {"evaluation": data["summary"], "metrics": measured}
        for outcome, color in [("success", "#2e9e44"), ("detected", "#d62728"), ("timeout", "grey")]:
            eps = [e for e in data["episodes"] if e["outcome"] == outcome]
            ax.scatter([e["phase"] for e in eps], [e["steps"] * data["meta"]["control_period_s"] for e in eps],
                       color=color, marker="x", label=f"{outcome}: {len(eps)}")
        crossed = [e for e in data["episodes"] if e["crossed_wall_step"] is not None]
        ax.scatter([e["phase"] for e in crossed],
                   [e["crossed_wall_step"] * data["meta"]["control_period_s"] for e in crossed],
                   facecolors="none", edgecolors="#a60", label="first x >= 0.1 m")
        ax.set_title(name)
        ax.set_ylabel("Time (s)")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    axes[-1].set_xlabel("S1 initial route phase (fraction of total route length)")
    fig.suptitle("24 controlled S1 phases / other starts and action RNG fixed (seed 37000)\n"
                 "Crosses: terminal time; circles: crossing time. Not a random-episode success estimate.")
    fig.tight_layout()
    fig.savefig(OUT / "phase_sweep.png", dpi=140)
    plt.close(fig)
    (OUT / "phase_sweep.json").write_text(json.dumps(sweep_summary, indent=2) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
