"""Plot the robot trajectories saved by an eval run with ``--trajectory-file``.

Usage (needs matplotlib: ``pip install matplotlib``):
    python tools/plot_trajectories.py logs/traj_stage2.json                # -> logs/traj_stage2.png
    python tools/plot_trajectories.py logs/traj_stage2.json -o out.png --title "Stage 2"

The figure has one big panel with every episode on top of each other, plus one small panel per
episode. Green = success, red = detected (with the sentinel and its vision cone at the moment of
detection), orange = hit a wall (stage 3b), grey = timeout.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle, Wedge  # noqa: E402

COLORS = {"success": "#2e9e44", "detected": "#d62728", "collision": "#ff7f0e", "timeout": "#7f7f7f"}


def draw_arena(ax, meta, routes=True):
    a = meta["arena"]
    h = a["half_size"]
    ax.add_patch(Rectangle((-h, -h), 2 * h, 2 * h, fill=False, lw=2, color="black"))
    for cx, cy, sx, sy in a.get("obstacles", []):
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="#8c8c99", zorder=2))
    ax.add_patch(Circle(a["checkpoint"], a["checkpoint_radius"], color="#4cd44c", alpha=0.6, zorder=1))
    ax.add_patch(Circle(a["exit"], a["exit_radius"], color="#5a6cf0", alpha=0.6, zorder=1))
    ax.plot(*a["spawn"], marker="s", color="black", ms=6, zorder=5)
    if routes:
        for r in meta["sentinels"]["routes"]:
            xs = [p[0] for p in r] + [r[0][0]]
            ys = [p[1] for p in r] + [r[0][1]]
            ax.plot(xs, ys, ls=":", color="#d62728", lw=1, alpha=0.6, zorder=1)
    ax.set_xlim(-h - 0.05, h + 0.05)
    ax.set_ylim(-h - 0.05, h + 0.05)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def heading(points, k):
    """Direction of travel of a sentinel at step k (from its positions)."""
    for j in range(k, 0, -1):
        dx = points[j][0] - points[j - 1][0]
        dy = points[j][1] - points[j - 1][1]
        if abs(dx) + abs(dy) > 1e-6:
            return math.atan2(dy, dx)
    return 0.0


def draw_episode(ax, ep, meta, lw=1.5, alpha=1.0, detail=True):
    xs = [p[0] for p in ep["robot"]]
    ys = [p[1] for p in ep["robot"]]
    c = COLORS[ep["outcome"]]
    ax.plot(xs, ys, color=c, lw=lw, alpha=alpha, zorder=4)
    if ep["outcome"] == "detected":
        ax.plot(xs[-1], ys[-1], marker="X", color=c, ms=9 if detail else 6, zorder=6)
    if detail and ep["sentinels"] and ep["sentinels"][-1]:
        rng = meta["sentinels"]["detection_range"]
        half = math.degrees(meta["sentinels"]["detection_half_angle"])
        for i in range(len(ep["sentinels"][-1])):
            track = [step[i] for step in ep["sentinels"]]
            sx, sy = track[-1]
            hd = math.degrees(ep["sentinel_headings"][-1][i] if ep.get("sentinel_headings")
                              else heading(track, len(track) - 1))
            ax.add_patch(Wedge((sx, sy), rng, hd - half, hd + half, color="#d62728", alpha=0.18, zorder=3))
            ax.plot(sx, sy, marker="o", color="#b00000", ms=5, zorder=6)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", help="JSON written by --trajectory-file")
    p.add_argument("-o", "--out", help="output image (default: same name, .png)")
    p.add_argument("--title", default=None)
    args = p.parse_args()

    data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    meta, eps = data["meta"], data["episodes"]
    n = len(eps)
    counts = {k: sum(e["outcome"] == k for e in eps) for k in COLORS}
    title = args.title or f"Stage {meta['stage']} - {Path(meta['model']).name}"
    summary = "   ".join(f"{k}: {v}/{n}" for k, v in counts.items())

    cols = 5
    rows = math.ceil(n / cols)
    fig = plt.figure(figsize=(cols * 2.6 + 7.5, max(7.5, rows * 2.7)))
    gs = fig.add_gridspec(rows, cols + 3)
    big = fig.add_subplot(gs[:, :3])
    draw_arena(big, meta)
    for e in eps:
        draw_episode(big, e, meta, lw=1.2, alpha=0.75, detail=False)
    big.set_title(f"{title}\nall {n} episodes   ({summary})", fontsize=12)
    for k, e in enumerate(eps):
        ax = fig.add_subplot(gs[k // cols, 3 + k % cols])
        draw_arena(ax, meta, routes=False)
        draw_episode(ax, e, meta)
        ax.set_title(f"ep {e['episode']}: {e['outcome']} ({e['steps']} steps)", fontsize=8,
                     color=COLORS[e["outcome"]])
    fig.tight_layout()
    out = Path(args.out) if args.out else Path(args.file).with_suffix(".png")
    fig.savefig(out, dpi=110)
    print(f"saved {out}   {summary}")


if __name__ == "__main__":
    main()
