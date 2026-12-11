"""Draw what the stage-3 virtual lidar sees from a robot pose (for docs and slides).

Usage (needs matplotlib):
    python tools/plot_lidar.py                                   # spawn pose -> docs/stages/img/stage3_lidar.png
    python tools/plot_lidar.py --x -0.2 --y -0.6 --heading 90 -o out.png

Rays are drawn from the robot to the first hit (walls, obstacles, sentinel bodies) or to the
maximum range. The red-ish wedge is the front sector used by the front-clearance reward.
"""

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle, Wedge  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "controllers" / "sentinel_agent"))

from config import make_stage_config  # noqa: E402
from logic import cast_rays, front_clearance, lidar_angles  # noqa: E402
from sentinels import WaypointSentinel  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", default="3")
    p.add_argument("--x", type=float, default=None)
    p.add_argument("--y", type=float, default=None)
    p.add_argument("--heading", type=float, default=None, help="degrees, 0 = +x")
    p.add_argument("--phase", type=float, default=0.25, help="sentinel start phase (fraction of a lap)")
    p.add_argument("-o", "--output", default="docs/stages/img/stage3_lidar.png")
    args = p.parse_args(argv)

    cfg = make_stage_config(args.stage)
    a, lid, r = cfg.arena, cfg.lidar, cfg.rewards
    xy = (args.x if args.x is not None else a.spawn[0], args.y if args.y is not None else a.spawn[1])
    heading = math.radians(args.heading) if args.heading is not None else a.spawn_heading
    s = cfg.sentinels
    sentinels = []
    for route in s.routes[: s.num_sentinels]:
        w = WaypointSentinel(route, s.speed, slowdown_distance=s.slowdown_distance,
                             turn_speed=s.turn_speed, stop_duration=s.stop_duration)
        w.reset(args.phase * w.loop_length)
        sentinels.append(w.position)

    rays = cast_rays(xy, heading, lid.num_rays, lid.max_range, a.half_size, a.obstacles,
                     sentinels if lid.sees_sentinels else None, lid.sentinel_radius)
    clearance = front_clearance(xy, heading, a.half_size, a.obstacles, r.clearance_distance,
                                r.clearance_half_angle)

    fig, ax = plt.subplots(figsize=(6, 6))
    h = a.half_size
    ax.add_patch(Rectangle((-h, -h), 2 * h, 2 * h, fill=False, lw=2, color="black"))
    for cx, cy, sx, sy in a.obstacles:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="#8c8c99", zorder=2))
    ax.add_patch(Circle(a.checkpoint, a.checkpoint_radius, color="#4cd44c", alpha=0.6))
    ax.add_patch(Circle(a.exit, a.exit_radius, color="#5a6cf0", alpha=0.6))
    for sxy in sentinels:
        ax.add_patch(Circle(sxy, lid.sentinel_radius, color="#d62728", zorder=4))
    ax.add_patch(Wedge(xy, r.clearance_distance, math.degrees(heading - r.clearance_half_angle),
                       math.degrees(heading + r.clearance_half_angle), color="#ff7f0e", alpha=0.35, zorder=3))
    for rel, d in zip(lidar_angles(lid.num_rays), rays):
        ang = heading + rel
        end = (xy[0] + d * math.cos(ang), xy[1] + d * math.sin(ang))
        hit = d < lid.max_range - 1e-9
        ax.plot([xy[0], end[0]], [xy[1], end[1]], color="#1f77b4" if hit else "#aec7e8", lw=1, zorder=3)
        if hit:
            ax.plot(*end, marker=".", color="#1f77b4", ms=6, zorder=5)
    ax.add_patch(Circle(xy, 0.037, color="black", zorder=6))
    ax.plot([xy[0], xy[0] + 0.08 * math.cos(heading)], [xy[1], xy[1] + 0.08 * math.sin(heading)],
            color="white", lw=2, zorder=7)
    ax.set_xlim(-h - 0.05, h + 0.05)
    ax.set_ylim(-h - 0.05, h + 0.05)
    ax.set_aspect("equal")
    ax.set_title(f"Stage {args.stage} virtual lidar: {lid.num_rays} rays, {lid.max_range:g} m "
                 f"(front clearance {clearance:.2f})", fontsize=10)
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
