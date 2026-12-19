"""Draw hand-designed candidate maps (no sentinels yet) so the user can pick which ones become stages.

python tools/draw_map_candidates.py            # writes maps/candidates/map_XX.png and maps/candidates/overview.png

Each map is written by hand below in the units of config.py: metres, origin at the centre of the 2 x 2 m
room, obstacles as (centre x, centre y, size x, size y). The script checks every map:
* spawn -> checkpoint -> exit has a path that keeps `CLEARANCE` from every wall and obstacle;
* the straight line spawn -> checkpoint or checkpoint -> exit is blocked (the room is not trivial);
* passages narrower than `GOOD_GAP` are listed: the robot fits, but a sentinel lane will not.
"""
import heapq
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "controllers" / "sentinel_agent"))

from logic import line_of_sight  # noqa: E402

HALF = 1.0
CLEARANCE = 0.10  # m from the robot centre (radius 0.037) to anything, along the checked path
GOOD_GAP = 0.25   # m: narrower openings are reported (tight for the robot, no room for a sentinel)
ZONE = 0.30       # m: side of the squares drawn for spawn / checkpoint / exit, as in the user's drawing

from config import MAPS  # noqa: E402




# --------------------------------------------------------------------------- checks
def free_grid(obstacles, res=0.01, margin=CLEARANCE):
    n = int(round(2 * HALF / res))
    c = (np.arange(n) + 0.5) * res - HALF
    xs, ys = np.meshgrid(c, c, indexing="ij")
    free = (np.abs(xs) <= HALF - margin) & (np.abs(ys) <= HALF - margin)
    for cx, cy, sx, sy in obstacles:
        free &= ~((np.abs(xs - cx) <= sx / 2 + margin) & (np.abs(ys - cy) <= sy / 2 + margin))
    return free, res


def shortest_path(free, res, a, b):
    """Dijkstra (8-connected) on the free grid; returns (length m, list of points) or (inf, [])."""
    n = free.shape[0]
    cell = lambda p: (min(n - 1, int((p[0] + HALF) / res)), min(n - 1, int((p[1] + HALF) / res)))
    s, g = cell(a), cell(b)
    if not free[s] or not free[g]:
        return math.inf, []
    dist, prev, heap = {s: 0.0}, {}, [(0.0, s)]
    steps = [(dx, dy, math.hypot(dx, dy) * res) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    while heap:
        d, (i, j) = heapq.heappop(heap)
        if (i, j) == g:
            break
        if d > dist[(i, j)]:
            continue
        for dx, dy, w in steps:
            k = (i + dx, j + dy)
            if 0 <= k[0] < n and 0 <= k[1] < n and free[k] and d + w < dist.get(k, math.inf):
                dist[k], prev[k] = d + w, (i, j)
                heapq.heappush(heap, (d + w, k))
    if g not in dist:
        return math.inf, []
    pts, k = [], g
    while k != s:
        pts.append(((k[0] + 0.5) * res - HALF, (k[1] + 0.5) * res - HALF))
        k = prev[k]
    return dist[g], [a] + pts[::-1] + [b]


def narrow_gaps(obstacles):
    """Openings between two obstacles, or an obstacle and a wall, narrower than GOOD_GAP (but not closed)."""
    walls = [(-HALF - 0.5, 0, 1.0, 4), (HALF + 0.5, 0, 1.0, 4), (0, -HALF - 0.5, 4, 1.0), (0, HALF + 0.5, 4, 1.0)]
    out = []
    boxes = [(f"obst {i + 1}", o) for i, o in enumerate(obstacles)] + [(w, b) for w, b in zip(
        ("parede esq", "parede dir", "parede baixo", "parede cima"), walls)]
    for i, (na, a) in enumerate(boxes):
        for nb, b in boxes[i + 1:]:
            if not na.startswith("obst"):
                continue
            gx = abs(a[0] - b[0]) - (a[2] + b[2]) / 2
            gy = abs(a[1] - b[1]) - (a[3] + b[3]) / 2
            gap = math.hypot(max(gx, 0), max(gy, 0))
            if 0.005 < gap < GOOD_GAP:
                out.append(f"{na} - {nb}: {gap:.2f} m")
    return out


def check(m):
    free, res = free_grid(m["obstacles"])
    d1, p1 = shortest_path(free, res, m["spawn"], m["checkpoint"])
    d2, p2 = shortest_path(free, res, m["checkpoint"], m["exit"])
    straight = (math.dist(m["spawn"], m["checkpoint"]) + math.dist(m["checkpoint"], m["exit"]))
    blocked = [not line_of_sight(m["spawn"], m["checkpoint"], m["obstacles"]),
               not line_of_sight(m["checkpoint"], m["exit"], m["obstacles"])]
    return dict(length=d1 + d2, straight=straight, path=p1 + p2, blocked=blocked,
                gaps=narrow_gaps(m["obstacles"]), free_fraction=free.mean())


# --------------------------------------------------------------------------- drawing
def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_map(m, size=600, info=None):
    margin = 20
    k = (size - 2 * margin) / (2 * HALF)
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    at = lambda x, y: (margin + (x + HALF) * k, margin + (HALF - y) * k)

    def rect(cx, cy, sx, sy, colour, width=4):
        x0, y0 = at(cx - sx / 2, cy + sy / 2)
        x1, y1 = at(cx + sx / 2, cy - sy / 2)
        d.rectangle([x0, y0, x1, y1], outline=colour, width=width)

    d.rectangle([margin, margin, size - margin, size - margin], outline="black", width=5)
    if info and info["path"]:
        pts = [at(*p) for p in info["path"][::6]] + [at(*info["path"][-1])]
        for a, b in zip(pts[::2], pts[1::2]):
            d.line([a, b], fill=(255, 150, 0), width=3)
    for o in m["obstacles"]:
        rect(*o, "black")
    rect(*m["checkpoint"], ZONE, ZONE, (34, 177, 76))
    rect(*m["exit"], ZONE, ZONE, (63, 72, 204))
    sx, sy = m["spawn"]
    rect(sx, sy, ZONE * 0.85, ZONE * 0.85, (110, 110, 110), 3)
    r = ZONE * 0.3
    d.line([at(sx - r, sy - r), at(sx + r, sy + r)], fill=(34, 177, 76), width=3)
    d.line([at(sx - r, sy + r), at(sx + r, sy - r)], fill=(34, 177, 76), width=3)
    h = m["heading"]
    d.line([at(sx, sy), at(sx + 0.2 * math.cos(h), sy + 0.2 * math.sin(h))], fill=(200, 30, 30), width=4)
    return img


def main():
    out = ROOT / "maps" / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for key, m in MAPS.items():
        info = check(m)
        draw_map(m).save(out / f"map_{key}.png")
        ok = math.isfinite(info["length"])
        trivial = not any(info["blocked"])
        print(f"map {key} ({m['name']}): caminho {'OK' if ok else 'SEM CAMINHO'} "
              f"{info['length']:.2f} m (reta {info['straight']:.2f} m, x{info['length'] / info['straight']:.2f}), "
              f"retas bloqueadas {info['blocked']}, area livre {info['free_fraction']:.0%}"
              + (" TRIVIAL" if trivial else ""))
        for g in info["gaps"]:
            print(f"    passagem estreita: {g}")
        tile = draw_map(m, size=420, info=info)
        canvas = Image.new("RGB", (420, 470), "white")
        canvas.paste(tile, (0, 50))
        t = ImageDraw.Draw(canvas)
        t.text((20, 6), f"{key} - {m['name']}", fill="black", font=font(20))
        t.text((20, 30), f"caminho {info['length']:.1f} m (x{info['length'] / info['straight']:.2f} da reta)"
               + ("" if not info["gaps"] else f"  |  {len(info['gaps'])} passagem estreita"),
               fill=(90, 90, 90), font=font(14))
        tiles.append(canvas)
    cols = 3
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * 420, rows * 470), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * 420, (i // cols) * 470))
    sheet.save(out / "overview.png")
    print(f"imagens em {out}")


if __name__ == "__main__":
    main()
