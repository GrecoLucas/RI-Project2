"""Watch the Python simulator live: the room, the robot, the lidar and the sentinels. No Webots needed.

python tools/watch_python.py --stage 3                                  # drive with the arrow keys
python tools/watch_python.py --stage 4 --map 05                         # a hand-made room (00-09)
python tools/watch_python.py --stage 3 --model models/stage3_init.zip   # watch a trained robot
python tools/watch_python.py --stage 3 --model models/stage3_init.zip --save logs/run.gif

Keys: arrows = drive, M = robot drives / you drive, SPACE = pause, N = new episode, + / - = speed.

The picture is drawn from the same numbers that the simulator uses, so what you see is what it trains on.
"""
import argparse
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "controllers" / "sentinel_agent"))

from config import make_stage_config  # noqa: E402
from logic import lidar_angles, ray_box_distance  # noqa: E402
from pysim import BODY_RADIUS, make_python_env  # noqa: E402

SIZE, MARGIN, SCALE = 700, 20, 2  # window pixels; drawn SCALE times larger and reduced, for smooth lines
RED, BLACK, WALL = (200, 30, 30), (20, 20, 20), (120, 120, 132)


class Canvas:
    """A picture of the arena that is drawn in metres."""

    def __init__(self, half_size):
        self.half = half_size
        self.k = SCALE * (SIZE - 2 * MARGIN) / (2 * half_size)
        self.image = Image.new("RGB", (SIZE * SCALE, SIZE * SCALE), "white")
        self.draw = ImageDraw.Draw(self.image, "RGBA")

    def at(self, x, y):
        return SCALE * MARGIN + (x + self.half) * self.k, SCALE * MARGIN + (self.half - y) * self.k

    def box(self, cx, cy, sx, sy, **style):
        self.draw.rectangle([*self.at(cx - sx / 2, cy + sy / 2), *self.at(cx + sx / 2, cy - sy / 2)], **style)

    def circle(self, xy, radius, **style):
        x, y = self.at(*xy)
        r = radius * self.k
        self.draw.ellipse([x - r, y - r, x + r, y + r], **style)

    def line(self, points, color, width=1):
        if len(points) > 1:
            self.draw.line([self.at(*p) for p in points], fill=color, width=round(width * SCALE), joint="curve")

    def cone(self, xy, heading, radius, half_angle, obstacles, color):
        """What a sentinel sees: walls block its view."""
        points = [xy]
        for k in range(61):
            a = heading + half_angle * (k / 30 - 1)
            d = min([radius] + [ray_box_distance(xy, a, box) for box in obstacles])
            points.append((xy[0] + d * math.cos(a), xy[1] + d * math.sin(a)))
        self.draw.polygon([self.at(*p) for p in points], fill=color)

    def room(self, arena):
        h = arena.half_size
        self.circle(arena.checkpoint, arena.checkpoint_radius, fill=(76, 200, 90, 150))
        self.circle(arena.exit, arena.exit_radius, fill=(80, 100, 240, 150))
        for obstacle in arena.obstacles:
            self.box(*obstacle, fill=WALL)
        self.box(0, 0, 2 * h, 2 * h, outline=BLACK, width=3 * SCALE)

    def robot(self, xy, heading, touching=False):
        self.circle(xy, BODY_RADIUS, fill=(235, 120, 0) if touching else BLACK)
        tip = (xy[0] + BODY_RADIUS * math.cos(heading), xy[1] + BODY_RADIUS * math.sin(heading))
        self.line([xy, tip], (255, 255, 255), 3)

    def result(self):
        return self.image.resize((SIZE, SIZE), Image.LANCZOS)


def draw_env(env, trail, touching):
    arena, sentinels, lidar = env.cfg.arena, env.cfg.sentinels, env.cfg.lidar
    canvas = Canvas(arena.half_size)
    canvas.room(arena)
    xy, heading = env._robot_pose()
    for s in env.sentinels:
        canvas.line([*s.waypoints, s.waypoints[0]], (200, 30, 30, 70))
        canvas.cone(s.position, s.heading, sentinels.detection_range, sentinels.detection_half_angle,
                    arena.obstacles, (200, 30, 30, 60))
    if env.last_lidar is not None:
        for angle, d in zip(lidar_angles(lidar.num_rays), env.last_lidar * lidar.max_range):
            end = (xy[0] + d * math.cos(heading + angle), xy[1] + d * math.sin(heading + angle))
            canvas.line([xy, end], (40, 110, 220, 120))
            if d < lidar.max_range - 1e-6:
                canvas.circle(end, 0.009, fill=(40, 110, 220))
    for s in env.sentinels:
        canvas.circle(s.position, lidar.sentinel_radius, fill=RED)
    canvas.line(trail, (20, 20, 20, 130), 1.5)
    canvas.robot(xy, heading, touching)
    return canvas.result()


class Player:
    """Runs one episode after the other. ``wheels`` (not None) means that a person is driving."""

    def __init__(self, env, model=None, seed=1000, noise=True):
        import numpy as np

        self.env, self.model, self.noise, self.seed = env, model, noise, seed
        self.rng = np.random.default_rng(seed)
        self.manual, self.wheels = model is None, (0.0, 0.0)
        self.episode, self.wins, self.finished = 0, 0, 0
        self.new_episode()

    def new_episode(self):
        self.obs, _ = self.env.reset(seed=self.seed + self.episode)
        self.episode += 1
        self.trail, self.touching = [self.env._robot_pose()[0]], False
        self.outcome, self.assisted = None, self.manual

    def action(self):
        if self.manual:
            self.assisted = True
            return self.wheels
        mean, _ = self.model.predict(self.obs, deterministic=True)
        if self.noise:  # the robot is trained and tested with this noise
            mean = mean + self.model.policy.log_std.exp().detach().numpy() * self.rng.standard_normal(2)
        return mean.clip(-1, 1)

    def step(self):
        self.obs, _, terminated, truncated, info = self.env.step(self.action())
        self.trail.append(self.env._robot_pose()[0])
        self.touching = info["body_contact"]
        if terminated or truncated:
            self.outcome = ("EXIT REACHED" if info["is_success"] else "DETECTED" if info["detected"] else
                            "HIT A WALL" if info["collided"] else "TIME OUT")
            if not self.assisted:  # episodes driven by a person do not count
                self.finished += 1
                self.wins += info["is_success"]

    def status(self):
        text = f"episode {self.episode}   {self.env.steps * self.env.dt:.0f} s   "
        text += "you drive" if self.manual else f"model: {self.wins} of {self.finished} episodes won"
        text += "   checkpoint reached" if self.env.checkpoint_reached else ""
        return text + ("   TOUCHING A WALL" if self.touching else "") + (f"   {self.outcome}" if self.outcome else "")

    def picture(self):
        return draw_env(self.env, self.trail, self.touching)


def save_gif(player, path, episodes, every=4):
    frames = []
    for _ in range(episodes):
        while player.outcome is None:
            player.step()
            if player.env.steps % every == 0 or player.outcome:
                frame = player.picture()
                ImageDraw.Draw(frame).text((28, 26), player.status(), fill=BLACK, font=ImageFont.load_default(size=14))
                frames.append(frame.quantize(64))
        frames += [frames[-1]] * 8
        player.new_episode()
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=60, loop=0)
    print(f"saved {path}")


def show(player):
    import time
    import tkinter as tk

    from PIL import ImageTk

    window = tk.Tk()
    window.title("Python simulator")
    window.resizable(False, False)
    view, text = tk.Label(window), tk.Label(window, font=("Segoe UI", 11), anchor="w")
    view.pack()
    text.pack(fill="x", padx=12)
    tk.Label(window, fg="#666", text="arrows: drive    M: robot / you    SPACE: pause    N: new episode    + / -: speed",
             font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=12, pady=(0, 8))
    state = {"pause": False, "speed": 1, "wait": 0.0, "next": time.perf_counter()}
    held = {}  # key -> None while it is down, or the time at which it was released

    def down(event):
        key = event.keysym
        if key in ("Up", "Down", "Left", "Right"):
            held[key] = None
            player.manual = True
        elif key in ("m", "M") and player.model is not None:
            player.manual = not player.manual
        elif key == "space":
            state["pause"] = not state["pause"]
        elif key in ("n", "N"):
            player.new_episode()
        elif key in ("plus", "KP_Add", "equal"):
            state["speed"] = min(state["speed"] * 2, 8)
        elif key in ("minus", "KP_Subtract"):
            state["speed"] = max(state["speed"] // 2, 1)

    def up(event):
        if event.keysym in held:
            held[event.keysym] = time.perf_counter()

    def drive():
        now = time.perf_counter()
        for key in [k for k, t in held.items() if t is not None and now - t > 0.04]:  # ignore key repeat
            del held[key]
        forward = ("Up" in held) - ("Down" in held)
        turn = 0.35 * (("Left" in held) - ("Right" in held))
        player.wheels = (max(-1, min(1, forward - turn)), max(-1, min(1, forward + turn)))

    def tick():
        start = time.perf_counter()
        drive()
        if player.outcome is not None:  # leave the result on screen for a moment
            if not state["pause"] and start > state["wait"]:
                player.new_episode()
        elif not state["pause"]:
            for _ in range(state["speed"]):
                player.step()
                if player.outcome is not None:
                    state["wait"] = start + 1.5
                    break
        view.image = ImageTk.PhotoImage(player.picture())
        view.configure(image=view.image)
        text.configure(text=player.status() + f"   x{state['speed']}" + ("   PAUSED" if state["pause"] else ""))
        now = time.perf_counter()
        state["next"] = max(state["next"] + player.env.dt, now - 0.2)  # real time, also after a slow frame
        window.after(max(1, int(1000 * (state["next"] - now))), tick)

    window.bind("<KeyPress>", down)
    window.bind("<KeyRelease>", up)
    window.after(1, tick)
    window.focus_force()
    window.mainloop()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="3")
    p.add_argument("--map", default=None, help="stage 4 only: hand-made room 00-09 (see MAPS in config.py)")
    p.add_argument("--model", help="trained model; without it you drive the robot")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--no-noise", action="store_true", help="always take the most likely action of the model")
    p.add_argument("--save", help="save a .gif (or a .png of the start) instead of opening a window")
    p.add_argument("--episodes", type=int, default=1, help="with --save: number of episodes")
    args = p.parse_args(argv)

    env = make_python_env(make_stage_config(args.stage, args.map), args.seed)
    model = None
    if args.model:
        from stable_baselines3 import PPO

        model = PPO.load(ROOT / args.model, device="cpu")
        if model.observation_space.shape != env.observation_space.shape:
            raise SystemExit(f"{args.model} was not trained for stage {args.stage}: it expects "
                             f"{model.observation_space.shape[0]} inputs and this stage gives {env.observation_space.shape[0]}")
    player = Player(env, model, args.seed, noise=not args.no_noise)
    if not args.save:
        show(player)
    elif args.save.endswith(".png"):
        (ROOT / args.save).parent.mkdir(parents=True, exist_ok=True)
        player.picture().save(ROOT / args.save)
        print(f"saved {ROOT / args.save}")
    elif model is None:
        raise SystemExit("--save with a .gif needs --model")
    else:
        save_gif(player, ROOT / args.save, args.episodes)


if __name__ == "__main__":
    main()
