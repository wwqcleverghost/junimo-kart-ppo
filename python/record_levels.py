"""录像：用某个模型把每一关各打一遍（从检查点复活，命用完或通关为止），存成 GIF。

    python record_levels.py --model runs/ppo_v2/ppo_51750000_steps.zip
    python record_levels.py --model ... --levels 3 6 9 --stochastic
录像在 runs/videos/ 里；同时会弹出一个窗口实时显示。
"""
import argparse
import os

import pygame
from PIL import Image
from stable_baselines3 import PPO

from jkrl import JunimoKartEnv
from jkrl.features import LEVELS
from jkrl.viz import Visualizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--out", default="runs/videos")
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    tag = os.path.basename(args.model).replace(".zip", "").replace("ppo_", "")
    viz = Visualizer(scale=args.scale, title="Junimo Kart - AI recording")
    os.makedirs(args.out, exist_ok=True)
    for lvl in args.levels:
        env = JunimoKartEnv(levels=[lvl])
        obs, info = env.reset()
        frames = []
        for t in range(args.max_steps):
            a, _ = model.predict(obs, deterministic=not args.stochastic)
            obs, r, term, trunc, info = env.step(int(a))
            viz.extra_text = f"死 {info['deaths']} 次"
            viz.draw(env._raw, int(a))
            raw = pygame.image.tostring(viz.screen, "RGB")
            frames.append(Image.frombytes("RGB", viz.screen.get_size(), raw).quantize(colors=32))
            if term or trunc:
                break
        env.close()
        result = "通关" if info["finished"] else "GameOver"
        path = os.path.join(args.out, f"level{lvl}_{result}_{tag}.gif")
        # 每步 = 3 帧游戏画面 = 1/20 秒，所以 50 毫秒一帧就是原速
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0, optimize=True)
        print(f"关 {lvl}: {result}，走到 {info['progress']:.0%}，死 {info['deaths']} 次 → {path}", flush=True)
    viz.close()


if __name__ == "__main__":
    main()
