"""让训练好的 AI 正式玩：接管你游戏里的 Junimo Kart（进度模式），正常速度，不补命。

用法：
    1. 在游戏里打开 Junimo Kart（酒吧里的街机，或 SMAPI 控制台输入 jk_start）
    2. python play.py --model runs/ppo/latest.zip
    3. 看它从头打到结局。Ctrl+C 停止，控制权还给你。

    python play.py --model ... --level 0 --practice   # 只看它练某一关（训练模式，正常速度）
"""
import argparse

from stable_baselines3 import PPO

from jkrl import JunimoKartClient, encode
from jkrl.viz import Visualizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--practice", action="store_true")
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--no-viz", action="store_true")
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    c = JunimoKartClient()
    c.connect()
    o = c.reset(level=args.level, fast=False) if args.practice else c.attach(fast=False)
    viz = None if args.no_viz else Visualizer(title="Junimo Kart - AI playing")

    toggle = 0
    try:
        while True:
            if o["state"] == "Ingame" and not o["respawning"]:
                action, _ = model.predict(encode(o), deterministic=True)
                action = int(action)
            else:
                # 标题 / 地图 / 过场：交替按键把画面点过去
                toggle = 1 - toggle
                action = toggle
            o = c.step(action, args.frames)
            o["last_action"] = int(action)   # v2 观测里有“上一步的动作”
            if viz:
                viz.draw(o, action)
            if args.practice and (o["died"] or o["finished"]):
                print("通关!" if o["finished"] else "死了，从检查点继续")
                o = c.reset(level=args.level, fast=False, checkpoint=bool(o["died"]))
    except (KeyboardInterrupt, ConnectionError, RuntimeError) as e:
        print("结束：", e)
    finally:
        c.close()


if __name__ == "__main__":
    main()
