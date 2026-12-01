"""第一步：测试 Python 能不能控制游戏。

用法（先用 SMAPI 启动星露谷并读取存档）：
    python test_connection.py              # 正常速度，随机按键，弹出简化画面
    python test_connection.py --fast       # 快速模式，测一下每秒能跑多少步
"""
import argparse
import random
import time

from jkrl import JunimoKartClient, encode, OBS_DIM
from jkrl.viz import Visualizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()

    c = JunimoKartClient()
    print("连接中…", c.connect())
    o = c.reset(level=args.level, fast=args.fast)
    print(f"reset 成功：关卡 {o['theme']}，玩家位置 ({o['x']:.0f}, {o['y']:.0f})，"
          f"轨道段数 {len(o['tracks'])}，观测向量长度 {encode(o).shape[0]} (应为 {OBS_DIM})")

    viz = None if args.fast else Visualizer()
    t0 = time.time()
    deaths = finishes = 0
    action = 0
    for i in range(args.steps):
        # 随机策略：大部分时间松开，偶尔按住一会儿
        if random.random() < 0.08:
            action = 1 - action
        o = c.step(action, frames=3)
        if viz:
            viz.draw(o, action)
        if o["died"] or o["finished"]:
            deaths += o["died"]
            finishes += o["finished"]
            o = c.reset(level=args.level, fast=args.fast, checkpoint=bool(o["died"]))
    dt = time.time() - t0
    print(f"{args.steps} 步用时 {dt:.1f}s，约 {args.steps / dt:.0f} 步/秒（= {args.steps * 3 / dt / 60:.1f} 倍速）")
    print(f"随机策略：死亡 {deaths} 次，到终点 {finishes} 次")
    c.close()


if __name__ == "__main__":
    main()
