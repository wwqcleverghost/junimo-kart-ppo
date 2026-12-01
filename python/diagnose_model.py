"""诊断：用某个存档的模型快速跑若干局，统计它死在哪里、被什么弄死。
（需要训练停着——游戏同一时间只能接一个 Python 程序）

    python diagnose_model.py --model runs/ppo/ppo_1600000_steps.zip --level 0 --episodes 20
    python diagnose_model.py ... --stochastic     # 按概率选动作（和训练时一样）；默认是确定性（取概率最大的）
"""
import argparse
from collections import Counter

import numpy as np
from stable_baselines3 import PPO

from jkrl import JunimoKartEnv
from jkrl.callbacks import summarize_deaths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--stochastic", action="store_true")
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    env = JunimoKartEnv(levels=[args.level])
    deaths, finished, progress, hold = [], 0, [], []
    try:
        for ep in range(args.episodes):
            obs, info = env.reset()
            while True:
                a, _ = model.predict(obs, deterministic=not args.stochastic)
                hold.append(int(a))
                obs, r, term, trunc, info = env.step(int(a))
                if info["death"]:
                    deaths.append(info["death"])
                if term or trunc:
                    break
            finished += info["finished"]
            progress.append(info["progress"])
            print(f"第 {ep + 1:2d} 局：走到 {info['progress']:.0%}，死 {info['deaths']} 次，"
                  f"{'通关' if info['finished'] else 'Game Over'}", flush=True)
    finally:
        env.close()

    mode = "按概率选动作" if args.stochastic else "确定性"
    print(f"\n[{mode}] {args.episodes} 局：通关 {finished} 局（{finished / args.episodes:.0%}），"
          f"平均走到 {np.mean(progress):.0%}，按住跳跃键的时间占 {np.mean(hold):.0%}")
    if deaths:
        print(summarize_deaths(deaths))
        by_cause_air = Counter((d["cause"], "空中" if d["airborne"] else "地上") for d in deaths)
        print("死因 × 状态：" + "  ".join(f"{c}/{s}:{n}" for (c, s), n in by_cause_air.most_common()))


if __name__ == "__main__":
    main()
