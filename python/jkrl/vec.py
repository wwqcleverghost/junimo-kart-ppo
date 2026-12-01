"""轻量的并行环境子进程：只加载游戏通信 + 特征转换，不加载 PyTorch / SB3。

为什么要自己写：SB3 自带的 SubprocVecEnv 会让每个子进程都 import stable_baselines3，
进而加载整个 PyTorch（GPU 版有好几 GB 的 CUDA 库）。16 个子进程就把内存（页面文件）撑爆了。
子进程其实只需要和游戏说话、把状态转成向量，根本用不到神经网络。

这个文件不能 import torch / stable_baselines3（子进程会加载它）。
主进程那一侧的 VecEnv 类在 sb3_vec.py 里。
"""
from __future__ import annotations

import time

INFO_KEYWORDS = ("level", "finished", "progress", "deaths")


def worker(remote, parent_remote, env_kwargs: dict):
    """子进程主循环。自带 Monitor 的功能（每局结束时在 info["episode"] 里填总奖励和长度）。"""
    parent_remote.close()
    from .env import JunimoKartEnv

    env = JunimoKartEnv(**env_kwargs)
    ep_r, ep_l, t0 = 0.0, 0, time.time()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, r, terminated, truncated, info = env.step(data)
                ep_r += r
                ep_l += 1
                done = terminated or truncated
                if done:
                    ep = {"r": round(ep_r, 6), "l": ep_l, "t": round(time.time() - t0, 6)}
                    for k in INFO_KEYWORDS:
                        ep[k] = info.get(k)
                    info["episode"] = ep
                    info["TimeLimit.truncated"] = truncated and not terminated
                    info["terminal_observation"] = obs
                    obs, _ = env.reset()
                    ep_r, ep_l = 0.0, 0
                remote.send((obs, r, done, info))
            elif cmd == "reset":
                seed, options = data
                obs, info = env.reset(seed=seed, options=options)
                ep_r, ep_l = 0.0, 0
                remote.send((obs, info))
            elif cmd == "env_method":
                name, args, kwargs = data
                remote.send(getattr(env, name)(*args, **kwargs))
            elif cmd == "get_attr":
                remote.send(getattr(env, data))
            elif cmd == "set_attr":
                remote.send(setattr(env, data[0], data[1]))
            elif cmd == "spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "close":
                env.close()
                remote.close()
                break
    except (EOFError, KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        try:
            env.close()
        except Exception:
            pass
