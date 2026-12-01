"""主进程这一侧：把 vec.worker 子进程包装成 SB3 的 VecEnv（只在主进程 import，会加载 SB3）。"""
from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from .vec import worker


class LightSubprocVecEnv(VecEnv):
    """和 SB3 的 SubprocVecEnv 用法一样，但子进程不加载 PyTorch。"""

    def __init__(self, env_kwargs_list: list[dict]):
        # 子进程继承这些环境变量：NumPy 的 OpenBLAS 默认按 CPU 线程数（20）预留内存，
        # 16 个子进程加起来非常吃内存；子进程几乎不做矩阵运算，1 个线程就够
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
        ctx = mp.get_context("spawn")
        n = len(env_kwargs_list)
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(n)])
        self.processes = []
        for work, remote, kw in zip(self.work_remotes, self.remotes, env_kwargs_list):
            p = ctx.Process(target=worker, args=(work, remote, kw), daemon=True)
            p.start()
            self.processes.append(p)
            work.close()
        self.remotes[0].send(("spaces", None))
        obs_space, act_space = self.remotes[0].recv()
        self.waiting = False
        self.closed = False
        super().__init__(n, obs_space, act_space)

    def step_async(self, actions: np.ndarray) -> None:
        for remote, a in zip(self.remotes, actions):
            remote.send(("step", int(a)))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs), np.array(rews, dtype=np.float32), np.array(dones), list(infos)

    def reset(self):
        for i, remote in enumerate(self.remotes):
            remote.send(("reset", (self._seeds[i], self._options[i])))
        results = [remote.recv() for remote in self.remotes]
        obs, self.reset_infos = zip(*results)
        self.reset_infos = list(self.reset_infos)
        self._reset_seeds()
        self._reset_options()
        return np.stack(obs)

    def close(self) -> None:
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                try:
                    remote.recv()
                except Exception:
                    pass
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for p in self.processes:
            p.join(timeout=10)
        self.closed = True

    def _targets(self, indices):
        return [self.remotes[i] for i in self._get_indices(indices)]

    def get_attr(self, attr_name, indices=None):
        targets = self._targets(indices)
        for r in targets:
            r.send(("get_attr", attr_name))
        return [r.recv() for r in targets]

    def set_attr(self, attr_name, value, indices=None):
        targets = self._targets(indices)
        for r in targets:
            r.send(("set_attr", (attr_name, value)))
        for r in targets:
            r.recv()

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        targets = self._targets(indices)
        for r in targets:
            r.send(("env_method", (method_name, method_args, method_kwargs)))
        return [r.recv() for r in targets]

    def env_is_wrapped(self, wrapper_class, indices=None):
        # 子进程里自带 Monitor 的功能，对 SB3 来说相当于“已经包了 Monitor”
        return [True for _ in self._get_indices(indices)]
