"""Gymnasium 环境：把 Junimo Kart 包装成标准的强化学习接口。

强化学习的循环：
    obs = env.reset()                 # 开始一局，拿到初始观测 s0
    while not done:
        action = policy(obs)          # 智能体根据观测选动作 a_t
        obs, reward, terminated, truncated, info = env.step(action)   # 环境返回 s_{t+1}, r_t
这里：
    动作空间 Discrete(2)：0 = 松开跳跃键，1 = 按住跳跃键
    观测空间 Box(OBS_DIM)：features.encode 生成的向量（连续值）

一局（episode）= 一关，规则和正式游戏一样：
    开局 3 条命；掉一条命 → 扣分，从检查点复活，这一局继续；
    命用完（Game Over）→ 再扣一大笔，这一局结束，下一局从关卡开头重来；
    到终点 → 加分，这一局结束。

无限命模式（refill_lives=True，train.py --infinite-lives）：
    mod 会在游戏里把命补满，游戏本身永远不会结束，所以命数由这里按真实规则自己记。
    按真实规则 Game Over 时：扣分、“这一局结束”都和正式规则一样；
    但下一局不重开关卡，而是从刚才死的检查点“接着练”，再给 3 条命。
    好处：难关的后半段也能练到；而从关卡开头开始的局，统计上和正式规则完全一样（通关率可以直接比）。
    接着练什么时候停（下一局换关、从头开始）：
        这一关从开头算一共走满 max_steps 步；或者连续 retry_stuck 次“接着练”都没过新检查点（卡死了）。
"""
from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .client import JunimoKartClient
from .diagnose import classify_death
from .features import LEVELS, OBS_DIM, TILE, encode


class JunimoKartEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        levels: list[int] | None = None,
        level_weights: list[float] | None = None,
        frames_per_step: int = 3,
        fast: bool = True,
        max_steps: int = 8000,
        port: int = 5555,
        render_mode: str | None = None,
        refill_lives: bool = False,     # True = 无限命：按真实规则 Game Over 后，从检查点接着练（见文件开头）
        retry_stuck: int = 3,           # 无限命：连续几次接着练都没过新检查点，就换关
        # 奖励设计（都可以在 train.py 的命令行里改）
        progress_reward: float = 0.1,   # 每前进 1 格
        progress_new_only: bool = False,  # True：只奖励第一次走到的路（复活后重走的不给分）
        coin_reward: float = 0.1,       # 每个金币（水果算 10 个金币）
        life_penalty: float = -5.0,     # 掉一条命
        game_over_penalty: float = -20.0,  # 命用完，额外再扣
        finish_bonus: float = 10.0,     # 到终点
    ):
        super().__init__()
        self.levels = levels or LEVELS
        self.level_weights = level_weights
        self.frames = frames_per_step
        self.fast = fast
        self.max_steps = max_steps
        self.refill_lives = refill_lives
        self.retry_stuck = retry_stuck
        self.progress_reward = progress_reward
        self.progress_new_only = progress_new_only
        self.coin_reward = coin_reward
        self.life_penalty = life_penalty
        self.game_over_penalty = game_over_penalty
        self.finish_bonus = finish_bonus
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(OBS_DIM,), dtype=np.float32)

        self.client = JunimoKartClient(port=port)
        self.client.connect()
        self._viz = None
        self._raw: dict | None = None
        self._level = self.levels[0]
        self._steps = 0
        self._deaths = 0
        self._best_x = 0.0
        self._cp_x = 0.0
        self._checkpoints = 0
        self.demo_next = False    # 置 True：下一局用正常速度 + 简化画面放给人看
        self._demo = False
        self._lives = 3           # 按真实规则算的剩余命数（无限命模式下游戏里的命被补满了，只能自己记）
        self._fresh = True        # 这一局是从关卡开头开始的（通关率等统计只算这种局）
        self._continue = False    # 下一局从检查点接着练（无限命模式下，按真实规则 Game Over 之后）
        self._chain_steps = 0     # 这一关从开头到现在一共走了几步（包括接着练的部分）
        self._chain_deaths = 0    # 同上，一共死了几次
        self._stuck = 0           # 连续几次“接着练”都没过新检查点

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if self._continue and "level" not in options:
            return self._continue_from_checkpoint()
        self._continue = False
        if "level" in options:
            self._level = int(options["level"])
        else:
            self._level = random.choices(self.levels, weights=self.level_weights)[0]
        if self._demo and self._viz is not None and self.render_mode != "human":
            self._viz.close()      # 演示局结束：关掉简化画面窗口，回到高速训练
            self._viz = None
        self._demo = self.demo_next
        self.demo_next = False
        # 每一局都从关卡开头、3 条命开始
        raw = self.client.reset(level=self._level, fast=self._fast_now(), refill=self.refill_lives)
        raw["last_action"] = 0

        self._raw = raw
        self._steps = 0
        self._deaths = 0
        self._lives = 3
        self._fresh = True
        self._chain_steps = 0
        self._chain_deaths = 0
        self._stuck = 0
        self._best_x = raw["x"]
        self._cp_x = raw["checkpoint_x"]
        self._checkpoints = 0
        return encode(raw), self._info(raw)

    def _continue_from_checkpoint(self):
        """无限命：按真实规则已经 Game Over，但游戏里还活着 → 走完复活流程，从检查点再给 3 条命接着练。"""
        self._continue = False
        raw = self.client.reset(level=self._level, fast=self._fast_now(), checkpoint=True, refill=True)
        raw["last_action"] = 0
        self._lives = 3
        raw["lives"] = self._lives      # 观测里的命数也按“新的一局”算
        self._raw = raw
        self._fresh = False
        self._steps = 0
        self._deaths = 0
        self._cp_x = raw["checkpoint_x"]
        self._checkpoints = 0
        # _best_x 不清零：progress_new_only 时，复活后重走的路不给分（和同一局里复活一样）
        return encode(raw), self._info(raw)

    def step(self, action):
        prev = self._raw
        raw = self.client.step(int(action), self.frames)
        self._steps += 1
        self._chain_steps += 1

        died, finished = bool(raw["died"]), bool(raw["finished"])
        terminated = False
        reward = 0.0

        # 金币：100 个时会清零并 +1 命，所以差值是负的要加回 100
        d_coins = int(raw["coins"]) - int(prev["coins"])
        if d_coins < 0:
            d_coins += 100
            self._lives += 1
        reward += self.coin_reward * d_coins

        death = None
        if died:
            self._deaths += 1
            self._chain_deaths += 1
            self._lives -= 1
            death = classify_death(prev)
            reward += self.life_penalty
            # 无限命模式下游戏自己不会 Game Over，按真实规则判断：命数 < 0
            if raw["game_over"] or (self.refill_lives and self._lives < 0):
                reward += self.game_over_penalty
                terminated = True
                if self.refill_lives and not raw["game_over"] and not self._demo:
                    # 游戏里其实还活着：下一局从检查点接着练。接着练的局没过新检查点 = 卡住了一次
                    stuck = (not self._fresh) and self._checkpoints == 0
                    self._stuck = self._stuck + 1 if stuck else 0
                    self._continue = self._chain_steps < self.max_steps and self._stuck < self.retry_stuck
            else:
                # 还有命：让游戏走完复活流程，从检查点继续这一局
                raw = self.client.reset(level=self._level, fast=self._fast_now(), checkpoint=True,
                                        refill=self.refill_lives)
        elif self.progress_new_only:
            # 只算超过“这一局最远位置”的那部分：复活后从检查点重走，到原来最远处之前都是 0
            reward += self.progress_reward * max(0.0, raw["x"] - self._best_x) / TILE
        else:
            reward += self.progress_reward * (raw["x"] - prev["x"]) / TILE

        if finished:
            reward += self.finish_bonus
            terminated = True

        raw["last_action"] = int(action) if not died else 0   # v2 观测：上一步按没按（复活后算松开）
        if self.refill_lives:
            raw["lives"] = max(self._lives, 0)      # 观测里的命数按真实规则（游戏里的被补满了）
        self._best_x = max(self._best_x, raw["x"])
        if raw["checkpoint_x"] > self._cp_x + 1:     # 检查点位置往前移了 = 过了一个新检查点
            self._cp_x = raw["checkpoint_x"]
            self._checkpoints += 1
        self._raw = raw
        # 步数上限按“这一关一共走了几步”算（包括接着练的部分）；正式规则下就是这一局的步数
        truncated = (not terminated) and self._chain_steps >= self.max_steps
        if self.render_mode == "human" or self._demo:
            self.render()
        info = self._info(raw)
        info["death"] = death          # 只有死亡那一步不是 None：{cause, airborne, progress, level}
        info["chain_end"] = (terminated or truncated) and not self._continue   # 这一关练完了，下一局换关
        return encode(raw), float(reward), terminated, truncated, info

    # ---- 给训练回调用的方法（并行时回调在主进程，环境在子进程，只能通过 env_method 调用）
    def set_levels(self, levels, weights=None):
        self.levels = list(levels)
        self.level_weights = list(weights) if weights is not None else None

    def request_demo(self):
        """下一局用正常速度 + 简化画面演示。只有屏幕上显示的那个环境才演示。"""
        if self._raw is None or self._raw.get("visible", True):
            self.demo_next = True

    def _fast_now(self) -> bool:
        return self.fast and not self._demo

    def _info(self, raw: dict) -> dict:
        dist = max(raw.get("distance", 350), 1)
        return {
            "level": raw["theme"],
            "progress": min(self._best_x / TILE / dist, 1.0),   # 0~1，这一局最远走到全关的百分之多少
            "finished": bool(raw["finished"]),
            "died": bool(raw["died"]),
            "game_over": bool(raw["game_over"]) or (self.refill_lives and self._lives < 0),
            "deaths": self._deaths,
            "checkpoints": self._checkpoints,   # 这一局过了几个检查点
            "demo": self._demo,
            "lives": int(raw["lives"]),         # 无限命模式下是按真实规则算的命数
            "fresh": self._fresh,               # 这一局从关卡开头开始（False = 无限命模式下接着练的局）
            "chain_deaths": self._chain_deaths, # 这一关从开头到现在一共死了几次
            "chain_steps": self._chain_steps,
        }

    def render(self):
        if self._viz is None:
            from .viz import Visualizer
            self._viz = Visualizer()
        if self._raw is not None:
            self._viz.draw(self._raw)

    def close(self):
        if self._viz is not None:
            self._viz.close()
        self.client.close()
