"""训练回调（只在主进程 import：会加载 SB3 / PyTorch）。"""
from collections import Counter, defaultdict, deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .features import LEVELS

def crossed(prev: int, now: int, every: int) -> bool:
    """步数从 prev 走到 now 的过程中，有没有跨过 every 的整数倍（并行时步数一次涨 n_envs）。"""
    return every > 0 and now // every > prev // every


class LevelStats(BaseCallback):
    """统计每一关最近 50 局的“通关率”“平均进度”“平均死亡次数”，写进 TensorBoard。
    只算从关卡开头开始的局：无限命模式下“接着练”的局不算，所以这几个数和正式规则下的可以直接比。

    另外记 lambda = 打完一整关平均要死几次 = 总死亡次数 ÷ 总进度（最近 50 次“练完一关”）。
    无限命模式下“一关”包括接着练的部分，难关的后半段也算进去；
    chain_finish = 接着练最后走到终点的比例（只在无限命模式下记）。"""

    def __init__(self):
        super().__init__()
        self.finish = defaultdict(lambda: deque(maxlen=50))
        self.progress = defaultdict(lambda: deque(maxlen=50))
        self.deaths = defaultdict(lambda: deque(maxlen=50))
        self.chain = defaultdict(lambda: deque(maxlen=50))   # (到没到终点, 一共死了几次, 走到的进度)
        self.retry = False                                    # 见过“接着练”的局 = 无限命模式

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done:
                continue
            lv = info["level"]
            if info.get("fresh", True):
                self.finish[lv].append(float(info["finished"]))
                self.progress[lv].append(info["progress"])
                self.deaths[lv].append(info["deaths"])
            else:
                self.retry = True
            if info.get("chain_end", True):
                self.chain[lv].append((float(info["finished"]), info.get("chain_deaths", info["deaths"]),
                                       info["progress"]))
        if self.n_calls % 200 == 0:
            for lv in sorted(self.finish):
                self.logger.record(f"level_{lv}/finish_rate", np.mean(self.finish[lv]))
                self.logger.record(f"level_{lv}/progress", np.mean(self.progress[lv]))
                self.logger.record(f"level_{lv}/deaths_per_episode", np.mean(self.deaths[lv]))
            for lv in sorted(self.chain):
                c = self.chain[lv]
                self.logger.record(f"level_{lv}/lambda", sum(x[1] for x in c) / max(sum(x[2] for x in c), 1e-3))
                if self.retry:
                    self.logger.record(f"level_{lv}/chain_finish", np.mean([x[0] for x in c]))
        return True


def summarize_deaths(deaths: list[dict]) -> str:
    n = len(deaths)
    causes = Counter(d["cause"] for d in deaths)
    air = sum(d["airborne"] for d in deaths)
    buckets = Counter(min(int(d["progress"] * 10), 9) for d in deaths)
    c = " ".join(f"{k}:{v / n:.0%}" for k, v in causes.most_common())
    b = " ".join(f"{i * 10}-{i * 10 + 10}%:{buckets.get(i, 0)}" for i in range(10))
    return f"最近 {n} 次死亡 | 死因 {c} | 空中死 {air / n:.0%} | 死在全关的位置 {b}"


class DeathStats(BaseCallback):
    """统计死因：每 100k 步打印一次“最近的死亡都是怎么死的、死在哪”。"""

    def __init__(self, every: int = 100_000):
        super().__init__()
        self.every = every
        self.recent = deque(maxlen=500)
        self.last = 0

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            d = info.get("death")
            if d:
                self.recent.append(d)
        if crossed(self.last, self.num_timesteps, self.every) and self.recent:
            print("★ DEATHS " + summarize_deaths(list(self.recent)), flush=True)
        self.last = self.num_timesteps
        return True


class Curriculum(BaseCallback):
    """课程学习：先只练第 1 关；最近 50 局通关率 ≥ threshold 后，换成全部关卡混合训练，
    并且按“弱项加权”选关：通关率越低的关卡越常被选到。

    权重 = max(floor, (1 − 通关率) ^ power)
        power = 1, floor = 0.1：温和（最早的设置）
        power = 2, floor = 0.05：更偏向弱项。例如通关率 60% 的关卡权重 0.16，0% 的关卡权重 1，
                                 弱项被选中的概率大约是强项的 6 倍；强项仍保留一点练习，防止遗忘。"""

    def __init__(self, first_level: int, threshold: float, start_mixed: bool,
                 power: float = 1.0, floor: float = 0.1):
        super().__init__()
        self.first_level = first_level
        self.threshold = threshold
        self.mixed = start_mixed
        self.power = power
        self.floor = floor
        self.finish = defaultdict(lambda: deque(maxlen=50))
        self.episodes = 0
        self.last = 0

    def _set(self, levels, weights=None):
        self.training_env.env_method("set_levels", levels, weights)

    def _on_training_start(self) -> None:
        self.last = self.num_timesteps
        if self.mixed:
            self._go_mixed(announce=False)
        else:
            self._set([self.first_level])
            print(f"课程：先只练关卡 {self.first_level}，通关率到 {self.threshold:.0%} 后换全部关卡", flush=True)

    def _go_mixed(self, announce: bool = True):
        self.mixed = True
        self._reweight()
        if announce:
            print(f"★ CURRICULUM 关卡 {self.first_level} 最近 50 局通关率达到 {self.threshold:.0%}"
                  f"（第 {self.num_timesteps} 步），换成全部关卡混合训练", flush=True)

    def _reweight(self):
        w = []
        for lv in LEVELS:
            q = self.finish[lv]
            rate = float(np.mean(q)) if len(q) >= 10 else 0.0   # 没怎么练过的关卡当作 0%
            w.append(max(self.floor, (1.0 - rate) ** self.power))
        self._set(list(LEVELS), w)
        return w

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done or not info.get("fresh", True):   # 无限命模式下接着练的局不算通关率
                continue
            self.finish[info["level"]].append(float(info["finished"]))
            self.episodes += 1
            if not self.mixed:
                q = self.finish[self.first_level]
                if len(q) >= 50 and np.mean(q) >= self.threshold:
                    self._go_mixed()
            elif self.episodes % 20 == 0:
                self._reweight()
        if self.mixed and crossed(self.last, self.num_timesteps, 100_000):
            w = self._reweight()
            s = " ".join(f"{lv}:{wi:.2f}" for lv, wi in zip(LEVELS, w))
            print(f"★ WEIGHTS 第 {self.num_timesteps} 步 选关权重 {s}", flush=True)
        self.last = self.num_timesteps
        return True


class ModelCheckpointDemo(BaseCallback):
    """每存一次模型，屏幕上那一局就用正常速度 + 简化画面演示一局，演示完打印结果。"""

    def __init__(self, save_freq: int):
        super().__init__()
        self.save_freq = save_freq
        self.last = 0

    def _on_training_start(self) -> None:
        self.last = self.num_timesteps

    def _on_step(self) -> bool:
        if crossed(self.last, self.num_timesteps, self.save_freq):
            self.training_env.env_method("request_demo")
            print(f"★ MODEL CHECKPOINT 第 {self.num_timesteps} 步的模型已保存，下一局用正常速度演示", flush=True)
        self.last = self.num_timesteps
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and info.get("demo"):
                result = "到终点!" if info["finished"] else f"Game Over（死了 {info['deaths']} 次）"
                print(f"★ DEMO RESULT 关卡{info['level']}：走到 {info['progress']:.0%}，"
                      f"过了 {info['checkpoints']} 个检查点，{result}", flush=True)
        return True
