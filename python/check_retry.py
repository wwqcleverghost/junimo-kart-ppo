"""每 30 分钟检查：无限命（接着练）这一轮 vs 重启前（53.25M~56.25M）的各关数字。

    python check_retry.py [窗口步数，默认 1000000]
"""
import os
import re
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "runs", "train_night.log")
RUN = os.path.join(HERE, "runs", "ppo_v2_retry")
MARK = "继续训练： runs\\ppo_v2_retry"
KEYS = ("finish_rate", "progress", "deaths_per_episode", "lambda", "chain_finish")
NAMES = {0: "矿洞", 1: "冰雪", 2: "海", 3: "幽灵", 4: "熔岩", 5: "史莱姆", 6: "日落", 8: "奖励", 9: "蘑菇"}
window = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000

old, new, cur, lvl, in_new, fps = [], [], {}, None, False, None
with open(LOG, encoding="utf-8", errors="ignore") as f:
    for line in f:
        if MARK in line:
            in_new, cur, lvl = True, {}, None
            continue
        m = re.match(r"\|\s+level_(\d)/", line)
        if m:
            lvl = int(m.group(1))
            cur.setdefault(lvl, {})
            continue
        m = re.match(r"\|\s+(" + "|".join(KEYS) + r")\s+\|\s+([-\d.e]+)", line)
        if m and lvl is not None:
            cur[lvl][m.group(1)] = float(m.group(2))
            continue
        m = re.match(r"\|\s+fps\s+\|\s+(\d+)", line)
        if m:
            fps = int(m.group(1))
        m = re.match(r"\|\s+total_timesteps\s+\|\s+(\d+)", line)
        if m:
            (new if in_new else old).append((int(m.group(1)), cur))
            cur, lvl = {}, None


def avg(rows, lo, hi):
    acc = defaultdict(lambda: defaultdict(list))
    for s, d in rows:
        if lo <= s <= hi:
            for L, kv in d.items():
                for k, v in kv.items():
                    acc[L][k].append(v)
    return {L: {k: sum(v) / len(v) for k, v in kv.items()} for L, kv in acc.items()}


base = avg(old, 53_250_000, 56_300_000)
if not new:
    sys.exit("新一轮还没有日志")
s0, s1 = new[0][0], new[-1][0]
first = avg(new, s0, s0 + window)
last = avg(new, max(s0, s1 - window), s1)
print(f"最新 {s1 / 1e6:.2f}M 步（这一轮已练 {(s1 - 56_250_000) / 1e6:.2f}M 步），fps {fps}")
ck = sorted(os.listdir(RUN), key=lambda n: int(re.sub(r"\D", "", n) or 0))[-1]
age = (time.time() - os.path.getmtime(os.path.join(RUN, ck))) / 60
print(f"最新存档 {ck}（{age:.0f} 分钟前）")
print(f"\n通关率/λ 都只算从关卡开头开始的局；“一整关 λ”= 接着练也算上的总死亡 ÷ 总进度")
print(f"{'关':<8}{'通关率 重启前→最近':<20}{'λ(旧算法) 重启前→最近':<24}{'一整关λ 开始→最近':<20}{'接着练到终点 开始→最近'}")
for L in sorted(set(base) | set(last)):
    b, f0, la = base.get(L, {}), first.get(L, {}), last.get(L, {})

    def lam_old(d):
        return d["deaths_per_episode"] / max(d["progress"], 1e-3) if "progress" in d else float("nan")

    def g(d, k, pct=False):
        if k not in d:
            return "  -  "
        return f"{d[k]:.0%}" if pct else f"{d[k]:.1f}"

    print(f"{L} {NAMES.get(L, ''):<6}{g(b, 'finish_rate', True):>5} → {g(la, 'finish_rate', True):<11}"
          f"{lam_old(b):>6.1f} → {lam_old(la):<15.1f}{g(f0, 'lambda'):>5} → {g(la, 'lambda'):<12}"
          f"{g(f0, 'chain_finish', True):>5} → {g(la, 'chain_finish', True)}")
