"""反事实诊断（counterfactual）：AI 在某个坑死了以后，回到同一个检查点，把同样的按键重放到起跳前，
再穷举“什么时候起跳、按住多久”，回答四个问题：

  1. 有解吗？          这个坑有没有能跳过去的按法（每步 3 帧，和训练时一样）？
  2. AI 自己碰得到吗？  从同一个起点，让 AI 按概率选动作（和训练时一样）试 N 次，过去了几次？
  3. 解的概率有多大？   能跳过去的那些按法，AI 给它们的概率加起来是多少？
  4. 评价网络（critic）看得出危险吗？起跳以后、还没死之前，失败的跳法和成功的跳法 V 值差多少？
  另外：3 帧一步找不到解的坑，再用 1 帧一步搜一遍（看是不是“按键太粗”）。

为什么能这样做：死了从检查点复活时，检查点之后已经生成的轨道不会变，小车的物理也没有随机成分，
所以“同样的按键 → 同样的轨迹”。每个坑先验证一遍这一点（重放原来的按键，必须在同一步死掉）。
注意：复活后已经吃掉的金币不会回来，所以重放时 AI 看到的金币会少几个（对判断影响很小）。

需要 mod 0.3.0（有 die 命令）。训练最好停着（不停也能跑，只是互相抢速度）。

    python counterfactual.py --model runs/ppo_v2/ppo_56250000_steps.zip --level 6 --cases 12
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from jkrl.client import JunimoKartClient
from jkrl.features import TILE, encode


class AnchorLost(Exception):
    """检查点变了（跑过了下一个检查点），没法再回到原来的起点。"""


class Lab:
    def __init__(self, client: JunimoKartClient, model: PPO, rng: np.random.Generator):
        self.c = client
        self.pol = model.policy
        self.rng = rng
        self.anchor_x = None      # 复活点（检查点）的 x
        self.anchor_cp = None     # 当时的 checkpoint_x

    # ---- 网络
    def pv(self, raw: dict, last: int):
        """返回 (按跳跃键的概率, 评价网络的 V 值)。"""
        r = dict(raw)
        r["last_action"] = last
        x = torch.as_tensor(encode(r)).unsqueeze(0)
        with torch.no_grad():
            p = self.pol.get_distribution(x).distribution.probs[0, 1].item()
            v = self.pol.predict_values(x)[0, 0].item()
        return p, v

    # ---- 回到起点 / 执行
    def set_anchor(self, o: dict):
        self.anchor_x, self.anchor_cp = o["x"], o["checkpoint_x"]

    def to_anchor(self) -> dict:
        o = self.c.die()
        if abs(o["x"] - self.anchor_x) > 1e-3 or o["checkpoint_x"] != self.anchor_cp:
            raise AnchorLost()
        return o

    def execute(self, actions):
        """从起点重放一串按键（每步 3 帧），返回途中的观测（traj[t] = 第 t 个动作之前的状态）。"""
        o = self.to_anchor()
        traj, last = [o], 0
        for a in actions:
            o = self.c.step(a, 3)
            last = a
            o["last_action"] = last
            traj.append(o)
            if o["died"]:
                break
        return traj

    def run(self, prefix, script=(), frames=3, policy="det", max_after=60, x_goal=1e9, record=False,
            expect=None, retries=3):
        """起点 → 重放 prefix → 执行 script（每步 frames 帧）→ 交给 AI（det=取概率大的，sto=按概率）。
        成功 = 不死并且走到 x_goal。
        expect = 重放完 prefix 后应该在的 (x, y)。对不上（会动的障碍节奏不一样，路上被撞死了）
        就重试；重试几次都不行，返回 ok=None（这一次不算数）。"""
        for _ in range(retries):
            o = self.to_anchor()
            last, bad = 0, False
            for a in prefix:
                o = self.c.step(a, 3)
                last = a
                if o["died"]:
                    bad = True
                    break
            if not bad and expect is not None and (abs(o["x"] - expect[0]) > 1e-3 or abs(o["y"] - expect[1]) > 1e-3):
                bad = True
            if not bad:
                break
        else:
            return dict(ok=None, invalid=True, logp=-1e9, v=[], g=[], p=[], acts=[], x=None)
        logp, vs, gs, ps, acts = 0.0, [], [], [], []
        x_alive = o["x"]
        plan = [(a, frames, True) for a in script] + [(None, 3, False)] * max_after
        for a, f, scripted in plan:
            p, v = self.pv(o, last)
            if a is None:
                a = int(p > 0.5) if policy == "det" else int(self.rng.random() < p)
            if scripted and f == 3:
                logp += math.log(max(p if a else 1.0 - p, 1e-12))
            ps.append(round(p, 4))
            acts.append(a)
            if record:
                vs.append(round(v, 3))
                gs.append(int(o["grounded"]))
            o = self.c.step(a, f)
            last = a
            res = dict(x=x_alive, logp=logp, v=vs, g=gs, p=ps, acts=acts)
            if o["died"]:
                return dict(res, ok=False)
            x_alive = o["x"]
            res["x"] = x_alive
            if o["checkpoint_x"] != self.anchor_cp:
                return dict(res, ok=True, lost=True)
            if o["finished"] or o["x"] >= x_goal:
                return dict(res, ok=True)
        return dict(ok=True, timeout=True, x=x_alive, logp=logp, v=vs, g=gs, p=ps, acts=acts)

    # ---- 分析一个死亡现场
    def analyze(self, actions, traj, args, fine_left):
        T = len(actions)                      # 最后一个动作之后死了
        case = dict(T=T, anchor_x=self.anchor_x)

        # 1. 找最后一次离开地面的位置 j，以及它所在那段地面的起点 L0
        g = [bool(r["grounded"]) for r in traj[:T]]
        if g[T - 1]:
            j, kind = T - 1, "地上撞死"
        else:
            offs = [t for t in range(T - 1) if g[t] and not g[t + 1]]
            j = offs[-1] if offs else 0
            kind = "起跳后掉坑" if (j + 1 < T and traj[j + 1].get("jumping")) else "没起跳就掉下去"
        L0 = j
        while L0 > 0 and g[L0 - 1]:
            L0 -= 1
        k0, t = 0, j
        while t < T and actions[t] == 1:
            k0 += 1
            t += 1
        dmin = max(0, (j - L0) - args.window)
        dmax = (j - L0) + 3
        base = L0 + dmin                       # 从这一步开始换按法（之前的按键和原来一样）
        x_max = max(r["x"] for r in traj[:T])
        x_goal = x_max + 2 * TILE              # 成功 = 比原来死的地方再往前走 2 格还活着
        case.update(kind=kind, takeoff=j - base, hold=k0, base=base, x_death=round(x_max, 1),
                    speed=round(float(traj[base]["vx"]), 1), level=int(traj[0]["theme"]))

        # 2. 验证可重放：同样的按键，到换按法的那一步（base）之前必须和原来一模一样；
        #    之后也一样、并且在同一步死掉，记为 det_full（有会动的障碍时，后半段可能不一样）
        case["deterministic"] = False
        for attempt in range(3):
            o = self.to_anchor()
            first_diff = None                      # 第一次和原来不一样的是第几步之后
            for t, a in enumerate(actions):
                o = self.c.step(a, 3)
                if t < T - 1:
                    if o["died"] or abs(o["x"] - traj[t + 1]["x"]) > 1e-3 or abs(o["y"] - traj[t + 1]["y"]) > 1e-3:
                        first_diff = t + 1
                        break
                elif not o["died"]:
                    first_diff = T
            if first_diff is None or first_diff > base:
                case["deterministic"] = True       # 到 base 为止能重放
                case["det_full"] = first_diff is None
                break
        if not case["deterministic"]:
            return case
        expect = (traj[base]["x"], traj[base]["y"])
        # AI 在原来那条路上每一步按跳的概率、V 值
        case["orig_p"] = [round(self.pv(traj[t], actions[t - 1] if t > 0 else 0)[0], 3) for t in range(base, T)]
        case["orig_v"] = [round(self.pv(traj[t], actions[t - 1] if t > 0 else 0)[1], 2) for t in range(base, T)]

        # 3. 穷举：先等 d 步，再按住 k 步，然后松开；之后交给 AI（取概率大的动作）
        pre = actions[:base]
        grid = []
        for d in range(0, dmax - dmin + 1):
            for k in range(1, args.max_hold + 1):
                r = self.run(pre, [0] * d + [1] * k + [0], 3, "det", 60, x_goal, record=True, expect=expect)
                grid.append(dict(d=d, k=k, ok=r["ok"], v=r["v"][:d + k + 12], g=r["g"][:d + k + 12]))
                if r.get("lost"):
                    raise AnchorLost()
        valid = [c for c in grid if c["ok"] is not None]
        ok = [c for c in valid if c["ok"]]
        case["grid"] = grid
        case["n_grid"] = len(valid)
        case["n_ok"] = len(ok)
        # AI 选中某个按法的概率：用同一套状态算（一棵“动作树”），保证所有按法加起来不超过 100%
        #   P(d, k) = 前 d 步都不按 × 接下来 k 步都按 × 第 k+1 步松开
        D, K = dmax - dmin, args.max_hold
        p0 = self.run(pre, [0] * (D + 1), 3, "det", 0, expect=expect)["p"]          # 一直不按：每一步按的概率
        pk = [self.run(pre, [0] * d + [1] * (K + 1), 3, "det", 0, expect=expect)["p"][d:] for d in range(D + 1)]
        mass, mass_grid = 0.0, 0.0
        for cell in grid:
            d, k = cell["d"], cell["k"]
            if len(p0) < d or len(pk[d]) < k + 1:
                cell["prob"] = None
                continue
            # 第 d 步“按下”的概率用 p0[d]（和“不按”同一个状态），之后按住/松开用 pk[d]；这样整棵树的和严格 ≤ 1
            if len(p0) <= d:
                cell["prob"] = None
                continue
            pr = math.prod(1 - q for q in p0[:d]) * p0[d] * math.prod(pk[d][1:k]) * (1 - pk[d][k])
            cell["prob"] = round(pr, 6)
            mass_grid += pr
            if cell["ok"]:
                mass += pr
        case["mass_ok"] = mass
        case["mass_grid"] = mass_grid       # 这张表里的按法一共占 AI 多少概率（其余是连点等其它按法）

        # 3. AI 自己试：同一起点，按概率选动作
        wins, n_try, tries_log = 0, 0, []
        for _ in range(args.tries):
            r = self.run(pre, (), 3, "sto", D + K + 60, x_goal, expect=expect)
            if r.get("lost"):
                raise AnchorLost()
            if r["ok"] is None:
                continue
            n_try += 1
            wins += int(r["ok"])
            tries_log.append(dict(ok=bool(r["ok"]), acts=r["acts"][:D + K + 6]))
        case["tries"] = n_try
        case["wins"] = wins
        case["tries_log"] = tries_log
        # 同一起点，AI 每步都取概率大的那个动作（不抽签）：过得去吗？
        r = self.run(pre, (), 3, "det", D + K + 60, x_goal, expect=expect)
        if r.get("lost"):
            raise AnchorLost()
        case["det_ok"] = r["ok"]
        case["det_acts"] = r["acts"][:D + K + 6]
        case["det_p"] = r["p"][:D + K + 6]

        # 4. 3 帧一步找不到解：改成 1 帧一步再搜（起跳时间在原来附近 ±9 帧，按住 1~30 帧；跳跃最多 0.5 秒 = 30 帧）
        if valid and not ok and fine_left > 0:
            fine_ok, n = 0, 0
            center = 3 * (j - base)
            for df in range(max(0, center - 9), center + 10):
                for kf in range(1, 31):
                    r = self.run(pre, [0] * df + [1] * kf + [0], 1, "det", 60, x_goal, expect=expect)
                    if r.get("lost"):
                        raise AnchorLost()
                    if r["ok"] is None:
                        continue
                    n += 1
                    fine_ok += int(r["ok"])
                    if fine_ok:
                        break            # 只要知道“有没有解”，找到一个就停
                if fine_ok:
                    break
            case["fine_n"] = n
            case["fine_ok"] = fine_ok
        return case


def summarize(cases, level):
    det = [c for c in cases if c.get("deterministic") and c.get("n_grid")]
    lines = [f"===== 关 {level}：分析了 {len(cases)} 个死亡现场，其中 {len(det)} 个可以精确重放"]
    if not det:
        return "\n".join(lines)
    kinds = {}
    for c in det:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    lines.append("  死法：" + "  ".join(f"{k} {v}" for k, v in kinds.items()))
    solv = [c for c in det if c["n_ok"] > 0]
    lines.append(f"  1. 有解（单次按住、每步 3 帧就能跳过去）：{len(solv)}/{len(det)}；"
                 f"单次按住不行、但 AI 自己（连点）过去过的：{sum(c['n_ok'] == 0 and c['wins'] > 0 for c in det)}")
    if solv:
        rate = [c["wins"] / max(1, c["tries"]) for c in solv]
        lines.append(f"  2. 有解的坑里，AI 自己试的成功率：平均 {np.mean(rate):.0%}，"
                     f"中位数 {np.median(rate):.0%}，一次都没成功的 {sum(r == 0 for r in rate)}/{len(solv)}")
        lines.append(f"     不抽签（每步取概率大的动作）能过的：{sum(bool(c['det_ok']) for c in solv)}/{len(solv)}")
        lines.append(f"  3. 能过的按法占全部按法：平均 {np.mean([c['n_ok'] / c['n_grid'] for c in solv]):.0%}；"
                     f"AI 给能过的按法的概率合计：中位数 {np.median([c['mass_ok'] for c in solv]):.1%}")
        # 原来的按法和能过的按法比：按短了还是按长了、早了还是晚了
        short = long_ = early = late = 0
        for c in solv:
            ks = [g["k"] for g in c["grid"] if g["ok"]]
            ds = [g["d"] for g in c["grid"] if g["ok"]]
            if c["hold"] and c["hold"] < min(ks):
                short += 1
            if c["hold"] and c["hold"] > max(ks):
                long_ += 1
            if c["takeoff"] < min(ds):
                early += 1
            if c["takeoff"] > max(ds):
                late += 1
        lines.append(f"     原来的按法：按得太短 {short}，太长 {long_}，起跳太早 {early}，太晚 {late}（其余是组合不对）")
        # 评价网络：起跳后 3~6 步（还没死），成功和失败的跳法 V 值差多少
        diffs = []
        for c in solv:
            vo, vf = [], []
            for g in c["grid"]:
                idx = [g["d"] + 3 + i for i in range(4) if g["d"] + 3 + i < len(g["v"])]
                if idx:
                    (vo if g["ok"] else vf).append(np.mean([g["v"][i] for i in idx]))
            if vo and vf:
                diffs.append(np.mean(vo) - np.mean(vf))
        if diffs:
            lines.append(f"  4. 起跳后 3~6 步，V(能过) − V(会死)：平均 {np.mean(diffs):+.2f}"
                         f"（掉一条命扣 5 分；差值接近 0 = 评价网络看不出这一跳会死）")
    uns = [c for c in det if c["n_ok"] == 0]
    fine = [c for c in uns if "fine_ok" in c]
    if fine:
        lines.append(f"  5. 3 帧无解的坑里，改成 1 帧一步：{sum(c['fine_ok'] > 0 for c in fine)}/{len(fine)} 个找到了解")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--cases", type=int, default=12, help="分析几个死亡现场")
    ap.add_argument("--tries", type=int, default=30, help="同一起点让 AI 按概率试几次")
    ap.add_argument("--window", type=int, default=10, help="起跳时间最多往前提几步")
    ap.add_argument("--max-hold", type=int, default=12, help="按住最多试几步")
    ap.add_argument("--fine-cases", type=int, default=3, help="3 帧无解时用 1 帧一步再搜几个现场")
    ap.add_argument("--minutes", type=float, default=50)
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/counterfactual")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"level{args.level}.jsonl")
    model = PPO.load(args.model, device="cpu")
    rng = np.random.default_rng(args.seed + args.level)
    c = JunimoKartClient(port=args.port)
    c.connect()
    lab = Lab(c, model, rng)
    deadline = time.time() + args.minutes * 60
    cases, analyzed, fine_left = [], [], args.fine_cases

    def new_level():
        # 无限命：随便死，永远回检查点；冻结金币：重放时世界保持一样（金币数也不变）
        o = c.reset(level=args.level, fast=True, refill=True, freeze_pickups=True)
        lab.anchor_x = lab.anchor_cp = None
        return o

    o = new_level()
    actions, traj, last, stuck = [], [o], 0, 0
    while len(cases) < args.cases and time.time() < deadline:
        p, _ = lab.pv(o, last)
        a = int(rng.random() < p)          # 和训练时一样按概率选动作
        o2 = c.step(a, 3)
        if o2["finished"]:
            o = new_level()
            actions, traj, last = [], [o], 0
            continue
        if not o2["died"]:
            actions.append(a)
            traj.append(o2)
            o, last = o2, a
            continue

        # ---- 死了
        replayable = lab.anchor_x is not None and traj[-1]["checkpoint_x"] == lab.anchor_cp
        passed = False
        if replayable:
            xm = max(r["x"] for r in traj)
            if any(cp == lab.anchor_cp and abs(xm - x) < 2 * TILE for cp, x in analyzed):
                stuck += 1
            else:
                analyzed.append((lab.anchor_cp, xm))
                t0 = time.time()
                try:
                    case = lab.analyze(actions + [a], traj, args, fine_left)
                except AnchorLost:
                    case = None
                if case is not None:
                    stuck = 0
                    case["seconds"] = round(time.time() - t0)
                    if "fine_n" in case:
                        fine_left -= 1
                    cases.append(case)
                    with open(out_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(case, ensure_ascii=False) + "\n")
                    msg = (f"现场 {len(cases)}：{case.get('kind', '不可重放')}"
                           + (f"，有解 {case['n_ok']}/{case['n_grid']}，AI 试 {case['tries']} 次过了 {case['wins']} 次，"
                              f"能过按法的概率合计 {case['mass_ok']:.1%}" if case.get("deterministic") else "")
                           + (f"，1 帧一步：{case['fine_ok']}/{case['fine_n']}" if "fine_n" in case else "")
                           + f"（{case['seconds']} 秒）")
                    print(msg, flush=True)
                    # 有解：用能过的按法里 AI 最可能选的那个跳过去，接着往后找下一个坑
                    ok = [g for g in case.get("grid", []) if g["ok"]]
                    if ok:
                        best = max(ok, key=lambda g: g.get("prob") or 0.0)
                        seq = actions[:case["base"]] + [0] * best["d"] + [1] * best["k"] + [0]
                        try:
                            tr = lab.execute(seq)
                            if not tr[-1]["died"]:
                                actions, traj = seq, tr
                                o, last = tr[-1], seq[-1]
                                passed = True
                        except AnchorLost:
                            pass
        if passed:
            continue
        if stuck > 6:
            o = new_level()
            actions, traj, last, stuck = [], [o], 0, 0
            continue
        o = c.die()                       # 复活到检查点：这里就是新的起点
        lab.set_anchor(o)
        actions, traj, last = [], [o], 0

    c.close()
    s = summarize(cases, args.level)
    print(s, flush=True)
    with open(os.path.join(args.out, f"level{args.level}_summary.txt"), "w", encoding="utf-8") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
