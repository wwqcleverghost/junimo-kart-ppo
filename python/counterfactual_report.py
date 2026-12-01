"""汇总 counterfactual.py 的结果：每个死亡现场归到一类，再按关卡对比。

    python counterfactual_report.py                 # 读 runs/counterfactual/level*.jsonl

分类（只看能精确重放的现场）：
  A 运气不好   ：AI 在同一起点按自己的概率试 N 次（counterfactual.py 的 --tries），成功 ≥ 70%
                                                        → 它会跳，只是抽签偶尔抽坏（随机策略的噪声）
  B 一半一半   ：成功 30%~70%                          → 它没把握，这个坑对它来说是“抛硬币”
  C 系统性失败 ：有解，但成功 < 30%                     → 它学会了一个错误的按法（不是找不到解）
  D 这里无解   ：单次按住、AI 自己、1 帧一步都过不去      → 问题在更早的决定（这段地面之前就注定了）
"""
import glob
import json
import os

import numpy as np


def presses(acts):
    """一串动作里有几次“按下”（0→1 的次数）。"""
    n, prev = 0, 0
    for a in acts:
        if a == 1 and prev == 0:
            n += 1
        prev = a
    return n


def solvable(c):
    """有解：单次按住的跳法能过，或者 AI 自己（连点等）过去过，或者 1 帧一步能过。"""
    return c["n_ok"] > 0 or c["wins"] > 0 or bool(c.get("det_ok")) or c.get("fine_ok", 0) > 0


def classify(c):
    if not solvable(c):
        return "D"
    r = c["wins"] / max(1, c["tries"])
    return "A" if r >= 0.7 else ("B" if r >= 0.3 else "C")


def main(folder="runs/counterfactual"):
    names = {"A": "运气不好", "B": "一半一半", "C": "系统性失败", "D": "这里无解"}
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "level*.jsonl"))):
        cases = [json.loads(l) for l in open(path, encoding="utf-8")]
        det = [c for c in cases if c.get("deterministic") and c.get("n_grid")]
        if not det:
            continue
        lvl = det[0]["level"]
        cls = [classify(c) for c in det]
        rate = [c["wins"] / max(1, c["tries"]) for c in det]
        solv = [c for c in det if c["n_ok"] > 0]
        print(f"\n===== 关 {lvl}：{len(det)}/{len(cases)} 个现场可精确重放")
        print("  分类：" + "  ".join(f"{k}{names[k]} {cls.count(k)}" for k in "ABCD"))
        tries = sorted({c["tries"] for c in det})
        t_txt = str(tries[0]) if len(tries) == 1 else f"{tries[0]}~{tries[-1]}"
        print(f"  同一起点 AI 按自己的概率试 {t_txt} 次的成功率：平均 {np.mean(rate):.0%}  "
              f"（每个现场：{' '.join(f'{r:.0%}' for r in rate)}）")
        print(f"  不抽签（取概率大的动作）能过：{sum(bool(c['det_ok']) for c in det)}/{len(det)}")
        if solv:
            dens = [c["n_ok"] / c["n_grid"] for c in solv]
            print(f"  有解的现场里，“等 d 步再按住 k 步”这张表能过的格子占：平均 {np.mean(dens):.0%}")
            print(f"  AI 的概率落在这张表里的比例（其余是多次连点之类）：中位数 "
                  f"{np.median([c['mass_grid'] for c in solv]):.0%}；落在“能过的格子”里：中位数 "
                  f"{np.median([c['mass_ok'] for c in solv]):.0%}")
        # 按法模式：失败的尝试是不是连点更多
        ok_p, bad_p = [], []
        for c in det:
            for t in c.get("tries_log", []):
                (ok_p if t["ok"] else bad_p).append(presses(t["acts"]))
        if ok_p and bad_p:
            print(f"  起跳窗口里按下的次数：成功的尝试平均 {np.mean(ok_p):.1f} 次，失败的平均 {np.mean(bad_p):.1f} 次")
        # 评价网络：起跳后 3~6 步，能过 vs 会死 的 V 值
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
            print(f"  评价网络：起跳后 3~6 步（还没死），V(能过) − V(会死) 平均 {np.mean(diffs):+.2f}"
                  f"（掉一条命 −5；接近 0 = 看不出要死）")
        fine = [c for c in det if "fine_ok" in c]
        if fine:
            print(f"  无解现场改用 1 帧一步：{sum(c['fine_ok'] > 0 for c in fine)}/{len(fine)} 个找到了解"
                  "（" + ", ".join(f"{c['fine_ok']}/{c['fine_n']}" for c in fine) + "）")
        rows.append((lvl, len(det), cls, np.mean(rate)))
    if rows:
        print("\n===== 汇总")
        for lvl, n, cls, r in rows:
            print(f"  关 {lvl}: {n} 个现场  A{cls.count('A')} B{cls.count('B')} C{cls.count('C')} D{cls.count('D')}  "
                  f"同一起点平均成功率 {r:.0%}")


if __name__ == "__main__":
    main()
