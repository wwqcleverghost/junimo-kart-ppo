"""画图：每关“打完整关平均要死几次”（λ）随训练的变化，以及 λ 和通关率的关系。

    python plot_death_rate.py            # 读 runs/train_night.log，输出 runs/death_rate.png

两种 λ：
  旧算法 λ ≈ 平均死亡次数 ÷ 平均走到的进度。只用从关卡开头开始的局，和正式规则一样，所以整个训练前后可以直接比。
  一整关 λ = 总死亡次数 ÷ 总进度，把“接着练”的部分也算上（56.25M 开始的无限命训练才有）。
    难关后半段以前几乎走不到，旧算法看不到那里的死亡；一整关 λ 能看到。卡住时连死十几次也会把它推高。
通关 = 4 条命里最多死 3 次。如果死亡在整关里随机、互不相关地发生，死亡次数近似服从泊松分布，
    通关率 ≈ P(死亡次数 ≤ 3) = e^(−λ) × (1 + λ + λ²/2 + λ³/6)
（没算金币加的命，所以实际通关率会比这个略高）
"""
import math
import re
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont

LOG = "runs/train_night.log"
OUT = "runs/death_rate.png"
RETRY_MARK = "继续训练： runs\\ppo_v2_retry"    # 日志里从这一行开始是“接着练”（无限命）这一轮
RETRY_STEP = 56.25                               # 百万步
V2_STEP = 41.85
LEVELS = [(1, "冰雪"), (3, "幽灵"), (6, "日落"), (9, "蘑菇")]
# 参考调色板的前 4 个分类色（按固定顺序，浅色模式）
COLORS = {1: "#2a78d6", 3: "#eb6834", 6: "#1baf7a", 9: "#eda100"}
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
S = 2   # 先画 2 倍大再缩小，线条更平滑
BASE_KEYS = ("deaths_per_episode", "finish_rate", "progress")
KEYS = BASE_KEYS + ("lambda",)


def finish_prob(lam):
    return math.exp(-lam) * (1 + lam + lam ** 2 / 2 + lam ** 3 / 6)


def parse():
    """日志里每次更新的各关数字：[(第几轮 0=重启前 1=接着练, 步数, 关, {指标: 值})]"""
    rows, cur, lvl, run = [], {}, None, 0
    with open(LOG, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if RETRY_MARK in line:
                run, cur, lvl = 1, {}, None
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
            m = re.match(r"\|\s+total_timesteps\s+\|\s+(\d+)", line)
            if m:
                s = int(m.group(1))
                for L, d in cur.items():
                    if all(k in d for k in BASE_KEYS):
                        rows.append((run, s, L, d))
                cur, lvl = {}, None
    return rows


def window(rows, run, lo, hi, L):
    """某一轮、某段步数里的平均：(旧算法 λ, 通关率, 一整关 λ 或 None)"""
    v = [d for r, s, l, d in rows if r == run and l == L and lo <= s <= hi]
    dd = sum(x["deaths_per_episode"] for x in v) / len(v)
    p = sum(x["progress"] for x in v) / len(v)
    fr = sum(x["finish_rate"] for x in v) / len(v)
    lam = [x["lambda"] for x in v if "lambda" in x]
    return dd / max(p, 1e-3), fr, (sum(lam) / len(lam) if lam else None)


def bucketize(rows, bucket=3_000_000):
    """每 bucket 步取一次平均；重启前后分开分桶。返回 {关: [(百万步, 旧算法λ, 通关率, 一整关λ 或 None)]}"""
    acc = defaultdict(lambda: defaultdict(list))
    for run, s, L, d in rows:
        if s < 6_000_000:
            continue
        start = 0 if run == 0 else int(RETRY_STEP * 1e6)
        acc[L][(run, (s - start) // bucket)].append((s, d))
    series = {}
    for L, b in acc.items():
        pts = []
        full_n = sorted(len(v) for v in b.values())[len(b) // 2]     # 一个完整桶大概有多少次更新
        last_key = {run: max(k for k in b if k[0] == run) for run in {k[0] for k in b}}
        for key in sorted(b):
            v = b[key]
            if key == last_key[key[0]] and len(v) < full_n / 2:
                continue      # 每一轮最后一个桶还没装满（比如只有 1M 步），噪声大，先不画

            mid = sum(s for s, _ in v) / len(v) / 1e6
            dd = sum(x["deaths_per_episode"] for _, x in v) / len(v)
            p = sum(x["progress"] for _, x in v) / len(v)
            fr = sum(x["finish_rate"] for _, x in v) / len(v)
            lam = [x["lambda"] for _, x in v if "lambda" in x]
            full = sum(lam) / len(lam) if (lam and key[0] == 1) else None
            pts.append((mid, dd / max(p, 1e-3), fr, full))
        series[L] = pts
    return series


def font(size, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc", size * S)


def dashed(dr, p0, p1, color, width, dash=10, gap=8):
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    n = int(length // ((dash + gap) * S)) + 1
    for i in range(n):
        a = i * (dash + gap) * S / length
        b = min(1.0, a + dash * S / length)
        dr.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)],
                fill=color, width=width)


def dot(dr, x, y, color, r=6, hollow=False):
    r *= S
    dr.ellipse([x - r - 2 * S, y - r - 2 * S, x + r + 2 * S, y + r + 2 * S], fill=SURFACE)   # 2px 底色描边
    if hollow:
        dr.ellipse([x - r, y - r, x + r, y + r], fill=SURFACE, outline=color, width=2 * S)
    else:
        dr.ellipse([x - r, y - r, x + r, y + r], fill=color)


def panel(dr, box, xr, yr, xticks, yticks, xfmt, yfmt, title, subtitle, xlabel):
    x0, y0, x1, y1 = [v * S for v in box]
    dr.text((x0, y0 - 86 * S), title, font=font(22, True), fill=INK)
    dr.text((x0, y0 - 52 * S), subtitle, font=font(14), fill=INK2)

    def X(v):
        return x0 + (v - xr[0]) / (xr[1] - xr[0]) * (x1 - x0)

    def Y(v):
        return y1 - (v - yr[0]) / (yr[1] - yr[0]) * (y1 - y0)

    for t in yticks:
        dr.line([(x0, Y(t)), (x1, Y(t))], fill=GRID, width=1 * S)
        txt = yfmt(t)
        w = dr.textlength(txt, font=font(13))
        dr.text((x0 - w - 10 * S, Y(t) - 10 * S), txt, font=font(13), fill=MUTED)
    for t in xticks:
        txt = xfmt(t)
        w = dr.textlength(txt, font=font(13))
        dr.text((X(t) - w / 2, y1 + 8 * S), txt, font=font(13), fill=MUTED)
    dr.line([(x0, y1), (x1, y1)], fill=MUTED, width=1 * S)
    w = dr.textlength(xlabel, font=font(13))
    dr.text(((x0 + x1) / 2 - w / 2, y1 + 32 * S), xlabel, font=font(13), fill=INK2)
    return X, Y


def end_labels(dr, ends, x):
    """线尾直接标注：文字用正文色，旁边的色点表示是哪条线；上下错开避免重叠"""
    ends.sort()
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < 30 * S:
            ends[i][0] = ends[i - 1][0] + 30 * S
    for ly, L, text in ends:
        dot(dr, x + 6 * S, ly, COLORS[L], r=5)
        dr.text((x + 18 * S, ly - 12 * S), text, font=font(14, True), fill=INK)


def vline(dr, X, Y, at, top, text, left=False):
    dashed(dr, (X(at), Y(top)), (X(at), Y(0)), MUTED, 2 * S, dash=6, gap=6)
    w = dr.textlength(text, font=font(12))
    tx = X(at) - w - 6 * S if left else X(at) + 6 * S
    dr.text((tx, Y(top) - 2 * S), text, font=font(12), fill=INK2)


def main():
    rows = parse()
    series = bucketize(rows)
    last = max(s for _, s, _, _ in rows) / 1e6
    xmax = last + 3
    W, H = 1200, 1790
    img = Image.new("RGB", (W * S, H * S), SURFACE)
    dr = ImageDraw.Draw(img)

    # ---------------- 图 1：旧算法 λ，整个训练
    X, Y = panel(dr, (90, 130, 1010, 560), (0, xmax), (0, 28), range(0, int(xmax), 20), range(0, 26, 5),
                 lambda t: f"{t}", lambda t: f"{t}",
                 "旧算法 λ：打完一整关平均要死几次（只看从关卡开头开始的局）",
                 f"λ ≈ 平均死亡次数 ÷ 平均走到的进度；每 3M 步取一次平均；{RETRY_STEP}M 起改成“Game Over 后从检查点接着练”",
                 "训练步数（百万步）")
    dashed(dr, (X(0), Y(3.67)), (X(xmax), Y(3.67)), MUTED, 2 * S)     # 说明放在图例里，免得和线尾重叠
    vline(dr, X, Y, V2_STEP, 28, "v2：加跳跃状态", left=True)
    vline(dr, X, Y, RETRY_STEP, 28, "开始接着练（无限命）")
    ends = []
    for L, name in LEVELS:
        pts = [(X(s), Y(min(lam, 28))) for s, lam, _, _ in series[L]]
        dr.line(pts, fill=COLORS[L], width=3 * S, joint="curve")
        dot(dr, *pts[-1], COLORS[L])
        ends.append([pts[-1][1], L, f"{name} {series[L][-1][1]:.1f}"])
    end_labels(dr, ends, X(xmax) + 8 * S)
    # 图例（≥2 条线都要有图例）：起点 → 重启前 → 现在
    lx, ly = 100 * S, 618 * S + 46 * S
    for L, name in LEVELS:
        b = window(rows, 0, 53_250_000, 56_300_000, L)[0]
        dr.line([(lx, ly), (lx + 26 * S, ly)], fill=COLORS[L], width=3 * S)
        t = f"关 {L} {name}（{series[L][0][1]:.0f} → 重启前 {b:.1f} → 现在 {series[L][-1][1]:.1f}）"
        dr.text((lx + 34 * S, ly - 11 * S), t, font=font(13), fill=INK2)
        lx += dr.textlength(t, font=font(13)) + 46 * S
        if lx > 700 * S:
            lx, ly = 100 * S, ly + 26 * S
    dashed(dr, (lx, ly), (lx + 26 * S, ly), MUTED, 2 * S, dash=6, gap=4)
    dr.text((lx + 34 * S, ly - 11 * S), "虚线 λ = 3.7：通关率 50%", font=font(13), fill=INK2)

    # ---------------- 图 2：一整关 λ，只有接着练这一轮
    x2 = (RETRY_STEP - 1, xmax)
    X2, Y2 = panel(dr, (90, 820, 1010, 1160), x2, (0, 28), range(60, int(xmax), 20), range(0, 26, 5),
                   lambda t: f"{t}", lambda t: f"{t}",
                   f"一整关 λ：把接着练的部分也算上（{RETRY_STEP}M 之后才有）",
                   "总死亡次数 ÷ 总进度；难关后半段以前几乎走不到，这里也算进去；卡住时连死十几次会把它推高",
                   "训练步数（百万步）")
    ends = []
    for L, name in LEVELS:
        pts = [(X2(s), Y2(min(full, 28))) for s, _, _, full in series[L] if full is not None]
        if len(pts) < 2:
            continue
        dr.line(pts, fill=COLORS[L], width=3 * S, joint="curve")
        dot(dr, *pts[-1], COLORS[L])
        first = next(full for _, _, _, full in series[L] if full is not None)
        ends.append([pts[-1][1], L, f"{name} {first:.1f} → {series[L][-1][3]:.1f}"])
    end_labels(dr, ends, X2(xmax) + 8 * S)

    # ---------------- 图 3：λ → 通关率；空心 = 重启前，实心 = 最近 6M 步
    X3, Y3 = panel(dr, (90, 1320, 1010, 1720), (0, 14), (0, 1), range(0, 15, 2), [0, .25, .5, .75, 1],
                   lambda t: f"{t}", lambda t: f"{t:.0%}",
                   "λ 和通关率：4 条命 = 最多死 3 次",
                   "通关率 ≈ e^(−λ)·(1 + λ + λ²/2 + λ³/6)（泊松分布）；空心 = 重启前（53.25M~56.25M），实心 = 最近 6M 步",
                   "打完一整关平均要死几次（旧算法 λ）")
    curve = [(X3(l / 20), Y3(finish_prob(l / 20))) for l in range(0, 281)]
    dr.line(curve, fill=INK2, width=3 * S, joint="curve")
    lo_now = int((last - 6) * 1e6)
    marks = []
    for L, name in LEVELS:
        lb, fb, _ = window(rows, 0, 53_250_000, 56_300_000, L)
        ln, fn, _ = window(rows, 1, lo_now, int(last * 1e6), L)
        pb, pn = (X3(min(lb, 14)), Y3(finish_prob(lb))), (X3(min(ln, 14)), Y3(finish_prob(ln)))
        dr.line([pb, pn], fill=COLORS[L], width=2 * S)
        dot(dr, *pb, COLORS[L], r=6, hollow=True)
        dot(dr, *pn, COLORS[L], r=7)
        marks.append((finish_prob(ln), L, name, lb, ln, fb, fn, pn))
    # 标注放在右上角的空白处，按点的高低排，细线连到实心点
    marks.sort(reverse=True)
    bx, by = X3(7.4), Y3(0.98)
    for i, (_, L, name, lb, ln, fb, fn, pn) in enumerate(marks):
        y = by + i * 56 * S
        dr.line([(bx - 4 * S, y + 4 * S), pn], fill=GRID, width=1 * S)
        dot(dr, bx + 6 * S, y + 4 * S, COLORS[L], r=5)
        dr.text((bx + 18 * S, y - 8 * S), f"{name}  λ {lb:.1f} → {ln:.1f}", font=font(14, True), fill=INK)
        dr.text((bx + 18 * S, y + 16 * S), f"推算 {finish_prob(ln):.0%} · 实际 {fn:.0%}（重启前实际 {fb:.0%}）",
                font=font(12), fill=INK2)

    img = img.resize((W, H), Image.LANCZOS)
    img.save(OUT)
    print("saved", OUT, f"（日志到 {last:.2f}M 步）")
    for L, name in LEVELS:
        old = " ".join(f"{s:.0f}M:{lam:.1f}" for s, lam, _, _ in series[L][::4])
        full = " ".join(f"{s:.0f}M:{f:.1f}" for s, _, _, f in series[L] if f is not None)
        print(f"{name} 旧算法λ {old}\n     一整关λ {full}")


if __name__ == "__main__":
    main()
