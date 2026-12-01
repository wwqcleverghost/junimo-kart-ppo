"""读训练日志，打印一行进度摘要，并追加到 runs/night_report.md。

    python status.py runs/train_night.log
"""
import datetime
import os
import re
import sys

log = sys.argv[1] if len(sys.argv) > 1 else "runs/train_night.log"
text = open(log, encoding="utf-8", errors="replace").read() if os.path.exists(log) else ""


def last(key: str) -> str:
    m = re.findall(r"\|\s+" + re.escape(key) + r"\s+\|\s+([-\d.e+]+)\s+\|", text)
    return m[-1] if m else "?"


def per_level() -> str:
    """最近一次各关的统计：关卡号 → 进度/通关率。"""
    out = {}
    for lv, body in re.findall(r"\|\s+level_(\d+)/\s+\|\s+\|\n((?:\|\s{4}\S.*\n)+)", text):
        prog = re.search(r"progress\s+\|\s+([-\d.e+]+)", body)
        fin = re.search(r"finish_rate\s+\|\s+([-\d.e+]+)", body)
        if prog and fin:
            out[int(lv)] = f"关{lv}:进度{float(prog.group(1)):.0%}/通关{float(fin.group(1)):.0%}"
    return " ".join(out[k] for k in sorted(out))


current = text[text.rfind("PyTorch 设备"):] if "PyTorch 设备" in text else text   # 只看最近一次启动之后
crashed = "Traceback" in current
done = "已保存到" in current and not crashed
state = "崩溃" if crashed else ("已结束" if done else "运行中")
now = datetime.datetime.now().strftime("%H:%M")
steps = last("total_timesteps")
phase = "全部关卡混合" if "★ CURRICULUM" in text else "只练第1关"
line = (f"{now} {state} [{phase}] 步数={steps} fps={last('fps')} 每局奖励={last('ep_rew_mean')} | {per_level()}")
if crashed:
    line += " | " + current[current.rfind("Traceback"):].strip().splitlines()[-1][:200]
print(line, flush=True)

report = os.path.join(os.path.dirname(log) or ".", "night_report.md")
new = not os.path.exists(report)
with open(report, "a", encoding="utf-8") as f:
    if new:
        f.write("# 夜间训练记录（每 10 分钟一条）\n\n")
    f.write(f"- {line}\n")
