"""死因判断：根据“死前最后一次观测”猜 AI 是怎么死的。

游戏里只有两种死法（见反编译代码 MineCart.Die 的调用处）：
    1. 碰到障碍物（Obstacle 的子类：路障、落石、鬼火……）
    2. 掉出画面底部（掉坑）
死的那一帧玩家坐标会被游戏改成 (-1000) 并挪回检查点，所以只能用死前那一步的观测来推断。
最后一次观测离真正死亡最多差 frame_skip（3）帧，所以判断时把碰撞框稍微放大一点。
"""
from __future__ import annotations

from .features import TILE, track_surface_y


def classify_death(prev: dict) -> dict:
    px, py = float(prev["x"]), float(prev["y"])
    vx, vy = float(prev.get("vx", 0)), float(prev.get("vy", 0))
    dist = max(int(prev.get("distance", 350)), 1)
    airborne = not prev.get("grounded", True)
    progress = px / TILE / dist

    # 玩家碰撞框（原点在矿车底部中间，8x12），按 3 帧内可能移动的距离放大
    reach_x = max(6.0, abs(vx) * 3 / 60 + 4)
    reach_y = max(6.0, abs(vy) * 3 / 60 + 4)
    left, right = px - 4 - 2, px + 4 + reach_x
    top, bottom = py - 12 - reach_y, py + reach_y

    best = None
    for name, x, y, w, h, *_ in prev.get("entities", []):
        if name == "MushroomSpring":       # 弹跳蘑菇踩上去不会死
            continue
        if x < right and x + w > left and y < bottom and y + h > top:
            d = abs((x + w / 2) - px) + abs((y + h / 2) - (py - 6))
            if best is None or d < best[0]:
                best = (d, name)

    # 脚下（当前列和下一列）有没有轨道
    col0 = int(px // TILE)
    under = [track_surface_y(ty, tt) for c, ty, tt in prev.get("tracks", [])
             if c in (col0, col0 + 1)]
    no_ground = not any(abs(sy - py) < 24 for sy in under)
    falling = py > float(prev.get("screen_h", 220)) - 30 or (no_ground and vy > 0 and airborne)

    if best is not None:
        cause = best[1]
    elif falling or no_ground:
        cause = "掉坑"
    else:
        cause = "未知"
    return {"cause": cause, "airborne": airborne, "progress": progress, "level": prev.get("theme")}
