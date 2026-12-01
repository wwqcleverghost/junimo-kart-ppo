"""把 mod 发来的游戏状态（JSON 字典）转成神经网络能吃的定长向量。

强化学习里这一步叫“观测设计”（observation design）。网络本身不懂“坑”“障碍”，
它只看到一串数字；我们要把有用的信息以合适的尺度（大致在 -1~1 之间）放进去。
"""
from __future__ import annotations

import numpy as np

TILE = 16              # 一格 16 像素
SCREEN_H = 220         # 小游戏画面高度（像素）

# 可训练的关卡（7 是结局动画，不能用）
LEVELS = [0, 1, 2, 3, 4, 5, 6, 8, 9]
# 名字取自游戏代码里的常量名（brownArea 等）
LEVEL_NAMES = {
    0: "brown(矿洞)", 1: "frost(冰雪)", 2: "water(海/鲸鱼)", 3: "dark(幽灵)",
    4: "lava(熔岩)", 5: "heavenly(史莱姆Boss)", 6: "sunset(日落)",
    8: "bonus(奖励关)", 9: "mushroom(蘑菇)",
}

# Track.TrackType：Straight=0 UpSlope=2 DownSlope=3 IceDownSlope=4 SlimeUpSlope=5 Mushroom*=6/7/8
TRACK_CLASSES = {0: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 5, 8: 5}
N_TRACK_CLASSES = 6

ENTITY_TYPES = [
    "Roadblock", "FallingBoulder", "FallingBoulderSpawner", "NoxiousMushroom", "MushroomSpring",
    "Bubble", "WillOWisp", "NoxiousGas", "HugeSlime", "MineCartSlime", "SlimeTrack",
]
ENTITY_INDEX = {n: i for i, n in enumerate(ENTITY_TYPES)}
N_ENTITY_TYPES = len(ENTITY_TYPES) + 1   # +1 = 其他

COLS_BEHIND, COLS_AHEAD = 1, 23           # 看身后 1 列、前方 23 列
N_COLS = COLS_BEHIND + COLS_AHEAD + 1
TRACK_SLOTS = 2                            # 每列最多记录 2 段轨道（上下两条路）
TRACK_FEAT = 2 + N_TRACK_CLASSES           # 存在 + 高度差 + 类型 one-hot
MAX_ENTITIES = 8
ENTITY_FEAT = 8 + N_ENTITY_TYPES

# 金币/水果单独占位置：不然一排金币会把真正危险的障碍挤出“最近 8 个”
PICKUP_TYPES = ["Coin", "Fruit"]
MAX_PICKUPS = 6
PICKUP_FEAT = 5 + len(PICKUP_TYPES)

PLAYER_FEAT = 12 + len(LEVELS)
# v2 新增，放在向量最后面（这样旧模型可以“网络手术”：第一层多出来的几列权重补 0）
JUMP_FEAT = 3   # 起跳后按住了多久、当前累积重力、上一步的动作
OBS_DIM_V1 = (PLAYER_FEAT + N_COLS * TRACK_SLOTS * TRACK_FEAT
              + MAX_ENTITIES * ENTITY_FEAT + MAX_PICKUPS * PICKUP_FEAT)
OBS_DIM = OBS_DIM_V1 + JUMP_FEAT


def track_surface_y(track_y: float, track_type: int) -> float:
    """轨道表面在这一列中心处的高度（像素，越大越靠下）。斜坡中心比直道高 8 像素。"""
    if track_type in (2, 3, 4, 5):
        return track_y - 10.0
    return track_y - 2.0


def encode(o: dict) -> np.ndarray:
    v = np.zeros(OBS_DIM, dtype=np.float32)
    px, py = float(o["x"]), float(o["y"])
    i = 0

    # ---------------- 玩家自身（12 + 关卡 one-hot）
    v[i + 0] = py / SCREEN_H
    v[i + 1] = np.clip(o["vy"] / 300.0, -2, 2)
    v[i + 2] = float(o["grounded"])
    v[i + 3] = float(o["jumping"])
    v[i + 4] = float(o["jump_pressed"])
    v[i + 5] = float(o["grace"] > 0)
    v[i + 6] = float(o["jump_buffer"] > 0)
    v[i + 7] = o["speed_mult"] / 3.0
    v[i + 8] = o["vx"] / 150.0
    v[i + 9] = (px % TILE) / TILE           # 在当前这一格里走到了哪
    v[i + 10] = min(max(int(o.get("lives", 3)), 0), 6) / 3.0   # 剩几条命：命少时应该更保守
    v[i + 11] = int(o.get("coins", 0)) / 100.0                 # 攒到 100 金币 +1 命
    theme = int(o["theme"])
    if theme in LEVELS:
        v[i + 12 + LEVELS.index(theme)] = 1.0
    i += PLAYER_FEAT

    # ---------------- 地形
    col0 = int(px // TILE)
    by_col: dict[int, list[tuple[float, int]]] = {}
    for c, ty, tt in o["tracks"]:
        by_col.setdefault(int(c), []).append((track_surface_y(ty, tt), int(tt)))
    for k in range(-COLS_BEHIND, COLS_AHEAD + 1):
        segs = sorted(by_col.get(col0 + k, []), key=lambda s: abs(s[0] - py))[:TRACK_SLOTS]
        for s in range(TRACK_SLOTS):
            if s < len(segs):
                sy, tt = segs[s]
                v[i] = 1.0
                v[i + 1] = np.clip((sy - py) / 64.0, -3, 3)
                v[i + 2 + TRACK_CLASSES.get(tt, 0)] = 1.0
            i += TRACK_FEAT

    # ---------------- 障碍 / 敌人（按离玩家的水平距离排序，取最近 8 个）
    ents = []
    for name, x, y, w, h, evx, evy in o["entities"]:
        if w <= 0 or h <= 0:
            continue
        cx = x + w / 2
        if cx < px - 2 * TILE:
            continue
        ents.append((abs(cx - px), name, x, y, w, h, evx, evy))
    ents.sort(key=lambda e: e[0])
    for j in range(MAX_ENTITIES):
        if j < len(ents):
            _, name, x, y, w, h, evx, evy = ents[j]
            v[i + 0] = 1.0
            v[i + 1] = np.clip((x - px) / 320.0, -1, 2)
            v[i + 2] = np.clip((x + w - px) / 320.0, -1, 2)
            v[i + 3] = np.clip((y - py) / 100.0, -3, 3)
            v[i + 4] = np.clip((y + h - py) / 100.0, -3, 3)
            v[i + 5] = w / 64.0
            v[i + 6] = np.clip(evx / 200.0, -3, 3)
            v[i + 7] = np.clip(evy / 200.0, -3, 3)
            v[i + 8 + ENTITY_INDEX.get(name, N_ENTITY_TYPES - 1)] = 1.0
        i += ENTITY_FEAT

    # ---------------- 金币 / 水果（取前方最近 6 个）
    pks = []
    for name, x, y, w, h in o.get("pickups", []):
        cx = x + w / 2
        if cx < px - TILE:
            continue
        pks.append((abs(cx - px), name, x, y, w, h))
    pks.sort(key=lambda e: e[0])
    for j in range(MAX_PICKUPS):
        if j < len(pks):
            _, name, x, y, w, h = pks[j]
            v[i + 0] = 1.0
            v[i + 1] = np.clip((x - px) / 320.0, -1, 2)
            v[i + 2] = np.clip((x + w - px) / 320.0, -1, 2)
            v[i + 3] = np.clip((y - py) / 100.0, -3, 3)
            v[i + 4] = np.clip((y + h - py) / 100.0, -3, 3)
            if name in PICKUP_TYPES:
                v[i + 5 + PICKUP_TYPES.index(name)] = 1.0
        i += PICKUP_FEAT

    # ---------------- v2：跳跃的隐藏状态（游戏内部变量，原来 AI 看不到）
    # 按住跳跃键的前 0.1 秒全速上升，之后开始减速；重力在空中越积越大。
    # 这两个量决定“再按下去还能升多高、会落在哪”。
    v[i + 0] = np.clip(float(o.get("float_age", 0.0)) / 0.5, 0, 3)
    v[i + 1] = np.clip(float(o.get("gravity", 0.0)) / 3000.0, -1, 3)
    v[i + 2] = float(o.get("last_action", 0))
    i += JUMP_FEAT

    assert i == OBS_DIM
    return v
