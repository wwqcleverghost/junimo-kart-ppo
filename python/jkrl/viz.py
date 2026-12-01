"""简化画面：把 mod 发来的状态画成方块图，也就是 AI “看到”的世界。

    灰色方块 = 轨道（斜坡用三角形）
    绿色方块 = 矿车
    红色方块 = 障碍/敌人（黄色 = 弹跳蘑菇，可以踩）
    小黄点 = 金币，橙色大点 = 水果
    蓝色竖线 = 检查点，金色竖线 = 终点
"""
from __future__ import annotations

import pygame

from .features import LEVEL_NAMES, TILE

W, H = 400, 220
SCALE = 3

COLORS = {
    "bg": (24, 24, 32),
    "track": (150, 150, 160),
    "ice": (150, 210, 255),
    "slime": (120, 220, 120),
    "mushroom": (200, 120, 200),
    "player": (60, 230, 90),
    "player_air": (150, 255, 170),
    "hazard": (230, 70, 70),
    "spring": (240, 220, 60),
    "checkpoint": (80, 140, 255),
    "coin": (255, 230, 80),
    "fruit": (255, 150, 40),
    "goal": (255, 200, 40),
    "text": (230, 230, 230),
}


def _load_font(size: int) -> pygame.font.Font:
    """直接按文件路径加载中文字体。
    不用 pygame.font.SysFont：它在部分 Windows 上读字体注册表会崩（TypeError）。"""
    import os
    windir = os.environ.get("WINDIR", r"C:\Windows")
    for name in ("msyh.ttc", "msyh.ttf", "simhei.ttf", "simsun.ttc"):
        path = os.path.join(windir, "Fonts", name)
        if os.path.exists(path):
            try:
                return pygame.font.Font(path, size)
            except Exception:
                pass
    return pygame.font.Font(None, size)  # 找不到中文字体：用自带字体（中文会显示成方块）


class Visualizer:
    def __init__(self, scale: int = SCALE, title: str = "Junimo Kart - AI view"):
        pygame.init()
        self.scale = scale
        self.screen = pygame.display.set_mode((W * scale, H * scale + 40))
        pygame.display.set_caption(title)
        self.font = _load_font(16)
        self.extra_text = ""

    def _r(self, x, y, w, h):
        s = self.scale
        return pygame.Rect(int(x * s), int(y * s), max(1, int(w * s)), max(1, int(h * s)))

    def draw(self, o: dict, action: int | None = None, reward: float | None = None):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise KeyboardInterrupt
        sc = self.screen
        sc.fill(COLORS["bg"])
        left = o["screen_left"]

        # 轨道
        for c, ty, tt in o["tracks"]:
            x = c * TILE - left
            color = COLORS["track"]
            if tt == 4:
                color = COLORS["ice"]
            elif tt == 5:
                color = COLORS["slime"]
            elif tt >= 6:
                color = COLORS["mushroom"]
            s = self.scale
            if tt in (2, 5):    # 上坡：左低右高
                pts = [(x * s, (ty - 2) * s), ((x + TILE) * s, (ty - 2 - TILE) * s), ((x + TILE) * s, (ty + 6) * s), (x * s, (ty + 6) * s)]
                pygame.draw.polygon(sc, color, pts)
            elif tt in (3, 4):  # 下坡：左高右低
                pts = [(x * s, (ty - 2 - TILE) * s), ((x + TILE) * s, (ty - 2) * s), ((x + TILE) * s, (ty + 6) * s), (x * s, (ty + 6) * s)]
                pygame.draw.polygon(sc, color, pts)
            else:
                pygame.draw.rect(sc, color, self._r(x, ty - 2, TILE - 1, 8))

        # 障碍
        for name, x, y, w, h, *_ in o["entities"]:
            color = COLORS["spring"] if name == "MushroomSpring" else COLORS["hazard"]
            pygame.draw.rect(sc, color, self._r(x - left, y, w, h), 2)

        # 金币（小黄点）/ 水果（大橙点）
        for name, x, y, w, h in o.get("pickups", []):
            c = COLORS["fruit"] if name == "Fruit" else COLORS["coin"]
            r = 5 if name == "Fruit" else 3
            pygame.draw.circle(sc, c, (int((x - left + w / 2) * self.scale), int((y + h / 2) * self.scale)), r * self.scale // 2)

        # 检查点 / 终点
        for key, color in (("checkpoint_x", "checkpoint"), ("goal_x", "goal")):
            gx = o.get(key, -1)
            if gx is not None and gx >= 0:
                pygame.draw.line(sc, COLORS[color], ((gx - left) * self.scale, 0), ((gx - left) * self.scale, H * self.scale), 2)

        # 玩家（矿车碰撞箱是 8x12，原点在底部中间）
        px, py = o["x"] - left, o["y"]
        pc = COLORS["player"] if o["grounded"] else COLORS["player_air"]
        pygame.draw.rect(sc, pc, self._r(px - 4, py - 12, 8, 12))
        if o.get("jump_pressed"):
            pygame.draw.circle(sc, (255, 255, 255), (int(px * self.scale), int((py - 18) * self.scale)), 4)

        # 信息栏
        dist = max(o.get("distance", 350), 1)
        prog = o["x"] / TILE / dist * 100
        txt = (f"关卡 {LEVEL_NAMES.get(o['theme'], o['theme'])}   进度 {prog:5.1f}%   命 {o['lives']}   "
               f"金币 {o.get('coins', 0)}   "
               f"状态 {o['state']}   按键 {'按住' if o.get('jump_pressed') else '松开'}")
        if reward is not None:
            txt += f"   r={reward:+.2f}"
        if self.extra_text:
            txt += "   " + self.extra_text
        sc.blit(self.font.render(txt, True, COLORS["text"]), (8, H * self.scale + 10))
        pygame.display.flip()

    def close(self):
        pygame.quit()
