"""和游戏里的 mod 通信的客户端。

通信方式：TCP 套接字（socket），只连本机 127.0.0.1。
每条消息是一行 JSON：Python 发一行请求，mod 回一行结果。
"""
from __future__ import annotations

import json
import socket
import time
from typing import Any


class JunimoKartClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 5555, timeout: float = 30.0):
        self.host, self.port, self.timeout = host, port, timeout
        self._sock: socket.socket | None = None
        self._file = None

    # ------------------------------------------------------------ 连接
    def connect(self, retries: int = 60, wait: float = 1.0) -> dict:
        last_err = None
        for _ in range(retries):
            try:
                s = socket.create_connection((self.host, self.port), timeout=self.timeout)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._sock = s
                self._file = s.makefile("rwb", buffering=0)
                return self.call({"cmd": "hello"})
            except OSError as e:  # 游戏还没开 / mod 没加载
                last_err = e
                time.sleep(wait)
        raise ConnectionError(
            f"连不上 {self.host}:{self.port}。请确认用 SMAPI 启动了星露谷，并且已经读取存档。({last_err})"
        )

    def close(self):
        try:
            if self._sock:
                self.call({"cmd": "release"})
        except Exception:
            pass
        if self._sock:
            self._sock.close()
        self._sock = None

    # ------------------------------------------------------------ 收发
    def call(self, msg: dict[str, Any]) -> dict:
        assert self._file is not None, "not connected"
        self._file.write((json.dumps(msg) + "\n").encode("utf-8"))
        line = self._file.readline()
        if not line:
            raise ConnectionError("游戏断开了连接")
        reply = json.loads(line)
        if not reply.get("ok", False):
            raise RuntimeError(f"mod 返回错误: {reply.get('error')}")
        return reply

    # ------------------------------------------------------------ 便捷方法
    def reset(self, level: int = 0, fast: bool = True, checkpoint: bool = False, mute: bool = True,
              refill: bool = False, freeze_pickups: bool = False) -> dict:
        """checkpoint=True：掉了一条命后，从检查点复活继续（不重开关卡）。
        refill=True：死了自动补满命（永远不会 Game Over）。默认 False，用真实命数。
        freeze_pickups=True（诊断用，mod 0.3.1+）：金币/水果碰到了也不吃，重放时世界保持一样。"""
        return self.call({"cmd": "reset", "level": level, "fast": fast, "checkpoint": checkpoint,
                          "mute": mute, "refill": refill, "freeze_pickups": freeze_pickups})

    def attach(self, fast: bool = False) -> dict:
        return self.call({"cmd": "attach", "fast": fast})

    def step(self, action: int, frames: int = 3) -> dict:
        return self.call({"cmd": "step", "action": int(action), "frames": int(frames)})

    def die(self) -> dict:
        """诊断用（mod 0.3.0+）：自杀并复活到当前检查点，地形不变。需要先用 refill=True 开无限命。"""
        return self.call({"cmd": "die"})

    def config(self, **kw) -> dict:
        return self.call({"cmd": "config", **kw})

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()
