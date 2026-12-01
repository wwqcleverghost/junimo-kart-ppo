"""等游戏读好存档（world_ready）再退出。用法：python wait_for_save.py && python train.py ..."""
import sys
import time

from jkrl import JunimoKartClient

deadline = time.time() + 15 * 60
while time.time() < deadline:
    try:
        c = JunimoKartClient()
        c.connect()
        ready = c.call({"cmd": "hello"})["world_ready"]
        c.close()
        if ready:
            print("存档已读好", flush=True)
            sys.exit(0)
    except Exception as e:  # 游戏还没起来、正在加载等
        print("等待中:", e, flush=True)
    time.sleep(3)
print("等了 15 分钟还没读存档，放弃", flush=True)
sys.exit(1)
