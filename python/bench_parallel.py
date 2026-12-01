"""测并行速度：同时开 N 个连接，每个用随机动作跑 T 秒，统计总共每秒多少步。

    python bench_parallel.py --n 1 4 8 12 --seconds 20
"""
import argparse
import multiprocessing as mp
import random
import time


def worker(port: int, seconds: float, out):
    from jkrl import JunimoKartClient
    c = JunimoKartClient(port=port)
    c.connect()
    o = c.reset(level=0, fast=True)
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        o = c.step(random.random() < 0.3, 3)
        n += 1
        if o["died"] or o["finished"]:
            o = c.reset(level=0, fast=True, checkpoint=bool(o["died"]) and not o["game_over"])
    c.close()
    out.put(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--port", type=int, default=5555)
    args = ap.parse_args()
    ctx = mp.get_context("spawn")
    for n in args.n:
        q = ctx.Queue()
        ps = [ctx.Process(target=worker, args=(args.port, args.seconds, q)) for _ in range(n)]
        for p in ps:
            p.start()
        total = sum(q.get() for _ in ps)
        for p in ps:
            p.join()
        print(f"BENCH n={n:2d}: {total / args.seconds:7.0f} 步/秒（每个环境 {total / args.seconds / n:.0f}）", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
