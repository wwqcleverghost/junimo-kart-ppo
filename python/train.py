"""用 PPO 训练 Junimo Kart 智能体。

用法：
    python train.py                         # 从头训练，所有关卡
    python train.py --levels 0 --steps 300000            # 只练第一关
    python train.py --resume runs/ppo/latest.zip         # 接着上次继续练
    python train.py --n-envs 8                           # 8 局并行（同一个游戏进程里开 8 个小游戏）
    python train.py --coin-reward 0.2 --life-penalty -8  # 改奖励
奖励参数（每一个都可以改）：
    --progress-reward  每前进 1 格            默认 0.1
    --coin-reward      每个金币（水果 = 10 个）默认 0.1
    --life-penalty     掉一条命               默认 -5
    --game-over-penalty 命用完（额外）        默认 -20
    --finish-bonus     到终点                 默认 10
注意：改了奖励以后最好从头训练，用 --resume 接着练的话，旧经验是按旧奖励学的。
看训练曲线：
    tensorboard --logdir runs
"""
import argparse
import os

# 注意：这里不要在顶层 import torch / stable_baselines3。
# Windows 上并行环境的子进程会重新 import 这个文件，顶层 import 会让每个子进程都加载一遍 PyTorch。
from jkrl.features import LEVELS


def make_env(rank: int, kwargs: dict):
    """创建一个环境（单环境时用；并行时子进程在 jkrl/vec.py 里自己创建）。"""
    from stable_baselines3.common.monitor import Monitor
    from jkrl import JunimoKartEnv
    env = JunimoKartEnv(**kwargs)
    return Monitor(env, info_keywords=("level", "finished", "progress", "deaths"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--frames", type=int, default=3, help="每个动作持续几帧（frame skip）")
    ap.add_argument("--n-envs", type=int, default=1, help="并行环境数（同一个游戏进程里同时开几局）")
    ap.add_argument("--port", type=int, default=5555, help="mod 的端口（测试时可以指向假服务器）")
    ap.add_argument("--progress-reward", type=float, default=0.1)
    ap.add_argument("--coin-reward", type=float, default=0.1)
    ap.add_argument("--life-penalty", type=float, default=-5.0)
    ap.add_argument("--game-over-penalty", type=float, default=-20.0)
    ap.add_argument("--finish-bonus", type=float, default=10.0)
    ap.add_argument("--infinite-lives", action="store_true",
                    help="无限命：按真实规则 Game Over 时照样扣分、这一局结束，但下一局从检查点接着练（不重开关卡）")
    ap.add_argument("--retry-stuck", type=int, default=3,
                    help="无限命：连续几次接着练都没过新检查点，就换关从头开始")
    ap.add_argument("--curriculum", action="store_true",
                    help="先只练 --first-level，通关率到 --threshold 后自动换全部关卡混合（忽略 --levels）")
    ap.add_argument("--first-level", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--start-mixed", action="store_true", help="课程直接从“全部关卡混合”阶段开始")
    ap.add_argument("--weight-power", type=float, default=1.0, help="弱项加权的指数，越大越偏向弱项（2 = 明显偏向）")
    ap.add_argument("--weight-floor", type=float, default=0.1, help="每关最低权重，防止遗忘")
    ap.add_argument("--progress-new-only", action="store_true",
                    help="前进奖励只算第一次走到的路（复活后重走的路不给分，和游戏自己的计分一样）")
    ap.add_argument("--save-freq", type=int, default=100_000, help="每多少步存一份模型")
    # PPO 超参数：不填就用默认值（新训练）或存档里的值（--resume）
    ap.add_argument("--lr", type=float, default=None, help="学习率（默认 3e-4）")
    ap.add_argument("--rollout", type=int, default=None, help="每次更新前总共收集多少步（所有环境加起来，默认 4096）")
    ap.add_argument("--batch", type=int, default=None, help="minibatch 大小（默认 256）")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--init-from", type=str, default=None,
                    help="网络手术：新建模型（新的观测维度），权重从这个旧模型搬过来，多出来的输入补 0")
    ap.add_argument("--out", type=str, default="runs/ppo")
    ap.add_argument("--watch", action="store_true", help="训练时弹出简化画面（会变慢）")
    ap.add_argument("--no-demo", action="store_true", help="每存一次模型时不要放慢演示一局")
    ap.add_argument("--device", default="auto", help="auto / cpu / cuda（cuda 需要装 GPU 版 PyTorch）")
    ap.add_argument("--threads", type=int, default=2, help="PyTorch 用几个 CPU 线程（默认 2，给你留出 CPU 干别的）")
    ap.add_argument("--normal-priority", action="store_true", help="不降低进程优先级（没人用电脑时，比如晚上）")
    args = ap.parse_args()

    # 少占 CPU：PyTorch 默认会开一大堆线程（这台机器 14 个），对这么小的网络纯属浪费
    import functools
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv
    from jkrl.callbacks import Curriculum, DeathStats, LevelStats, ModelCheckpointDemo
    from jkrl.sb3_vec import LightSubprocVecEnv
    torch.set_num_threads(max(1, args.threads))
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print("PyTorch 设备:", device, " CPU 线程:", torch.get_num_threads(), " 并行环境:", args.n_envs, flush=True)
    # 把自己的进程优先级调成“低于正常”：你干别的时候电脑不会卡，训练只用空闲的 CPU
    if os.name == "nt" and not args.normal_priority:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)

    os.makedirs(args.out, exist_ok=True)
    first_levels = [args.first_level] if (args.curriculum and not args.start_mixed) else args.levels
    env_kwargs = dict(
        levels=first_levels,   # 课程模式下 SB3 在回调开始前就会 reset 一次，所以要先把关卡设好
        port=args.port,
        frames_per_step=args.frames,
        refill_lives=args.infinite_lives,
        retry_stuck=args.retry_stuck,
        progress_reward=args.progress_reward,
        progress_new_only=args.progress_new_only,
        coin_reward=args.coin_reward,
        life_penalty=args.life_penalty,
        game_over_penalty=args.game_over_penalty,
        finish_bonus=args.finish_bonus,
    )
    kws = [dict(env_kwargs, render_mode="human" if (args.watch and i == 0) else None) for i in range(args.n_envs)]
    # 1 个环境：直接在本进程里跑；多个：每个环境一个子进程（各占一个 CPU 核）。
    # 子进程用 jkrl/vec.py 里的轻量版本，不加载 PyTorch（否则 16 个子进程会把内存撑爆）
    if args.n_envs == 1:
        env = DummyVecEnv([functools.partial(make_env, 0, kws[0])])
    else:
        env = LightSubprocVecEnv(kws)

    n_steps = max(64, (args.rollout or 4096) // args.n_envs)
    if args.resume:
        custom = {}
        if args.lr is not None:
            custom["learning_rate"] = args.lr
        if args.rollout is not None or args.n_envs != 1:
            custom["n_steps"] = n_steps
        if args.batch is not None:
            custom["batch_size"] = args.batch
        model = PPO.load(args.resume, env=env, device=device, custom_objects=custom)
        print("继续训练：", args.resume, " 改动的超参数：", custom or "无", flush=True)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=n_steps,       # 每个环境收集 n_steps 步后更新一次网络（总共 n_steps × n_envs 步）
            batch_size=args.batch or 256,
            n_epochs=10,
            learning_rate=args.lr or 3e-4,
            gamma=0.995,           # 折扣因子：越接近 1 越看重长远奖励
            gae_lambda=0.95,
            clip_range=0.2,        # PPO 的“剪切”：限制每次策略变化幅度
            ent_coef=0.01,         # 熵奖励：鼓励探索，别太早认定一种按法
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log="runs/tb",
            device=device,         # 小网络 CPU/GPU 速度差不多；GPU 主要是省 CPU
            verbose=1,
        )
        if args.init_from:
            # 网络手术：旧模型（观测维度更少）的权重搬过来，多出来的输入权重补 0
            from jkrl.surgery import transplant
            rep = transplant(model, args.init_from, device=device)
            print(f"网络手术：从 {args.init_from}（{rep['old_steps']} 步）搬运权重，"
                  f"直接复制 {rep['copied']} 个参数，补零扩展 {rep['padded']}", flush=True)
    print(f"每次更新收集 {model.n_steps} × {args.n_envs} = {model.n_steps * args.n_envs} 步，"
          f"batch {model.batch_size}，学习率 {model.learning_rate}", flush=True)

    callbacks = [
        # CheckpointCallback 按“调用次数”计，并行时每次调用 = n_envs 步
        CheckpointCallback(save_freq=max(1, args.save_freq // args.n_envs), save_path=args.out, name_prefix="ppo"),
        LevelStats(),
        DeathStats(),
    ]
    if not args.no_demo:
        callbacks.append(ModelCheckpointDemo(args.save_freq))
    if args.curriculum:
        callbacks.append(Curriculum(args.first_level, args.threshold, args.start_mixed,
                                    power=args.weight_power, floor=args.weight_floor))
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks,
                    reset_num_timesteps=not (args.resume or args.init_from))
    except KeyboardInterrupt:
        print("手动停止，保存中…")
    finally:
        model.save(os.path.join(args.out, "latest"))
        print("已保存到", os.path.join(args.out, "latest.zip"))
        env.close()


if __name__ == "__main__":
    main()
