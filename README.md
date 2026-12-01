# Junimo Kart 强化学习

用强化学习（PPO）训练一个 AI，让它玩通星露谷酒吧街机里的 Junimo Kart（矿车游戏）。

- 模型存档（全部 checkpoint、录像、日志）：https://huggingface.co/wwqcleverghost/junimo-kart-ppo
- 训练曲线（wandb）：https://forge.coreweave.com/wandb/wwqcleverghost/junimo-kart-ppo

## 训练结果（约 200M 步）

通关率 = 按真实规则（3 条命）从关卡开头开始的局里，走到终点的比例（训练日志里最后 6M 步的平均）。

| 关卡 | 56.25M（开始“接着练”之前） | 约 200M |
|---|---|---|
| 0 矿洞 | 68% | 76% |
| 1 冰雪 | 70% | 79% |
| 2 海 | 44% | 53% |
| 3 幽灵 | 7% | 29% |
| 4 熔岩 | 47% | 76% |
| 5 史莱姆 | 45% | 74% |
| 6 日落 | 2% | 31% |
| 8 奖励关 | 85% | 88% |
| 9 蘑菇 | 19% | 48% |

![λ 曲线](docs/death_rate.png)

λ = 打完一整关平均要死几次（`python plot_death_rate.py` 画这张图）。几个关键改动：
- **v2（41.85M 步）**：观测末尾加了跳跃的隐藏状态（按住多久、当前重力、上一步动作），用“网络手术”（`--init-from`）把旧模型的权重搬过来，多出来的输入权重补 0。
- **接着练（56.25M 步起，`--infinite-lives`）**：按真实规则 Game Over 时照样扣分、结束这一局，但下一局从刚才死的检查点接着练，不重开关卡。难关的后半段以前几乎练不到，这样也能练到；从关卡开头开始的局和正式规则完全一样，所以通关率可以前后直接比。

## 整体结构

```
┌──────────── 星露谷（SMAPI 启动） ────────────┐        ┌────────────── Python ──────────────┐
│  Junimo Kart 小游戏（MineCart 类）           │        │  train.py   PPO 训练                │
│        ▲ 读状态 / 按跳跃键                   │  TCP   │  play.py    让 AI 正式玩            │
│  mod/JunimoKartRL  ← Harmony 补丁            │◄──────►│  jkrl/env.py   Gymnasium 环境       │
│        本地端口 127.0.0.1:5555               │  JSON  │  jkrl/features.py 状态 → 向量       │
└──────────────────────────────────────────────┘        │  jkrl/viz.py   简化画面             │
                                                        └─────────────────────────────────────┘
```

| 目录/文件 | 作用 |
|---|---|
| `mod/JunimoKartRL/` | C# 写的 SMAPI mod，编译后自动装进游戏的 `Mods` 文件夹 |
| `python/jkrl/` | Python 包：通信客户端、环境、特征、可视化 |
| `python/test_connection.py` | 第一步：测试连接、测速度 |
| `python/train.py` | 训练 |
| `python/play.py` | 用训练好的模型玩 |
| `.ref/` | 反编译的游戏代码，只是参考资料，**不要分享**（已加入 .gitignore） |

## 用到的计算机概念

**SMAPI / mod**：SMAPI 是星露谷的 mod 加载器。它启动游戏时会加载 `Mods` 文件夹里的 dll，
让我们的代码在游戏进程里运行，可以直接读写游戏里的变量。

**反编译**：游戏是 C# 写的，编译成 `Stardew Valley.dll`（中间语言 IL）。IL 很容易还原成
近似源码（工具：ILSpy），所以我们能看到 Junimo Kart 的物理参数：重力、起跳速度、
死亡判定等。mod 作者普遍这样做。

**Harmony 补丁**：在游戏原本的函数前后插入我们的代码，不用改游戏文件。用到了这几个：
- `tick`（每帧更新）：AI 接管后跳过游戏自己的调用，改成由我们手动调用。这样一帧画面里可以跑很多帧模拟，就是"加速"。
- `UpdateInput`（读键盘）：改成读"虚拟按键"，也就是 AI 的动作。
- `Die`：记录"死了"，训练时顺便把命补满。
- `playSound` / `PlayLevelMusic` / `CollectGarbage`：快速模式下静音，并跳过很慢的强制垃圾回收。

**线程和队列**：游戏主线程每帧只有约 16 毫秒（60 FPS），不能卡住等网络。所以开一个后台线程
专门收网络消息，放进队列；主线程每帧从队列里取命令执行。

**TCP socket**：两个程序之间的通信管道。只监听 `127.0.0.1`（本机），外网连不进来。
每条消息是一行 JSON 文本，例如 `{"cmd":"step","action":1,"frames":3}`。

**frame skip**：游戏 60 帧/秒，每 3 帧才让 AI 做一次决定，相当于 20 次/秒。
决策次数变少，学习更容易，反应也够快。

## 强化学习的设定

| | 内容 | 类型 |
|---|---|---|
| 动作 | 0 = 松开跳跃键，1 = 按住 | 离散 `Discrete(2)` |
| 观测 | 矿车高度/速度/是否着地/命数/金币 + 前方 24 列轨道 + 最近 8 个障碍 + 最近 6 个金币水果 + 当前关卡 | 连续向量（626 维；v2 在末尾加了 3 个跳跃状态：按住多久、当前重力、上一步动作） |
| 奖励 | 每前进 1 格 +0.1；每个金币 +0.1（水果 = 10 金币）；掉一条命 −5；Game Over 再 −20；到终点 +10 | 都能在命令行改 |
| 一局 | 一关，3 条命。掉命 → 从检查点复活继续；命用完 → 结束，下一局从关卡开头 | |
| 算法 | PPO（Stable-Baselines3），网络是 2 层 × 256 的 MLP | |

训练技巧：
- **真实命数**：和正式游戏一样，每关开始 3 条命，100 金币 +1 命，集齐 3 个水果 +1 命。
- **随机关卡**：每局随机选一关（7 是结局动画，排除掉）。每次重开轨道都是随机生成的，所以 AI 学到的是"看路"，而不是背地图。

## 使用步骤

### 0. 环境（已经装好）
- .NET 6 SDK：编译 mod 用
- conda 环境 `jkrl`（Python 3.11）：位置 `%USERPROFILE%\.conda\envs\jkrl`

激活环境：
```powershell
conda activate jkrl
```
如果 `conda` 命令找不到，直接用完整路径运行：`$env:USERPROFILE\.conda\envs\jkrl\python.exe`（PowerShell 写法）。

### 1. 编译 mod（改了 C# 代码才需要重新编译）
先**关掉游戏**，再运行：
```powershell
dotnet build D:\RL\Junimo-cart\mod\JunimoKartRL -c Release
```

### 2. 启动游戏
用 SMAPI（`StardewModdingAPI.exe` 或 Stardrop）启动，读取一个存档。
SMAPI 控制台里会出现 `RL bridge listening on 127.0.0.1:5555`。

### 3. 测试连接
```powershell
cd D:\RL\Junimo-cart\python
python test_connection.py          # 随机按键 + 简化画面
python test_connection.py --fast   # 测加速倍数
```

### 4. 训练
```powershell
python train.py --levels 0 --steps 300000   # 先只练第一关，看能不能学会
python train.py                             # 所有关卡
tensorboard --logdir runs                   # 浏览器打开 http://localhost:6006 看曲线
```
训练时游戏窗口会以超高速闪动，这是正常的。按 Ctrl+C 停止训练，模型会自动保存。

### 5. 让 AI 正式通关
在游戏里打开 Junimo Kart（去酒吧，或者在 SMAPI 控制台输入 `jk_start`），然后运行：
```powershell
python play.py --model runs/ppo/latest.zip
```

### SMAPI 控制台命令
- `jk_start`：直接打开 Junimo Kart
- `jk_infinite on|off`：无限命（给你自己玩用）
- `jk_status`：查看连接状态

## 注意
- AI 在**正式模式**（`play.py`）下真的通关时，游戏会记录一次"完成 Junimo Kart"，就和你自己通关一样。训练模式不会进入结局，不会改存档进度。
- 训练期间 mod 会临时关闭"失去焦点时暂停"，断开连接后恢复原设置。
