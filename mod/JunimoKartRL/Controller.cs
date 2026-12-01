using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using HarmonyLib;
using Microsoft.Xna.Framework;
using StardewModdingAPI;
using StardewValley;
using StardewValley.Minigames;

namespace JunimoKartRL
{
    /// <summary>
    /// 一个“环境槽位”：对应一个 Python 连接、一局 Junimo Kart。
    /// 并行训练时有多个槽位，每个槽位有自己的 MineCart 实例，互不干扰。
    /// </summary>
    internal sealed class Slot
    {
        public int Id;
        public MineCart Target;
        public bool Visible;          // 是不是屏幕上显示的那一局（Game1.currentMinigame）
        public bool Training;         // 训练模式 or 正式模式（attach）
        public bool VirtualButton;    // 虚拟“跳跃键”
        public bool Fast;             // 这个槽位是快速模式还是正常速度
        public bool Died;
        public bool FreezePickups;    // 诊断用：金币/水果碰到了也不会被吃掉（重放时世界保持一样）
        public Dictionary<MineCart.Entity, Vector2> PrevPos = new Dictionary<MineCart.Entity, Vector2>();
        // 正常速度模式下，一个 step 要跨多帧完成
        public Request Pending;
        public int PendingFramesLeft;
        public int PendingFramesRun;
    }

    /// <summary>
    /// 在游戏主线程里执行 Python 发来的命令：reset / step / attach / state / release。
    ///
    /// 两种模式：
    ///   训练模式（reset + step）：直接把小游戏设到某一关开头；死了 step 立刻返回，
    ///                             由 Python 决定从检查点复活（reset checkpoint=true）还是重开。
    ///   正式模式（attach）：接管你正在玩的那一局，不补命，AI 从头打到尾。
    ///
    /// 两种速度：
    ///   fast = true ：一帧画面里尽可能多地推进游戏（几十到上百倍速），用于训练。
    ///   fast = false：每帧画面只推进一帧游戏（正常速度），用于观看。
    ///
    /// 并行：每个 Python 连接一个槽位（Slot）。第一个训练槽位用屏幕上的那一局，
    /// 其余槽位各自 new 一个看不见的 MineCart，只由我们手动 tick，不画到屏幕上。
    /// </summary>
    internal static class Controller
    {
        public const double FrameSeconds = 1.0 / 60.0;

        public static bool FastMode => Slots.Values.Any(s => s.Fast);   // 有任何一个槽位在快速训练
        public static bool MuteWhenFast = true;
        public static bool InfiniteLives;   // 控制台命令 jk_infinite 开关（给人玩用的）
        public static bool RefillLives;     // 训练时死了是否自动补满命（Python 的 reset 参数 refill）
        public static bool InManualTick;

        private static readonly Dictionary<int, Slot> Slots = new Dictionary<int, Slot>();
        private static readonly Dictionary<MineCart, Slot> ByCart = new Dictionary<MineCart, Slot>(ReferenceEqualityComparer.Instance);

        public static bool Active => Slots.Count > 0;
        public static int SlotCount => Slots.Count;
        public static bool Muted => Active && FastMode && MuteWhenFast;

        private static double _totalTime;
        private static readonly FieldInfo PauseOption = AccessTools.Field(typeof(Options), "pauseWhenOutOfFocus");
        private static bool? _savedPauseOption;

        private static IMonitor _monitor;
        private static ModConfig _config;

        public static void Init(IMonitor monitor, ModConfig config)
        {
            _monitor = monitor;
            _config = config;
        }

        public static bool IsControlling(MineCart mc) => mc != null && ByCart.ContainsKey(mc);
        public static bool IsTraining(MineCart mc) => mc != null && ByCart.TryGetValue(mc, out Slot s) && s.Training;
        public static bool VirtualButtonFor(MineCart mc) => mc != null && ByCart.TryGetValue(mc, out Slot s) && s.VirtualButton;
        public static bool FreezePickupsFor(MineCart mc) => mc != null && ByCart.TryGetValue(mc, out Slot s) && s.FreezePickups;

        public static void OnPlayerDied(MineCart mc)
        {
            if (mc != null && ByCart.TryGetValue(mc, out Slot s)) s.Died = true;
        }

        /// <summary>每个游戏帧调用一次（SMAPI 的 UpdateTicked 事件）。</summary>
        public static void Update(Server server)
        {
            // 屏幕上那一局被关掉了（按了 Esc，或者通关结局）
            foreach (Slot s in Slots.Values.Where(s => s.Visible && s.Target != null && !ReferenceEquals(Game1.currentMinigame, s.Target)).ToList())
            {
                if (s.Pending != null) { SafeReply(s.Pending, Error("minigame closed")); s.Pending = null; }
                Unbind(s);
            }

            // 正常速度的 step：每个槽位本帧推进一帧
            foreach (Slot s in Slots.Values.Where(s => s.Pending != null).ToList())
                AdvancePending(s);

            var sw = Stopwatch.StartNew();
            double budget = (Active && FastMode) ? _config.FastBudgetMs : 0;
            while (true)
            {
                bool withinBudget = sw.Elapsed.TotalMilliseconds < budget;
                if (!server.Queue.TryTake(out Request req, withinBudget ? 1 : 0))
                {
                    if (withinBudget && Active && FastMode) continue;  // 训练中：等 Python 的下一条命令
                    break;
                }

                try { Handle(req); }
                catch (Exception ex)
                {
                    _monitor.Log($"Command failed: {ex}", LogLevel.Warn);
                    SafeReply(req, Error(ex.Message));
                }

                if (Slots.Values.Any(s => s.Pending != null) && !FastMode) break;   // 正常速度：剩下的帧下一帧再跑
                if (Active && FastMode && sw.Elapsed.TotalMilliseconds >= budget) break;
            }
        }

        private static Slot GetSlot(int clientId)
        {
            if (!Slots.TryGetValue(clientId, out Slot s))
            {
                s = new Slot { Id = clientId };
                Slots[clientId] = s;
                if (Slots.Count == 1) SavePauseOption();
            }
            return s;
        }

        private static void Handle(Request req)
        {
            if (req.IsDisconnect)
            {
                Release(req.ClientId);
                return;
            }

            JsonElement b = req.Body;
            string cmd = GetString(b, "cmd", "");
            switch (cmd)
            {
                case "hello":
                    SafeReply(req, JsonSerializer.Serialize(new
                    {
                        ok = true,
                        version = "0.3.1",
                        world_ready = Context.IsWorldReady,
                        in_minigame = Game1.currentMinigame is MineCart,
                        slots = Slots.Count,
                        slot = req.ClientId
                    }));
                    return;

                case "reset":
                    DoReset(req, b);
                    return;

                case "attach":
                    DoAttach(req, b);
                    return;

                case "step":
                    DoStep(req, b);
                    return;

                case "die":
                    DoDie(req, b);
                    return;

                case "state":
                    if (!Slots.TryGetValue(req.ClientId, out Slot st) || st.Target == null) { SafeReply(req, Error("not attached")); return; }
                    SafeReply(req, BuildObs(st, false, false, 0));
                    return;

                case "config":
                    Slots.TryGetValue(req.ClientId, out Slot cs);
                    ApplyConfig(b, cs);
                    SafeReply(req, JsonSerializer.Serialize(new { ok = true, fast = cs?.Fast ?? false, mute = MuteWhenFast }));
                    return;

                case "release":
                    Release(req.ClientId);
                    SafeReply(req, JsonSerializer.Serialize(new { ok = true }));
                    return;

                default:
                    SafeReply(req, Error("unknown cmd: " + cmd));
                    return;
            }
        }

        // ------------------------------------------------------------------ 命令实现

        private static void DoReset(Request req, JsonElement b)
        {
            int level = GetInt(b, "level", 0);
            bool fromCheckpoint = GetBool(b, "checkpoint", false);
            if (level == 7 || level < 0 || level > 9)
            {
                // 7 是通关结局动画：进入它会真的记一次“通关”，训练时绝不能碰
                SafeReply(req, Error("level must be one of 0,1,2,3,4,5,6,8,9"));
                return;
            }
            if (!Context.IsWorldReady) { SafeReply(req, Error("load a save first")); return; }

            Slot s = GetSlot(req.ClientId);
            if (s.Target == null && !BindTrainingCart(s, out string err)) { SafeReply(req, Error(err)); return; }
            s.Training = true;
            ApplyConfig(b, s);
            MineCart mc = s.Target;

            bool canContinue = fromCheckpoint
                               && Access.CurrentTheme(mc) == level
                               && mc.gameState == MineCart.GameStates.Ingame
                               && !Access.GameOver(mc)
                               && !Access.ReachedFinish(mc);

            s.VirtualButton = false;
            if (canContinue)
            {
                // 从检查点继续：让游戏自己完成“复活”流程
                for (int i = 0; i < 1200 && (Access.RespawnCounter(mc) > 0 || mc.deathTimer > 0f); i++)
                    ManualTick(mc);
            }
            else
            {
                Access.GameMode(mc) = 3;          // 3 = 进度模式（Progress），2 = 无尽模式
                Access.CurrentTheme(mc) = level;
                Access.LivesLeft(mc) = 3;         // 和正式游戏一样：每关开始时 3 条命
                Access.CoinCount(mc) = 0;
                mc.gamePaused = false;
                mc.ShowCutscene();                // 生成关卡参数
                mc.EndCutscene();                 // 跳过过场，直接开始
            }

            Access.ButtonState(mc) = false;
            mc.isJumpPressed = false;
            s.Died = false;
            s.PrevPos.Clear();
            SafeReply(req, BuildObs(s, false, false, 0));
        }

        /// <summary>
        /// 诊断用：让小车“自杀”，然后走完复活流程，回到当前检查点。
        /// 地形（检查点之后已经生成的轨道）保持不变，所以可以在同一个坑前反复试不同的按法。
        /// 需要配合 refill=true（无限命），否则命用完会 Game Over。已经死了的话只走复活流程。
        /// </summary>
        private static void DoDie(Request req, JsonElement b)
        {
            if (!Slots.TryGetValue(req.ClientId, out Slot s) || s.Target == null)
            {
                SafeReply(req, Error("not attached; call reset first"));
                return;
            }
            MineCart mc = s.Target;
            if (mc.gameState != MineCart.GameStates.Ingame || Access.GameOver(mc) || Access.ReachedFinish(mc))
            {
                SafeReply(req, Error("not in a running level"));
                return;
            }
            MineCart.MineCartCharacter p = Access.Player(mc);
            if (p != null && p.enabled && Access.RespawnCounter(mc) <= 0 && mc.deathTimer <= 0f)
                mc.Die();
            for (int i = 0; i < 1200 && (Access.RespawnCounter(mc) > 0 || mc.deathTimer > 0f); i++)
                ManualTick(mc);
            Access.ButtonState(mc) = false;
            mc.isJumpPressed = false;
            s.VirtualButton = false;
            s.Died = false;
            s.PrevPos.Clear();
            SafeReply(req, BuildObs(s, false, false, 0));
        }

        private static void DoAttach(Request req, JsonElement b)
        {
            if (!(Game1.currentMinigame is MineCart mc))
            {
                if (!Context.IsWorldReady) { SafeReply(req, Error("load a save first")); return; }
                if (Game1.currentMinigame != null) { SafeReply(req, Error("another minigame is running")); return; }
                mc = new MineCart(0, 3);
                Game1.currentMinigame = mc;
            }
            if (ByCart.TryGetValue(mc, out Slot owner) && owner.Id != req.ClientId)
            {
                SafeReply(req, Error("the on-screen game is already controlled by another client"));
                return;
            }
            Slot s = GetSlot(req.ClientId);
            if (s.Target != null && !ReferenceEquals(s.Target, mc)) Unbind(s);
            Bind(s, mc, visible: true);
            s.Training = false;
            s.Fast = false;
            ApplyConfig(b, s);
            s.VirtualButton = false;
            s.Died = false;
            s.PrevPos.Clear();
            SafeReply(req, BuildObs(s, false, false, 0));
        }

        private static void DoStep(Request req, JsonElement b)
        {
            if (!Slots.TryGetValue(req.ClientId, out Slot s) || s.Target == null)
            {
                SafeReply(req, Error("not attached; call reset or attach first"));
                return;
            }

            s.VirtualButton = GetInt(b, "action", 0) != 0;
            int frames = Math.Clamp(GetInt(b, "frames", 4), 1, 60);
            s.Died = false;

            if (s.Fast)
            {
                int run = 0;
                for (; run < frames; run++)
                {
                    ManualTick(s.Target);
                    if (StepShouldStop(s)) { run++; break; }
                }
                SafeReply(req, BuildObs(s, s.Died, Access.ReachedFinish(s.Target), run));
            }
            else
            {
                s.Pending = req;
                s.PendingFramesLeft = frames;
                s.PendingFramesRun = 0;
                AdvancePending(s);
            }
        }

        /// <summary>正常速度：本帧推进一帧。</summary>
        private static void AdvancePending(Slot s)
        {
            if (s.Target == null) return;
            ManualTick(s.Target);
            s.PendingFramesRun++;
            s.PendingFramesLeft--;
            if (s.PendingFramesLeft <= 0 || StepShouldStop(s))
            {
                Request req = s.Pending;
                s.Pending = null;
                SafeReply(req, BuildObs(s, s.Died, Access.ReachedFinish(s.Target), s.PendingFramesRun));
            }
        }

        private static bool StepShouldStop(Slot s)
        {
            if (s.Visible && !ReferenceEquals(Game1.currentMinigame, s.Target)) return true;
            // 训练模式：死了或到终点就立刻停，让 Python 结算
            return s.Training && (s.Died || Access.ReachedFinish(s.Target));
        }

        // ------------------------------------------------------------------ 槽位管理

        /// <summary>训练槽位找一个 MineCart：屏幕上那一局没人用就用它，否则自己 new 一个看不见的。</summary>
        private static bool BindTrainingCart(Slot s, out string error)
        {
            error = null;
            if (Game1.currentMinigame is MineCart onScreen && !ByCart.ContainsKey(onScreen))
            {
                Bind(s, onScreen, visible: true);
                return true;
            }
            if (Game1.currentMinigame == null)
            {
                var mc = new MineCart(0, 3);
                Game1.currentMinigame = mc;
                Bind(s, mc, visible: true);
                return true;
            }
            if (Game1.currentMinigame != null && !(Game1.currentMinigame is MineCart))
            {
                error = "another minigame is running";
                return false;
            }
            // 屏幕上那一局已经被别的槽位用了：自己开一局看不见的
            Bind(s, new MineCart(0, 3), visible: false);
            return true;
        }

        private static void Bind(Slot s, MineCart mc, bool visible)
        {
            s.Target = mc;
            s.Visible = visible;
            ByCart[mc] = s;
        }

        private static void Unbind(Slot s)
        {
            if (s.Target == null) return;
            Access.ButtonState(s.Target) = false;
            s.Target.isJumpPressed = false;
            ByCart.Remove(s.Target);
            s.Target = null;
        }

        private static void Release(int clientId)
        {
            if (!Slots.TryGetValue(clientId, out Slot s)) return;
            if (s.Pending != null) { SafeReply(s.Pending, Error("released")); s.Pending = null; }
            Unbind(s);
            Slots.Remove(clientId);
            if (Slots.Count == 0)
            {
                RestorePauseOption();
            }
        }

        /// <summary>全部释放（回到标题画面时）。</summary>
        public static void ReleaseAll()
        {
            foreach (int id in Slots.Keys.ToList()) Release(id);
        }

        private static void SavePauseOption()
        {
            if (PauseOption != null && _savedPauseOption == null)
            {
                // 训练时你可能切到别的窗口；游戏默认失去焦点就暂停，这里临时关掉，释放时恢复
                _savedPauseOption = (bool)PauseOption.GetValue(Game1.options);
                PauseOption.SetValue(Game1.options, false);
            }
        }

        private static void RestorePauseOption()
        {
            if (PauseOption != null && _savedPauseOption != null)
            {
                PauseOption.SetValue(Game1.options, _savedPauseOption.Value);
                _savedPauseOption = null;
            }
        }

        private static void ApplyConfig(JsonElement b, Slot s)
        {
            if (s != null && b.TryGetProperty("fast", out JsonElement f)) s.Fast = f.GetBoolean();
            if (b.TryGetProperty("mute", out JsonElement m)) MuteWhenFast = m.GetBoolean();
            if (b.TryGetProperty("refill", out JsonElement r)) RefillLives = r.GetBoolean();
            if (s != null && b.TryGetProperty("freeze_pickups", out JsonElement fp)) s.FreezePickups = fp.GetBoolean();
        }

        private static void ManualTick(MineCart mc)
        {
            _totalTime += FrameSeconds;
            var gt = new GameTime(TimeSpan.FromSeconds(_totalTime), TimeSpan.FromTicks(TimeSpan.TicksPerSecond / 60));
            InManualTick = true;
            try { mc.tick(gt); }
            finally { InManualTick = false; }
        }

        // ------------------------------------------------------------------ 观测

        /// <summary>把当前游戏状态打包成 JSON（Python 那边再转成神经网络的输入向量）。</summary>
        private static string BuildObs(Slot s, bool died, bool finished, int frames)
        {
            MineCart mc = s.Target;
            MineCart.MineCartCharacter p = Access.Player(mc);
            float px = p?.position.X ?? 0f;
            float py = p?.position.Y ?? 0f;
            int tile = mc.tileSize > 0 ? mc.tileSize : 16;
            int col0 = (int)Math.Floor(px / tile);

            // 地形：玩家前后若干列，每列可能有 0~多段轨道
            var tracks = new List<object>();
            Dictionary<int, List<MineCart.Track>> all = Access.Tracks(mc);
            if (all != null)
            {
                for (int c = col0 - _config.TilesBehind; c <= col0 + _config.TilesAhead; c++)
                {
                    if (!all.TryGetValue(c, out List<MineCart.Track> list)) continue;
                    foreach (MineCart.Track t in list)
                    {
                        if (t == null || !t.IsActive()) continue;
                        tracks.Add(new object[] { c, t.position.Y, (int)t.trackType });
                    }
                }
            }

            // 障碍/敌人：位置、大小、速度（速度 = 与上一次观测的位置差）
            var ents = new List<object>();
            var pickups = new List<object>();
            var newPrev = new Dictionary<MineCart.Entity, Vector2>();
            double dt = Math.Max(frames, 1) * FrameSeconds;
            List<MineCart.Entity> entities = Access.Entities(mc);
            if (entities != null)
            {
                foreach (MineCart.Entity e in entities)
                {
                    if (e is MineCart.Obstacle o && o.IsActive())
                    {
                        Rectangle r = o.GetBounds();
                        if (r.Right < px - 2 * tile || r.Left > px + (_config.TilesAhead + 1) * tile) continue;
                        float vx = 0f, vy = 0f;
                        if (frames > 0 && s.PrevPos.TryGetValue(e, out Vector2 prev))
                        {
                            vx = (float)((e.position.X - prev.X) / dt);
                            vy = (float)((e.position.Y - prev.Y) / dt);
                        }
                        newPrev[e] = e.position;
                        ents.Add(new object[] { e.GetType().Name, r.X, r.Y, r.Width, r.Height, vx, vy });
                    }
                    else if (e is MineCart.Pickup pk && pk.IsActive())
                    {
                        // 可收集物：金币、水果（进度模式里水果 = 10 金币）
                        Rectangle r = pk.GetBounds();
                        if (r.Right < px - 2 * tile || r.Left > px + (_config.TilesAhead + 1) * tile) continue;
                        pickups.Add(new object[] { e.GetType().Name, r.X, r.Y, r.Width, r.Height });
                    }
                }
            }
            s.PrevPos = newPrev;

            MineCart.GoalIndicator goal = Access.Goal(mc);
            var obs = new Dictionary<string, object>
            {
                ["ok"] = true,
                ["slot"] = s.Id,
                ["visible"] = s.Visible,
                ["state"] = mc.gameState.ToString(),
                ["theme"] = Access.CurrentTheme(mc),
                ["lives"] = Access.LivesLeft(mc),
                ["score"] = Access.Score(mc),
                ["coins"] = Access.CoinCount(mc),
                ["x"] = px,
                ["y"] = py,
                ["vx"] = p?.velocity.X ?? 0f,
                ["vy"] = p?.velocity.Y ?? 0f,
                ["grounded"] = p != null && Access.Grounded(p),
                ["jumping"] = p != null && Access.Jumping(p),
                ["grace"] = p?.jumpGracePeriod ?? 0f,
                ["speed_mult"] = p != null ? Access.SpeedMultiplier(p) : 1f,
                ["jump_buffer"] = p != null ? Access.JumpBuffer(p) : 0f,
                ["float_age"] = p != null ? Access.JumpFloatAge(p) : 0f,   // 起跳后按住了多久（秒）
                ["gravity"] = p?.gravity ?? 0f,                             // 当前累积的重力（空中会越来越大）
                ["jump_pressed"] = mc.isJumpPressed,
                ["respawning"] = Access.RespawnCounter(mc) > 0 || mc.deathTimer > 0f,
                ["screen_left"] = mc.screenLeftBound,
                ["screen_h"] = Access.ScreenHeight(mc),
                ["tile"] = tile,
                ["checkpoint_x"] = mc.checkpointPosition,
                ["goal_x"] = goal != null ? goal.position.X : -1f,
                ["distance"] = Access.DistanceToTravel(mc),
                ["seconds"] = mc.secondsOnThisLevel,
                ["died"] = died,
                ["finished"] = finished,
                ["game_over"] = Access.GameOver(mc),
                ["frames"] = frames,
                ["tracks"] = tracks,
                ["entities"] = ents,
                ["pickups"] = pickups,
            };
            return JsonSerializer.Serialize(obs);
        }

        private static void SafeReply(Request req, string json)
        {
            if (req?.Reply == null) return;
            try { req.Reply(json); }
            catch (Exception ex) { _monitor.Log($"Reply failed: {ex.Message}", LogLevel.Trace); }
        }

        private static string Error(string msg) => JsonSerializer.Serialize(new { ok = false, error = msg });

        private static string GetString(JsonElement b, string name, string def) =>
            b.ValueKind == JsonValueKind.Object && b.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.String ? v.GetString() : def;

        private static int GetInt(JsonElement b, string name, int def) =>
            b.ValueKind == JsonValueKind.Object && b.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : def;

        private static bool GetBool(JsonElement b, string name, bool def) =>
            b.ValueKind == JsonValueKind.Object && b.TryGetProperty(name, out JsonElement v) && (v.ValueKind == JsonValueKind.True || v.ValueKind == JsonValueKind.False) ? v.GetBoolean() : def;
    }
}
