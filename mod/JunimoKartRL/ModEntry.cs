using System;
using HarmonyLib;
using StardewModdingAPI;
using StardewModdingAPI.Events;
using StardewValley;
using StardewValley.Minigames;

namespace JunimoKartRL
{
    public sealed class ModConfig
    {
        /// <summary>本地端口，Python 连接这个端口。</summary>
        public int Port { get; set; } = 5555;
        /// <summary>快速模式下，每帧画面最多花多少毫秒跑模拟（越大越快，但游戏画面越卡）。</summary>
        public double FastBudgetMs { get; set; } = 30;
        /// <summary>观测里包含玩家前方多少列轨道。</summary>
        public int TilesAhead { get; set; } = 24;
        /// <summary>观测里包含玩家身后多少列轨道。</summary>
        public int TilesBehind { get; set; } = 2;
        /// <summary>
        /// 游戏一到标题画面就自动读这个存档（存档文件夹名，例如 MyFarm_123456789）。留空 = 不自动读。
        /// 这样重启游戏（比如更新 mod 后）不用人在电脑前点“加载”。
        /// </summary>
        public string AutoLoadSave { get; set; } = "";
    }

    /// <summary>SMAPI 加载 mod 时从这里开始。</summary>
    public sealed class ModEntry : Mod
    {
        private Server _server;
        private ModConfig _config;
        private bool _autoLoadDone;
        private int _titleTicks;

        public override void Entry(IModHelper helper)
        {
            ModConfig config = helper.ReadConfig<ModConfig>();
            _config = config;
            Controller.Init(Monitor, config);

            Patches.Apply(new Harmony(ModManifest.UniqueID), Monitor);

            _server = new Server(config.Port, Monitor);
            _server.Start();

            helper.Events.GameLoop.UpdateTicked += (_, _) => { TryAutoLoad(); Controller.Update(_server); };
            helper.Events.GameLoop.ReturnedToTitle += (_, _) => Controller.ReleaseAll();

            helper.ConsoleCommands.Add("jk_start", "直接打开 Junimo Kart（进度模式），不用去酒吧。", (_, _) => StartGame());
            helper.ConsoleCommands.Add("jk_infinite", "开关无限命（给人玩用）。用法：jk_infinite on|off", (_, args) => ToggleInfinite(args));
            helper.ConsoleCommands.Add("jk_status", "查看 RL 桥接状态。", (_, _) => Status());
        }

        /// <summary>标题画面停留约 2 秒后，自动读取配置里的存档（只做一次）。</summary>
        private void TryAutoLoad()
        {
            if (_autoLoadDone || string.IsNullOrWhiteSpace(_config.AutoLoadSave) || Context.IsWorldReady)
                return;
            if (!(Game1.activeClickableMenu is StardewValley.Menus.TitleMenu))
            {
                _titleTicks = 0;
                return;
            }
            if (++_titleTicks < 120)
                return;
            _autoLoadDone = true;
            string save = _config.AutoLoadSave.Trim();
            Monitor.Log($"自动读取存档 {save} …", LogLevel.Info);
            try
            {
                SaveGame.Load(save);
                Game1.exitActiveMenu();
            }
            catch (Exception ex)
            {
                Monitor.Log($"自动读档失败：{ex.Message}", LogLevel.Error);
            }
        }

        private void StartGame()
        {
            if (!Context.IsWorldReady) { Monitor.Log("先读取一个存档。", LogLevel.Warn); return; }
            if (Game1.currentMinigame != null) { Monitor.Log("已经在小游戏里了。", LogLevel.Warn); return; }
            Game1.currentMinigame = new MineCart(0, 3);
            Monitor.Log("Junimo Kart 已打开。", LogLevel.Info);
        }

        private void ToggleInfinite(string[] args)
        {
            if (args.Length > 0)
                Controller.InfiniteLives = args[0].Equals("on", StringComparison.OrdinalIgnoreCase);
            else
                Controller.InfiniteLives = !Controller.InfiniteLives;
            Monitor.Log($"无限命：{(Controller.InfiniteLives ? "开" : "关")}", LogLevel.Info);
        }

        private void Status()
        {
            Monitor.Log(
                $"active={Controller.Active} slots={Controller.SlotCount} fast={Controller.FastMode} " +
                $"infinite_lives={Controller.InfiniteLives} in_minigame={Game1.currentMinigame is MineCart}",
                LogLevel.Info);
        }

        protected override void Dispose(bool disposing)
        {
            _server?.Dispose();
            base.Dispose(disposing);
        }
    }
}
