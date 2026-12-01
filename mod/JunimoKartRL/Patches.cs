using System;
using System.Linq;
using System.Reflection;
using HarmonyLib;
using StardewModdingAPI;
using StardewValley;
using StardewValley.Minigames;

namespace JunimoKartRL
{
    /// <summary>
    /// Harmony 补丁：在游戏原函数执行前（Prefix）或执行后（Postfix）插入我们的代码。
    /// Prefix 返回 false 表示“跳过原函数”。
    /// </summary>
    internal static class Patches
    {
        public static void Apply(Harmony harmony, IMonitor monitor)
        {
            harmony.Patch(AccessTools.Method(typeof(MineCart), nameof(MineCart.tick)),
                prefix: new HarmonyMethod(typeof(Patches), nameof(Tick_Prefix)));
            harmony.Patch(AccessTools.Method(typeof(MineCart), nameof(MineCart.UpdateInput)),
                prefix: new HarmonyMethod(typeof(Patches), nameof(UpdateInput_Prefix)));
            harmony.Patch(AccessTools.Method(typeof(MineCart), nameof(MineCart.Die)),
                prefix: new HarmonyMethod(typeof(Patches), nameof(Die_Prefix)),
                postfix: new HarmonyMethod(typeof(Patches), nameof(Die_Postfix)));

            // 静音：只拦截不带 out 参数的 playSound（带 out 的版本游戏要拿到返回的音效对象，拦了会崩）
            foreach (MethodInfo m in typeof(Game1).GetMethods(BindingFlags.Public | BindingFlags.Static)
                         .Where(m => m.Name == "playSound" && m.ReturnType == typeof(bool)
                                     && !m.GetParameters().Any(p => p.ParameterType.IsByRef)))
            {
                harmony.Patch(m, prefix: new HarmonyMethod(typeof(Patches), nameof(PlaySound_Prefix)));
            }

            // 快速模式下每次 reset 都会切换背景音乐，听起来很吵，一并跳过
            harmony.Patch(AccessTools.Method(typeof(MineCart), nameof(MineCart.PlayLevelMusic)),
                prefix: new HarmonyMethod(typeof(Patches), nameof(PlayLevelMusic_Prefix)));

            // 排行榜保护：无尽模式每死一次都会把分数写进酒吧高分榜、触发 Qi 的特殊订单。
            // 训练时会死成千上万次，所以训练模式下跳过；正式模式（attach）照常记录。
            harmony.Patch(AccessTools.Method(typeof(MineCart), nameof(MineCart.submitHighScore)),
                prefix: new HarmonyMethod(typeof(Patches), nameof(SubmitHighScore_Prefix)));

            // 诊断用：冻结金币/水果（碰到了也不吃）。Coin、Fruit 都重写了 Collect，所以三个都要补丁
            foreach (System.Type t in new[] { typeof(MineCart.Pickup), typeof(MineCart.Coin), typeof(MineCart.Fruit) })
            {
                MethodInfo m = AccessTools.DeclaredMethod(t, "Collect");
                if (m != null)
                    harmony.Patch(m, prefix: new HarmonyMethod(typeof(Patches), nameof(Collect_Prefix)));
            }

            // 游戏每次重开关卡都会强制垃圾回收（GC），很慢；快速训练时跳过
            foreach (MethodInfo m in typeof(Utility).GetMethods(BindingFlags.Public | BindingFlags.Static)
                         .Where(m => m.Name == "CollectGarbage"))
            {
                harmony.Patch(m, prefix: new HarmonyMethod(typeof(Patches), nameof(CollectGarbage_Prefix)));
            }
        }

        /// <summary>AI 接管时，游戏自己每帧调用的 tick 被跳过，改由 Controller 手动推进。</summary>
        private static bool Tick_Prefix(MineCart __instance, ref bool __result)
        {
            if (Controller.IsControlling(__instance) && !Controller.InManualTick)
            {
                __result = false;
                return false;
            }
            return true;
        }

        /// <summary>
        /// 原版 UpdateInput 读取键盘/鼠标/手柄。AI 接管时改为读取“虚拟按键”，
        /// 其余逻辑与原版相同（按下 = 起跳，松开 = 结束起跳）。
        /// </summary>
        private static bool UpdateInput_Prefix(MineCart __instance)
        {
            if (!Controller.IsControlling(__instance))
                return true;

            MineCart mc = __instance;
            if (mc.gamePaused)
                return false;

            bool pressed = Controller.VirtualButtonFor(mc);
            ref bool buttonState = ref Access.ButtonState(mc);
            if (pressed == buttonState)
                return false;

            buttonState = pressed;
            MineCart.MineCartCharacter player = Access.Player(mc);
            if (pressed)
            {
                switch (mc.gameState)
                {
                    case MineCart.GameStates.Title:
                        if (mc.pauseBeforeTitleFadeOutTimer == 0f && Access.ScreenDarkness(mc) == 0f && mc.fadeDelta <= 0f)
                            mc.pauseBeforeTitleFadeOutTimer = 0.5f;
                        return false;
                    case MineCart.GameStates.Cutscene:
                        mc.EndCutscene();
                        return false;
                    case MineCart.GameStates.Map:
                        mc.fadeDelta = 1f;
                        return false;
                }
                player?.QueueJump();
                mc.isJumpPressed = true;
            }
            else
            {
                player?.ReleaseJump();
                mc.isJumpPressed = false;
            }
            return false;
        }

        private static void Die_Prefix(MineCart __instance, out bool __state)
        {
            MineCart.MineCartCharacter player = Access.Player(__instance);
            __state = player != null && player.enabled;   // 记录“死之前是不是活着”
            // 无限命：玩家手动开启（jk_infinite on），或者训练时 Python 要求补命（refill=true）
            // 默认训练用真实命数：掉命扣分、命用完 Game Over 扣更多
            // 注意：AI “正式通关”模式（attach）不补命，要凭本事过
            if (Controller.InfiniteLives || (Controller.IsTraining(__instance) && Controller.RefillLives))
            {
                ref int lives = ref Access.LivesLeft(__instance);
                if (lives < 3) lives = 3;
            }
        }

        private static void Die_Postfix(MineCart __instance, bool __state)
        {
            MineCart.MineCartCharacter player = Access.Player(__instance);
            if (__state && player != null && !player.enabled)
                Controller.OnPlayerDied(__instance);
        }

        private static bool Collect_Prefix(MineCart.Entity __instance)
        {
            return !Controller.FreezePickupsFor(Access.EntityGame(__instance));
        }

        private static bool PlaySound_Prefix(ref bool __result)
        {
            if (Controller.Muted)
            {
                __result = false;
                return false;
            }
            return true;
        }

        private static bool SubmitHighScore_Prefix(MineCart __instance)
        {
            return !Controller.IsTraining(__instance);
        }

        private static bool PlayLevelMusic_Prefix()
        {
            return !Controller.Muted;
        }

        private static bool CollectGarbage_Prefix()
        {
            return !Controller.FastMode;
        }
    }
}
