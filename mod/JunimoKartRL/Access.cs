using System.Collections.Generic;
using HarmonyLib;
using StardewValley.Minigames;

namespace JunimoKartRL
{
    /// <summary>
    /// 访问 MineCart（Junimo Kart 的类）里的私有字段。
    /// 游戏把很多变量设成 private，正常代码读不到；
    /// FieldRefAccess 用反射生成一个“引用”，读写速度和普通字段几乎一样。
    /// </summary>
    internal static class Access
    {
        // ---- MineCart（整个小游戏）的私有字段 ----
        public static readonly AccessTools.FieldRef<MineCart, MineCart.MineCartCharacter> Player =
            AccessTools.FieldRefAccess<MineCart, MineCart.MineCartCharacter>("player");
        public static readonly AccessTools.FieldRef<MineCart, int> LivesLeft =
            AccessTools.FieldRefAccess<MineCart, int>("livesLeft");
        public static readonly AccessTools.FieldRef<MineCart, int> CurrentTheme =
            AccessTools.FieldRefAccess<MineCart, int>("currentTheme");
        public static readonly AccessTools.FieldRef<MineCart, int> GameMode =
            AccessTools.FieldRefAccess<MineCart, int>("gameMode");
        public static readonly AccessTools.FieldRef<MineCart, Dictionary<int, List<MineCart.Track>>> Tracks =
            AccessTools.FieldRefAccess<MineCart, Dictionary<int, List<MineCart.Track>>>("_tracks");
        public static readonly AccessTools.FieldRef<MineCart, List<MineCart.Entity>> Entities =
            AccessTools.FieldRefAccess<MineCart, List<MineCart.Entity>>("_entities");
        public static readonly AccessTools.FieldRef<MineCart, bool> ReachedFinish =
            AccessTools.FieldRefAccess<MineCart, bool>("reachedFinish");
        public static readonly AccessTools.FieldRef<MineCart, bool> GameOver =
            AccessTools.FieldRefAccess<MineCart, bool>("gameOver");
        public static readonly AccessTools.FieldRef<MineCart, int> RespawnCounter =
            AccessTools.FieldRefAccess<MineCart, int>("respawnCounter");
        public static readonly AccessTools.FieldRef<MineCart, int> DistanceToTravel =
            AccessTools.FieldRefAccess<MineCart, int>("distanceToTravel");
        public static readonly AccessTools.FieldRef<MineCart, int> Score =
            AccessTools.FieldRefAccess<MineCart, int>("score");
        public static readonly AccessTools.FieldRef<MineCart.Entity, MineCart> EntityGame =
            AccessTools.FieldRefAccess<MineCart.Entity, MineCart>("_game");
        public static readonly AccessTools.FieldRef<MineCart, int> CoinCount =
            AccessTools.FieldRefAccess<MineCart, int>("coinCount");
        public static readonly AccessTools.FieldRef<MineCart, int> ScreenHeight =
            AccessTools.FieldRefAccess<MineCart, int>("screenHeight");
        public static readonly AccessTools.FieldRef<MineCart, float> ScreenDarkness =
            AccessTools.FieldRefAccess<MineCart, float>("screenDarkness");
        public static readonly AccessTools.FieldRef<MineCart, bool> ButtonState =
            AccessTools.FieldRefAccess<MineCart, bool>("_buttonState");
        public static readonly AccessTools.FieldRef<MineCart, MineCart.GoalIndicator> Goal =
            AccessTools.FieldRefAccess<MineCart, MineCart.GoalIndicator>("_goalIndicator");

        // ---- 矿车角色（MineCartCharacter）的 protected 字段 ----
        public static readonly AccessTools.FieldRef<MineCart.MineCartCharacter, bool> Grounded =
            AccessTools.FieldRefAccess<MineCart.MineCartCharacter, bool>("_grounded");
        public static readonly AccessTools.FieldRef<MineCart.MineCartCharacter, bool> Jumping =
            AccessTools.FieldRefAccess<MineCart.MineCartCharacter, bool>("_jumping");
        public static readonly AccessTools.FieldRef<MineCart.MineCartCharacter, float> SpeedMultiplier =
            AccessTools.FieldRefAccess<MineCart.MineCartCharacter, float>("_speedMultiplier");
        public static readonly AccessTools.FieldRef<MineCart.MineCartCharacter, float> JumpBuffer =
            AccessTools.FieldRefAccess<MineCart.MineCartCharacter, float>("_jumpBuffer");
        // 起跳后按住了多久：前 0.1 秒全速上升，之后开始减速。决定“再按下去还能升多高”
        public static readonly AccessTools.FieldRef<MineCart.MineCartCharacter, float> JumpFloatAge =
            AccessTools.FieldRefAccess<MineCart.MineCartCharacter, float>("_jumpFloatAge");
    }
}
