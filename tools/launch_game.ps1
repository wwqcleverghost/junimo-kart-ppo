# 不用 Stardrop，直接用命令行启动星露谷（SMAPI），加载 Stardrop 当前选中的 mod（RL 配置档）。
# 配合 mod 的 AutoLoadSave 设置，游戏开起来会自动读档，全程不用点鼠标。
#   powershell -File tools\launch_game.ps1            启动并等到存档读好
#   powershell -File tools\launch_game.ps1 -Mute      读好后在 Windows 音量合成器里静音游戏
param([switch]$Mute, [int]$TimeoutMinutes = 6)

$game = 'D:\Steam\steamapps\common\Stardew Valley'
$mods = Join-Path $env:APPDATA 'Stardrop\Data\Selected Mods'
$log = Join-Path $env:APPDATA 'StardewValley\ErrorLogs\SMAPI-latest.txt'

if (Get-Process StardewModdingAPI -ErrorAction SilentlyContinue) { "游戏已经在运行"; exit 1 }

# Stardrop 就是通过这个环境变量告诉 SMAPI 去哪个文件夹找 mod
$env:SMAPI_MODS_PATH = $mods
$start = Get-Date
$p = Start-Process (Join-Path $game 'StardewModdingAPI.exe') -WorkingDirectory $game -PassThru
"已启动 SMAPI（PID $($p.Id)），mod 文件夹：$mods"

while (((Get-Date) - $start).TotalMinutes -lt $TimeoutMinutes) {
    Start-Sleep -Seconds 3
    if ($p.HasExited) { "游戏启动后又退出了"; exit 1 }
    if ((Test-Path $log) -and (Get-Item $log).LastWriteTime -gt $start) {
        $hit = Select-String -Path $log -Pattern 'Context: loaded save' -SimpleMatch
        if ($hit) {
            "存档已读好：" + ($hit[-1].Line -replace '^.*loaded save ', '')
            if ($Mute) { & (Join-Path $PSScriptRoot 'mute_game.ps1') }
            exit 0
        }
    }
}
"等了 $TimeoutMinutes 分钟还没读好存档"; exit 1
