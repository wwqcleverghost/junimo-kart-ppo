# 静音 / 取消静音星露谷（只改 Windows 音量合成器里这个程序的音量，不改游戏设置）
#   powershell -File tools\mute_game.ps1          静音
#   powershell -File tools\mute_game.ps1 -Unmute  取消静音
param([switch]$Unmute)

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator {
    int NotImpl1();
    int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice ppDevice);
}
[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice {
    int Activate(ref Guid iid, int dwClsCtx, IntPtr pActivationParams, [MarshalAs(UnmanagedType.IUnknown)] out object ppInterface);
}
[Guid("77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioSessionManager2 {
    int NotImpl1(); int NotImpl2();
    int GetSessionEnumerator(out IAudioSessionEnumerator SessionEnum);
}
[Guid("E2F5BB11-0570-40CA-ACDD-3AA01277DEE8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioSessionEnumerator {
    int GetCount(out int SessionCount);
    int GetSession(int SessionCount, out IAudioSessionControl2 Session);
}
[Guid("bfb7ff88-7239-4fc9-8fa2-07c950be9c6d"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioSessionControl2 {
    int NotImpl0(); int NotImpl1(); int NotImpl2(); int NotImpl3(); int NotImpl4();
    int NotImpl5(); int NotImpl6(); int NotImpl7(); int NotImpl8();   // IAudioSessionControl：9 个方法
    int NotImpl9(); int NotImpl10();                                    // GetSessionIdentifier / GetSessionInstanceIdentifier
    int GetProcessId(out uint pRetVal);
}
[Guid("87CE5498-68D6-44E5-9215-6DA47EF883D8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface ISimpleAudioVolume {
    int SetMasterVolume(float fLevel, ref Guid EventContext);
    int GetMasterVolume(out float pfLevel);
    int SetMute(bool bMute, ref Guid EventContext);
    int GetMute(out bool pbMute);
}
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
class MMDeviceEnumeratorComObject { }

public static class AppMute {
    public static int Set(uint pid, bool mute) {
        var en = (IMMDeviceEnumerator)(new MMDeviceEnumeratorComObject());
        IMMDevice dev; en.GetDefaultAudioEndpoint(0, 1, out dev);
        Guid iid = typeof(IAudioSessionManager2).GUID; object o;
        dev.Activate(ref iid, 23, IntPtr.Zero, out o);
        var mgr = (IAudioSessionManager2)o;
        IAudioSessionEnumerator se; mgr.GetSessionEnumerator(out se);
        int n; se.GetCount(out n); int hit = 0;
        for (int i = 0; i < n; i++) {
            IAudioSessionControl2 ctl; se.GetSession(i, out ctl);
            uint p; ctl.GetProcessId(out p);
            if (p == pid) {
                var vol = (ISimpleAudioVolume)ctl; Guid g = Guid.Empty;
                vol.SetMute(mute, ref g); hit++;
            }
        }
        return hit;
    }
}
'@

$procs = Get-Process -Name StardewModdingAPI, "Stardew Valley" -ErrorAction SilentlyContinue
if (-not $procs) { Write-Output "游戏没在运行"; exit 1 }
foreach ($p in $procs) {
    $n = [AppMute]::Set([uint32]$p.Id, -not $Unmute)
    $state = if ($Unmute) { "取消静音" } else { "静音" }
    Write-Output "$($p.ProcessName) (PID $($p.Id))：$state $n 个音频会话"
}
