# Wait for the next checkpoint (or not, with -NoWait), stop the current run, restart from the newest checkpoint.
param([string]$ExtraArgs = "", [switch]$NoWait, [string]$PpoDir = "runs\ppo_v2",
      [string]$Python = "$env:USERPROFILE\.conda\envs\jkrl\python.exe")
$dir = $PSScriptRoot          # the python/ folder this script lives in
$py = $Python
$ppo = Join-Path $dir $PpoDir
function Get-LatestStep { (Get-ChildItem $ppo -Filter 'ppo_*_steps.zip' | ForEach-Object { [int]($_.Name -replace '\D','') } | Measure-Object -Maximum).Maximum }
$start = Get-LatestStep
if ($NoWait) {
    $step = $start
} else {
    $t0 = Get-Date
    while ((Get-LatestStep) -eq $start -and ((Get-Date) - $t0).TotalMinutes -lt 8) { Start-Sleep -Seconds 2 }
    $step = Get-LatestStep
    if ($step -eq $start) { "no new checkpoint appeared; not restarting"; exit 1 }
}
Start-Sleep -Seconds 3
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'train.py|keep_awake.py' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force; "stopped $($_.ProcessId)" }
Start-Sleep -Seconds 3
try { Add-Content -Path (Join-Path $dir 'runs\train_night.log') -Value "=== $(Get-Date -Format HH:mm) restart from $PpoDir $step : $ExtraArgs ===" -Encoding UTF8 -ErrorAction Stop } catch { }
$env:PYTHONIOENCODING = 'utf-8'
$cmdline = "/c cd /d $dir && $py -u train.py --resume $PpoDir\ppo_${step}_steps.zip --out $PpoDir --steps 300000000 --device cpu --threads 1 --normal-priority --no-demo $ExtraArgs >> runs\train_night.log 2>&1"
$p = Start-Process cmd -ArgumentList $cmdline -WindowStyle Hidden -PassThru
"restarted from $PpoDir\ppo_${step}_steps.zip, wrapper PID $($p.Id)"
Start-Process $py -ArgumentList "-u", (Join-Path $dir 'keep_awake.py'), $p.Id -WorkingDirectory $dir -WindowStyle Hidden
"keep-awake watching PID $($p.Id)"
