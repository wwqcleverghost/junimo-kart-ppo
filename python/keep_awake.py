"""训练期间不让电脑自动睡眠（不改系统设置，进程退出就恢复）。训练进程结束后自己退出。

    python keep_awake.py <训练进程的 PID>
注意：合上笔记本盖子或手动点“睡眠”仍然会睡。
"""
import ctypes
import sys
import time

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
PROCESS_QUERY_LIMITED_INFORMATION, STILL_ACTIVE = 0x1000, 259
k32 = ctypes.windll.kernel32


def alive(pid: int) -> bool:
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
    k32.CloseHandle(h)
    return bool(ok) and code.value == STILL_ACTIVE


pid = int(sys.argv[1])
if not alive(pid):
    sys.exit(f"进程 {pid} 不存在")
k32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
print(f"已阻止自动睡眠（盯着训练进程 {pid}），训练结束后自动恢复", flush=True)
while alive(pid):
    time.sleep(30)
k32.SetThreadExecutionState(ES_CONTINUOUS)
print("训练已结束，恢复正常睡眠设置", flush=True)
