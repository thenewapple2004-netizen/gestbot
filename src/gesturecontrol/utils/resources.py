"""Memory and processor use on Windows, without extra dependencies."""

from __future__ import annotations

import ctypes
from ctypes import wintypes


class _Counters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                *((name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage"))]


def memory_mb() -> dict:
    """Current and peak working set. None if Windows does not answer."""
    counters = _Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters),
                                          counters.cb):
        return {"current": None, "peak": None}
    return {"current": round(counters.WorkingSetSize / 2**20, 1),
            "peak": round(counters.PeakWorkingSetSize / 2**20, 1)}


def _kernel():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.c_void_p] * 4
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    return kernel


def _seconds(filetime: wintypes.FILETIME) -> float:
    return ((filetime.dwHighDateTime << 32) + filetime.dwLowDateTime) / 1e7


def process_usage(pid: int) -> dict:
    """Processor seconds used and working set of another process. None if refused."""
    kernel = _kernel()
    handle = kernel.OpenProcess(0x1000, False, pid)  # query limited information
    if not handle:
        return {"cpu_seconds": None, "memory_mb": None}
    try:
        times = [wintypes.FILETIME() for _ in range(4)]  # created, exited, kernel, user
        counters = _Counters()
        counters.cb = ctypes.sizeof(counters)
        cpu = memory = None
        if kernel.GetProcessTimes(handle, *(ctypes.byref(x) for x in times)):
            cpu = _seconds(times[2]) + _seconds(times[3])
        if kernel.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            memory = round(counters.WorkingSetSize / 2**20, 1)
        return {"cpu_seconds": cpu, "memory_mb": memory}
    finally:
        kernel.CloseHandle(handle)


def system_times() -> tuple[float, float]:
    """(busy, total) processor seconds of the whole computer since it started."""
    idle, kernel_time, user = (wintypes.FILETIME() for _ in range(3))
    ctypes.WinDLL("kernel32").GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel_time), ctypes.byref(user))
    total = _seconds(kernel_time) + _seconds(user)  # kernel time includes idle time
    return total - _seconds(idle), total
