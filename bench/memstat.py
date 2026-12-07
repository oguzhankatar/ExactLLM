# -*- coding: utf-8 -*-
"""Free commit (commit limit minus committed memory) in GB, read with GlobalMemoryStatusEx. Used by the run scripts
to wait before loading a model or starting a batch of workers; no subprocess, so it cannot hang on WMI.
On other systems the available memory is read from /proc/meminfo, or the check is skipped."""
import ctypes
import sys


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def commit_free_gb():
    if sys.platform != "win32":
        try:
            with open("/proc/meminfo") as fh:
                info = {ln.split(":")[0]: ln.split()[1] for ln in fh}
            return int(info["MemAvailable"]) / 2 ** 20
        except (OSError, KeyError, IndexError, ValueError):
            return float("inf")
    m = _MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError("GlobalMemoryStatusEx failed")
    return m.ullAvailPageFile / 2 ** 30


if __name__ == "__main__":
    print(f"{commit_free_gb():.1f}")
