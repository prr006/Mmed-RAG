"""Memory readings for a run record, from the standard library only.

A reading that cannot be taken is ``None``. It is never estimated, and a failed
reading never stops a run.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
from typing import Any

MIB = 1024 * 1024

#: Keeps Windows from flashing a console window for each child process.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _windows_ram() -> tuple[int, int]:
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def _windows_peak(pid: int) -> int:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_uint32,
    ]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel32.OpenProcess(0x1000, 0, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        raise OSError(f"cannot open process {pid}")
    try:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise OSError("K32GetProcessMemoryInfo failed")
        return int(counters.PeakWorkingSetSize)
    finally:
        kernel32.CloseHandle(handle)


def _proc_kib(path: str, field: str) -> int:
    with open(path, encoding="ascii", errors="replace") as handle:
        for line in handle:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    raise OSError(f"{field} not in {path}")


def ram_mib() -> dict[str, int | None]:
    """Total and currently available system memory."""
    try:
        if sys.platform == "win32":
            total, available = _windows_ram()
        else:
            total = _proc_kib("/proc/meminfo", "MemTotal") * 1024
            available = _proc_kib("/proc/meminfo", "MemAvailable") * 1024
    except (OSError, ValueError, AttributeError):
        return {"total": None, "available": None}
    return {"total": total // MIB, "available": available // MIB}


def process_peak_mib(pid: int | None = None) -> int | None:
    """Highest resident memory a process has used so far (this one by default)."""
    pid = os.getpid() if pid is None else pid
    try:
        if sys.platform == "win32":
            return _windows_peak(pid) // MIB
        return _proc_kib(f"/proc/{pid}/status", "VmHWM") // 1024
    except (OSError, ValueError, AttributeError):
        return None


def gpu() -> dict[str, Any] | None:
    """Name, driver and memory of the first NVIDIA GPU, or ``None`` without one."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, creationflags=NO_WINDOW,
        )
        name, driver, total, used = (x.strip() for x in out.stdout.splitlines()[0].split(","))
        return {"name": name, "driver": driver,
                "total_mib": int(total), "used_mib": int(used)}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class MemoryWatch:
    """Samples a child process, the GPU and free RAM until it is stopped."""

    def __init__(self, *, interval_s: float = 2.0) -> None:
        self.interval_s = interval_s
        self.peaks: dict[str, int | None] = {
            "model_server_peak": None, "gpu_used_peak": None, "ram_lowest_available": None,
        }
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, pid: int) -> None:
        self._thread = threading.Thread(target=self._run, args=(pid,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)

    def _keep(self, name: str, value: int | None, pick: Any) -> None:
        if value is not None:
            old = self.peaks[name]
            self.peaks[name] = value if old is None else pick(old, value)

    def _run(self, pid: int) -> None:
        while True:
            card = gpu()
            self._keep("model_server_peak", process_peak_mib(pid), max)
            self._keep("gpu_used_peak", card["used_mib"] if card else None, max)
            self._keep("ram_lowest_available", ram_mib()["available"], min)
            if self._stop.wait(self.interval_s):
                return
