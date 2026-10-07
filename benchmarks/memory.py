"""Process memory sampling for the benchmark harness.

On Windows the working-set size is read through ``GetProcessMemoryInfo``
(no third-party dependency). Elsewhere the sampler degrades to ``tracemalloc``
stats when tracing is enabled, and otherwise reports ``None`` so the harness
records memory as unavailable rather than fabricating a number.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
import threading
import time
from typing import Optional


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def current_rss_bytes() -> Optional[int]:
    """Return the current process memory usage in bytes, or None if unsupported."""
    if sys.platform == "win32":
        try:
            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            psapi = ctypes.windll.psapi.GetProcessMemoryInfo
            psapi.restype = ctypes.c_int
            psapi.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), ctypes.wintypes.DWORD]
            kernel32 = ctypes.windll.kernel32.GetCurrentProcess
            kernel32.restype = ctypes.c_void_p
            handle = kernel32()
            ok = psapi(handle, ctypes.byref(counters), counters.cb)
            return int(counters.WorkingSetSize) if ok else None
        except Exception:  # pragma: no cover - defensive.
            return None
    import tracemalloc

    if tracemalloc.is_tracing():
        return int(tracemalloc.get_traced_memory()[0])
    return None


class MemorySampler:
    """Sample the process RSS on a background thread and report the peak delta.

    ``start()`` records the baseline; ``stop()`` returns the peak growth in
    bytes during the sampled window. The sampler is restartable.
    """

    def __init__(self, interval: float = 0.02) -> None:
        self._interval = max(0.005, interval)
        self._baseline: Optional[int] = None
        self._peak: int = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start(self) -> None:
        self._baseline = current_rss_bytes()
        self._peak = 0
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample, daemon=True, name="mem-sampler")
        self._thread.start()

    def stop(self) -> Optional[int]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._baseline is None:
            return None
        return max(0, self._peak - self._baseline)

    def _sample(self) -> None:
        while not self._stop.is_set():
            value = current_rss_bytes()
            if value is not None:
                self._peak = max(self._peak, value)
            time.sleep(self._interval)