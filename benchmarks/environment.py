"""Hardware/environment capture so every benchmark result is reproducible in context."""

from __future__ import annotations

import os
import platform
import sys
import ctypes
import ctypes.wintypes
from typing import Any, Dict


def _total_ram_bytes() -> int:
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.wintypes.DWORD),
                ("dwMemoryLoad", ctypes.wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
    except Exception:  # pragma: no cover - non-Windows fallback path.
        pass
    return 0


def _cpu_name() -> str:
    if sys.platform == "win32":
        import subprocess

        try:
            output = subprocess.run(
                ["wmic", "cpu", "get", "name"], capture_output=True, text=True, timeout=10
            ).stdout
            lines = [line.strip() for line in output.splitlines() if line.strip()]
            return lines[1] if len(lines) > 1 else platform.processor()
        except Exception:
            return platform.processor()
    return platform.processor()


def capture_environment() -> Dict[str, Any]:
    """Return a dict describing the hardware and software the benchmark ran on."""
    environment: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "processor": _cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "total_ram_bytes": _total_ram_bytes(),
        "cwd": os.getcwd(),
    }
    for name in (
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
        "seaborn",
        "pyarrow",
        "reportlab",
        "pypdf",
        "streamlit",
        "sqlalchemy",
        "openai",
    ):
        try:
            module = __import__(name)
            environment[name] = getattr(module, "__version__", "unknown")
        except Exception:
            environment[name] = None
    return environment