"""GPU probes, one per vendor. The first backend whose tool is installed and answers wins.

probe() returns None (no supported GPU found) or a dict:
  name, vendor, tested, total/used/free (MiB), util (%), temp (°C or None), power (W or None)

Apple Silicon also reports unified=True: total is the recommended Metal working-set budget,
free is an estimate of available shared RAM capped at that budget, and used/util are unknown (None).

Only backends marked tested=True have been checked on real hardware. docs/hardware.md lists what has been
tested and explains how to add or test a backend.
"""

import json
import platform
import re
import shutil
import subprocess
import sys
import time
from functools import lru_cache


def _run(cmd, timeout=5):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return p.stdout if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _number(value):
    """float from tool output such as '63', '212.4 W' or '[N/A]'; None if there's no number."""
    try:
        return float(str(value).split()[0].strip("[]"))
    except (ValueError, IndexError):
        return None


def nvidia():
    out = _run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits"])
    if not out:
        return None
    try:
        name, util, used, total, temp, power = [x.strip() for x in out.splitlines()[0].split(",")]
        used, total = int(used), int(total)
    except ValueError:
        return None
    return {"name": name, "util": int(_number(util) or 0), "used": used, "total": total, "free": total - used,
            "temp": _number(temp), "power": _number(power)}


def amd():
    """AMD on Linux through ROCm. Written from rocm-smi's documented JSON output; not yet tested on real hardware."""
    out = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showuse", "--showtemp", "--showpower",
                "--json"])
    if not out:
        return None
    try:
        card = next(v for k, v in json.loads(out).items() if k.startswith("card"))
        total = int(card["VRAM Total Memory (B)"]) // 2**20
        used = int(card["VRAM Total Used Memory (B)"]) // 2**20
    except (ValueError, KeyError, StopIteration, TypeError):
        return None
    pick = lambda word: next((_number(v) for k, v in card.items() if word in k.lower()), None)  # noqa: E731
    return {"name": card.get("Card Series") or card.get("Card series") or card.get("Card SKU") or "AMD GPU",
            "util": int(pick("gpu use") or 0), "used": used, "total": total, "free": total - used,
            "temp": pick("temperature"), "power": pick("power")}


# Call the documented Metal APIs in a short-lived subprocess. ctypes needs no PyObjC,
# Xcode, sudo or additional packages. A stalled graphics driver cannot hang the caller.
# currentAllocatedSize only describes this device in the querying process, not the
# system's GPU allocations, so we deliberately don't use it.
_METAL_QUERY = """
import ctypes
import json

metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
metal.MTLCreateSystemDefaultDevice.argtypes = []
metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
objc.sel_registerName.argtypes = [ctypes.c_char_p]
objc.sel_registerName.restype = ctypes.c_void_p

def message(obj, selector, result):
    send = ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    return send(obj, objc.sel_registerName(selector))

device = metal.MTLCreateSystemDefaultDevice()
if device and message(device, b"hasUnifiedMemory", ctypes.c_bool):
    name = message(device, b"name", ctypes.c_void_p)
    budget = message(device, b"recommendedMaxWorkingSetSize", ctypes.c_uint64)
    if name and budget:
        text = message(name, b"UTF8String", ctypes.c_char_p)
        if text:
            print(json.dumps({"name": text.decode("utf-8"), "unified": True, "budget_bytes": budget}))
"""


_metal_retry_at = 0.0


@lru_cache(maxsize=1)
def _metal_budget():
    """Static GPU name and Metal recommended working-set budget, not physical RAM or free VRAM."""
    out = _run([sys.executable, "-I", "-S", "-c", _METAL_QUERY], timeout=5)
    try:
        data = json.loads(out or "")
        name, size = data["name"], data["budget_bytes"]
        if data["unified"] is not True or not isinstance(name, str) or not name or type(size) is not int or size < 2**20:
            raise ValueError("unavailable Metal budget")
        return name, size // 2**20
    except (ValueError, TypeError, KeyError):
        # lru_cache only caches successful calls. Retry a transient failure later.
        raise ValueError("unavailable Metal budget")


def _available_shared_mib(out):
    """Estimate reclaimable shared RAM, as free + inactive pages; never claim GPU allocations."""
    if not out:
        return None
    size = re.findall(r"page size of (\d+) bytes", out)
    free = re.findall(r"^Pages free:\s+(\d+)\.\s*$", out, re.M)
    inactive = re.findall(r"^Pages inactive:\s+(\d+)\.\s*$", out, re.M)
    if len(size) != 1 or len(free) != 1 or len(inactive) != 1:
        return None
    try:
        page = int(size[0])
        if page <= 0:
            return None
        return (int(free[0]) + int(inactive[0])) * page // 2**20
    except ValueError:
        return None


def is_apple_silicon():
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def apple():
    """Native Apple Silicon: estimate shared memory headroom; no rootless global load/VRAM reading."""
    global _metal_retry_at
    if not is_apple_silicon() or time.monotonic() < _metal_retry_at:
        return None
    try:
        name, total = _metal_budget()
    except ValueError:
        _metal_retry_at = time.monotonic() + 5
        return None
    available = _available_shared_mib(_run(["vm_stat"], timeout=2))
    if available is None:
        return None
    return {"name": name, "total": total, "free": min(available, total), "unified": True,
            "used": None, "util": None, "temp": None, "power": None}


def routing_state(g, ours):
    """The routing engines need to distinguish shared RAM from dedicated VRAM."""
    if g is None:
        # We know the Mac uses shared memory, but can't safely size a model without a memory reading.
        return {"free": None, "util": None, "ours": ours, "unified": True, "total": None} if is_apple_silicon() else None
    state = {"free": g["free"], "util": g["util"], "ours": ours}
    if g.get("unified"):
        state.update(unified=True, total=g["total"])
    return state


def swap_room(g):
    # Free + inactive shared RAM can already include reclaimable model pages;
    # don't count the model server's reported size_vram a second time.
    return g["free"] if g.get("unified") else g["free"] + sum(g["ours"].values())


def free_text(g):
    if g.get("unified"):
        return (f"{g['free'] / 1024:.1f} GB shared RAM available (estimate)" if g["free"] is not None
                else "shared RAM availability unknown")
    return f"{g['free'] / 1024:.1f} GB VRAM free"


def unified_summary(g):
    return f"{free_text(g)}, {g['total'] / 1024:.1f} GB Metal budget; GPU load unavailable"


# (vendor, tool that must be on PATH, probe, tested on real hardware)
BACKENDS = [
    ("nvidia", "nvidia-smi", nvidia, True),
    ("amd", "rocm-smi", amd, False),
    ("apple", "vm_stat", apple, False),
]


def probe():
    for vendor, tool, fn, tested in BACKENDS:
        if shutil.which(tool):
            result = fn()
            if result:
                return {**result, "vendor": vendor, "tested": tested}
    return None
