import json

from homerig import gpu

NVIDIA = "NVIDIA GeForce RTX 4080 SUPER, 41, 9830, 16376, 63.5, 212.40\n"
NVIDIA_NA = "NVIDIA GeForce GTX 1650, 12, 1024, 4096, 55, [N/A]\n"

# Shape of `rocm-smi --showproductname --showmeminfo vram --showuse --showtemp --showpower --json`.
ROCM = json.dumps({"card0": {
    "Card Series": "Radeon RX 7900 XTX", "Card SKU": "D70701", "GPU use (%)": "37",
    "Temperature (Sensor edge) (C)": "61.0", "Current Socket Graphics Package Power (W)": "198.0",
    "VRAM Total Memory (B)": str(24 * 2**30), "VRAM Total Used Memory (B)": str(6 * 2**30)}})


def tools(monkeypatch, outputs):
    """Pretend exactly these tools are installed, each printing the given output."""
    monkeypatch.setattr(gpu.shutil, "which", lambda tool: tool if tool in outputs else None)
    monkeypatch.setattr(gpu, "_run", lambda cmd, timeout=5: outputs.get(cmd[0]))


def test_nvidia(monkeypatch):
    tools(monkeypatch, {"nvidia-smi": NVIDIA})
    g = gpu.probe()
    assert g == {"name": "NVIDIA GeForce RTX 4080 SUPER", "util": 41, "used": 9830, "total": 16376, "free": 6546,
                 "temp": 63.5, "power": 212.4, "vendor": "nvidia", "tested": True}


def test_nvidia_without_power_reading(monkeypatch):
    tools(monkeypatch, {"nvidia-smi": NVIDIA_NA})
    g = gpu.probe()
    assert g["power"] is None and g["free"] == 3072


def test_amd_is_marked_untested(monkeypatch):
    tools(monkeypatch, {"rocm-smi": ROCM})
    g = gpu.probe()
    assert g["vendor"] == "amd" and g["tested"] is False
    assert g["name"] == "Radeon RX 7900 XTX"
    assert (g["total"], g["used"], g["free"]) == (24576, 6144, 18432)
    assert (g["util"], g["temp"], g["power"]) == (37, 61.0, 198.0)


def test_no_tools_means_no_gpu(monkeypatch):
    tools(monkeypatch, {})
    assert gpu.probe() is None


def test_garbage_output_falls_through(monkeypatch):
    tools(monkeypatch, {"nvidia-smi": "something went wrong", "rocm-smi": ROCM})
    assert gpu.probe()["vendor"] == "amd"


# Sanitized aggregate readings from a native arm64 M4 (Metal budget rounded to MiB, no machine identifiers).
METAL = '{"name":"Apple M4","unified":true,"budget_bytes":12712935424}'
VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               4509.
Pages active:                           228894.
Pages inactive:                         227314.
Pages speculative:                         487.
Pages wired down:                       123190.
"""


def apple_tools(monkeypatch, metal=METAL, vm_stat=VM_STAT, machine="arm64", system="Darwin"):
    monkeypatch.setattr(gpu.platform, "system", lambda: system)
    monkeypatch.setattr(gpu.platform, "machine", lambda: machine)
    monkeypatch.setattr(gpu.shutil, "which", lambda tool: tool if tool == "vm_stat" else None)
    calls = []

    def run(cmd, timeout=5):
        calls.append((cmd[0], timeout))
        return vm_stat if cmd[0] == "vm_stat" else metal

    monkeypatch.setattr(gpu, "_run", run)
    gpu._metal_budget.cache_clear()
    monkeypatch.setattr(gpu, "_metal_retry_at", 0.0)
    return calls


def test_apple_unified_memory_budget_and_unknown_readings(monkeypatch):
    calls = apple_tools(monkeypatch)
    assert gpu.probe() == {"name": "Apple M4", "vendor": "apple", "tested": False, "unified": True,
                           "total": 12124, "free": 3622, "used": None, "util": None, "temp": None, "power": None}
    # The static Metal query is cached; current memory is sampled on each call.
    assert gpu.probe()["free"] == 3622
    assert len(calls) == 3 and calls[1][0] == calls[2][0] == "vm_stat"
    assert all(0 < timeout <= 5 for _, timeout in calls)


def test_apple_available_is_clamped_to_metal_budget(monkeypatch):
    apple_tools(monkeypatch, vm_stat="Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                                   "Pages free: 1000000.\nPages inactive: 1000000.\n")
    g = gpu.probe()
    assert g["free"] == g["total"] == 12124


def test_apple_probe_does_not_run_on_other_platforms(monkeypatch):
    calls = apple_tools(monkeypatch, system="Linux")
    assert gpu.probe() is None and calls == []
    calls = apple_tools(monkeypatch, machine="x86_64")
    assert gpu.probe() is None and calls == []


def test_apple_missing_or_invalid_telemetry(monkeypatch):
    for metal, vm_stat in [(None, VM_STAT), ("not JSON", VM_STAT), ('{"name":"GPU","unified":false,"budget_bytes":4096}', VM_STAT),
                           (METAL, None), (METAL, "Mach Virtual Memory Statistics: (page size of 0 bytes)\n"
                                                   "Pages free: 1.\nPages inactive: 2.\n"),
                           (METAL, "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 10.\n")]:
        apple_tools(monkeypatch, metal, vm_stat)
        assert gpu.probe() is None



def test_apple_recovers_after_transient_metal_failure(monkeypatch):
    calls = apple_tools(monkeypatch, metal=None)
    now = [100.0]
    monkeypatch.setattr(gpu.time, "monotonic", lambda: now[0])
    original_run = gpu._run
    assert gpu.probe() is None and len(calls) == 1
    now[0] = 102.0
    assert gpu.probe() is None and len(calls) == 1

    def recovered(cmd, timeout=5):
        return original_run(cmd, timeout) if cmd[0] == "vm_stat" else METAL

    monkeypatch.setattr(gpu, "_run", recovered)
    now[0] = 106.0
    assert gpu.probe()["total"] == 12124
