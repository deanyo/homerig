"""Consumers must not confuse an Apple shared-memory estimate with dedicated VRAM or GPU utilisation."""

import io
import json
import runpy
from pathlib import Path

import pytest
from prompt_toolkit.formatted_text import to_formatted_text

from homerig import arbiter, bench, engine, gateway, gpu, mcp_server, remote, setup_wizard, stats, ui

# Keep the real implementation before tests/conftest.py replaces it with a network-safe stub.
read_gpu_state = engine.gpu_state
APPLE = {"name": "Apple M4", "vendor": "apple", "tested": False, "unified": True, "total": 12124,
         "free": 3622, "used": None, "util": None, "temp": None, "power": None}


def unified(free=3622, ours=None):
    return gpu.routing_state({**APPLE, "free": free}, ours or {})


def test_unified_setup_uses_metal_budget(monkeypatch):
    monkeypatch.setattr(gpu, "probe", lambda: APPLE)
    budget, ram = setup_wizard.hardware()
    assert budget == 12124 / 1024
    assert setup_wizard.choose("standard", budget, ram)["orchestrator"]["model"] == "qwen3:8b"


def test_unified_fit_does_not_add_ollama_allocations_to_reclaimable_ram(monkeypatch):
    monkeypatch.setitem(engine.CONFIG["orchestrator"], "vram_mib", 7400)
    monkeypatch.setitem(engine.CONFIG["gpu"], "headroom_mib", 512)
    assert not engine.fits("orchestrator", unified(3622, {"other": 6000}))
    assert engine.fits("orchestrator", unified(8000, {}))
    # Already resident: allow only with enough system headroom and within the working-set budget.
    model = engine.CONFIG["orchestrator"]["model"]
    assert engine.fits("orchestrator", unified(3622, {model: 7400}))
    assert not engine.fits("orchestrator", unified(100, {model: 7400}))
    assert not engine.fits("orchestrator", unified(3622, {model: 12500}))
    # Discrete GPU swapping keeps the existing behaviour.
    assert engine.fits("orchestrator", {"free": 3622, "util": 10, "ours": {"other": 6000}})


def test_unknown_gpu_load_is_not_idle_and_games_still_yield(monkeypatch):
    g = unified(9000)
    verdict = arbiter.assess(g)
    assert verdict["state"] == "unknown" and not verdict["busy"]
    assert not arbiter._load
    monkeypatch.setattr(arbiter, "scan_games", lambda: ["Game"])
    monkeypatch.setitem(arbiter._scan, "at", 0.0)
    assert arbiter.assess(g)["yield"]


def test_gateway_custom_model_does_not_double_count_shared_memory(monkeypatch):
    monkeypatch.setattr(gateway, "model_mib", lambda model: 7000)
    model, reason = gateway.plan("custom-model", unified(3622, {"other": 6000}))
    assert model is None and "shared RAM" in reason


def test_stats_preserves_shared_memory_routing_metadata():
    sampler = object.__new__(stats.Sampler)
    sampler.snap = {"gpu": APPLE, "models": [{"name": "another", "size_vram": 4000 * 2**20}]}
    assert sampler.gpu_state() == unified(3622, {"another": 4000})


def test_ui_and_benchmark_do_not_invent_gpu_usage(tmp_path):
    class FakeSampler:
        snap = {"cpu": 12, "ram_used": 9, "ram_total": 16, "gpu": APPLE, "models": []}

        def gpu_state(self):
            return unified()

    eng = engine.Engine(str(tmp_path))
    text = "".join(t[1] for t in to_formatted_text(ui.toolbar(eng, FakeSampler())()))
    assert "gpu ?" in text and "shared RAM" in text and "None%" not in text
    sampler = bench.Sampler(False)
    sampler.samples = [(None, None)]
    assert sampler.summary() == {}



def test_failed_apple_memory_reading_refuses_normal_routing(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(gpu, "probe", lambda: None)
    g = gpu.routing_state(None, {})
    assert g["free"] is None and g["total"] is None and g["unified"]
    assert not engine.fits("orchestrator", g)
    assert not gateway.plan("custom", g)[0]
    assert "unknown" in gateway.plan("homerig", g)[1]
    monkeypatch.setattr(engine, "gpu_state", lambda: g)
    eng = engine.Engine(str(tmp_path))
    eng.local_only, eng.when_busy = True, "light"
    with pytest.raises(engine.GpuSkipped, match="shared RAM"):
        eng.pick_tier()
    monkeypatch.setattr(gpu, "is_apple_silicon", lambda: False)
    assert gpu.routing_state(None, {}) is None  # unchanged non-Apple fallback


def test_engine_low_shared_memory_without_cloud_refuses(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, "gpu_state", lambda: unified(100))
    eng = engine.Engine(str(tmp_path))
    eng.local_only, eng.when_busy = True, "light"
    with pytest.raises(engine.GpuSkipped, match="not enough shared RAM"):
        eng.pick_tier()


def test_gateway_resident_shared_memory_still_needs_headroom(monkeypatch):
    name = "custom"
    monkeypatch.setattr(gateway, "model_mib", lambda model: 6000)
    monkeypatch.setitem(gateway.CONFIG["gpu"], "headroom_mib", 512)
    assert not gateway.plan(name, unified(200, {name: 6200}))[0]
    assert not gateway.plan(name, unified(1000, {name: 12500}))[0]
    assert gateway.plan(name, unified(1000, {name: 6200}))[0] == name


def test_unknown_load_clears_previous_utilisation_samples():
    arbiter._load.extend([99, 99, 99])
    g = unified(9000)
    assert not arbiter.assess(g)["busy"]
    assert not arbiter._load


def test_health_remote_status_and_doctor_use_honest_apple_readings(monkeypatch, capsys):
    monkeypatch.setattr(gpu, "probe", lambda: APPLE)
    monkeypatch.setattr(gateway, "gpu_state", lambda: unified())
    health = gateway.health()
    assert health["gpu"]["util"] is None and health["gpu"]["used"] is None
    summary = mcp_server.describe(health)
    assert "shared RAM" in summary and "GPU load unavailable" in summary and "None%" not in summary
    monkeypatch.setattr(mcp_server, "request", lambda path, **kw: (200, health if path == "/health" else {}))
    assert remote.status() == 0
    assert "GPU load unavailable" in capsys.readouterr().out
    monkeypatch.setattr(setup_wizard, "cli_checks", lambda cfg: iter(()))
    monkeypatch.setattr(setup_wizard, "ollama_up", lambda: False)
    monkeypatch.setattr(setup_wizard.urllib.request, "urlopen",
                        lambda *a, **kw: (_ for _ in ()).throw(OSError("isolated")))
    assert setup_wizard.doctor(as_json=True) == 1  # Ollama intentionally absent
    result = json.loads(capsys.readouterr().out)
    assert result["gpu"]["used"] is None and result["gpu"]["util"] is None
    check = next(row for row in result["checks"] if row["check"] == "gpu")
    assert check["status"] == "warn" and "Metal budget" in check["detail"]
    assert "GPU load unavailable" in check["detail"]


def test_timeline_with_unknown_usage_does_not_draw_misleading_vram_chart(tmp_path, capsys, monkeypatch):
    import sys
    monkeypatch.setattr(sys, "path", list(sys.path))
    draw = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench" / "timeline.py"))["draw"]
    path = tmp_path / "timeline.jsonl"
    path.write_text('{"t":1,"gpu":"Apple M4","used":null,"total":12124,"util":null,"ours":0}\n', encoding="utf-8")
    draw(path)
    assert "cannot draw a VRAM chart" in capsys.readouterr().out
    assert not path.with_suffix(".svg").exists()



def test_missing_apple_memory_still_tracks_resident_models_for_pause(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(gpu, "probe", lambda: None)
    payload = b'{"models":[{"name":"loaded","size_vram":4294967296}]}'
    monkeypatch.setattr(engine.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(payload))
    g = read_gpu_state()
    assert g["free"] is None and g["ours"] == {"loaded": 4096}
    sampler = object.__new__(stats.Sampler)
    sampler.snap = {"gpu": None, "models": json.loads(payload)["models"]}
    assert sampler.gpu_state() == g
    monkeypatch.setattr(engine, "gpu_state", lambda: g)
    unloaded = []
    monkeypatch.setattr(engine, "unload_except", lambda keep, state: unloaded.extend(state["ours"]))
    monkeypatch.setattr(arbiter, "paused", lambda: "paused")
    eng = engine.Engine(str(tmp_path))
    eng.local_only, eng.when_busy = True, "main"
    with pytest.raises(engine.GpuSkipped, match="paused"):
        eng.pick_tier()
    assert unloaded == ["loaded"]


def test_unknown_memory_refuses_even_when_main_override_selected(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, "is_apple_silicon", lambda: True)
    g = gpu.routing_state(None, {})
    monkeypatch.setattr(engine, "gpu_state", lambda: g)
    monkeypatch.setitem(gateway.CONFIG["gpu"], "when_busy", "main")
    eng = engine.Engine(str(tmp_path))
    eng.local_only, eng.when_busy = True, "main"
    assert not gateway.plan("homerig", g)[0]
    with pytest.raises(engine.GpuSkipped, match="shared RAM availability unknown"):
        eng.pick_tier()
