"""A model whose engine died is restarted (ainode/engine/recovery.py)."""

import asyncio
from types import SimpleNamespace

import pytest

from ainode.discovery.instance import InstanceRecord
from ainode.engine import recovery
from ainode.engine.instance_manager import InstanceManager
from ainode.profiles import apply


class Backend:
    def __init__(self):
        self.stopped = False
        self.config = SimpleNamespace(extra_vllm_args=["--max-num-seqs", "16"],
                                      gpu_memory_utilization=0.8)

    def stop(self):
        self.stopped = True

    def logs(self, n=100):
        return "EngineCore died"


def _record(peers=()):
    return InstanceRecord(instance_id="n:m", model="m", head_node_id="n",
                          peer_ips=list(peers), api_port=8000, status="serving")


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setattr("ainode.core.config.AINODE_HOME", tmp_path)
    manager = InstanceManager()
    app = {"instances": manager,
           "config": SimpleNamespace(node_id="n", auto_recover=True)}
    launched = []
    outcome = {"ok": True}

    async def start(app_, entry):
        launched.append(entry)
        if outcome["ok"]:
            manager.add(_record(), Backend())
        return {"ok": outcome["ok"], "error": None if outcome["ok"] else "no room"}

    async def released(**kwargs):
        pass

    monkeypatch.setattr(apply, "_start_llm_entry", start)
    monkeypatch.setattr(apply, "_wait_memory_released", released)
    monkeypatch.setattr("ainode.models.api_routes.save_instance_manifest",
                        lambda app_: None)
    return app, manager, launched, outcome, tmp_path


async def _cycles(watcher, manager, status, count):
    for _ in range(count):
        inst = manager.by_model("m")
        if inst is not None:
            inst.record.status = status
        task = watcher.observe()
        if task is not None:
            await task


def _run(coroutine):
    return asyncio.new_event_loop().run_until_complete(coroutine)


def test_a_crashed_engine_is_restarted_with_its_parameters(setup):
    app, manager, launched, _, home = setup
    old = Backend()
    manager.add(_record(), old)
    watcher = recovery.Recovery(app)

    async def go():
        await _cycles(watcher, manager, "serving", 1)
        await _cycles(watcher, manager, "failed", recovery.FAILED_CYCLES - 1)
        assert launched == []
        await _cycles(watcher, manager, "failed", 1)

    _run(go())
    assert old.stopped and len(launched) == 1
    assert launched[0].extra_vllm_args == ["--max-num-seqs", "16"]
    assert manager.by_model("m").backend is not old
    assert [p.read_text() for p in (home / "logs").glob("crash-*-m.log")] == ["EngineCore died"]


def test_a_launch_that_never_served_is_left_alone(setup):
    app, manager, launched, _, _ = setup
    manager.add(_record(), Backend())
    _run(_cycles(recovery.Recovery(app), manager, "failed", 20))
    assert launched == []


@pytest.mark.parametrize("starts", [True, False])
def test_it_gives_up_after_the_attempts_and_keeps_the_card(setup, starts):
    app, manager, launched, outcome, _ = setup
    manager.add(_record(), Backend())
    watcher = recovery.Recovery(app)
    outcome["ok"] = starts

    async def go():
        await _cycles(watcher, manager, "serving", 1)
        await _cycles(watcher, manager, "failed", 100)

    _run(go())
    assert len(launched) == recovery.MAX_ATTEMPTS
    assert manager.by_model("m") is not None


def test_off_and_unloaded(setup):
    app, manager, launched, _, _ = setup
    manager.add(_record(), Backend())
    watcher = recovery.Recovery(app)

    async def go():
        await _cycles(watcher, manager, "serving", 1)
        app["config"].auto_recover = False
        await _cycles(watcher, manager, "failed", 20)
        app["config"].auto_recover = True
        manager.remove("n:m")
        await _cycles(watcher, manager, "failed", 20)

    _run(go())
    assert launched == []


def test_a_distributed_model_waits_for_its_nodes(setup):
    app, manager, launched, _, _ = setup
    manager.add(_record(peers=["10.0.0.2"]), Backend())
    peer = SimpleNamespace(fabric_ip="10.0.0.2", status="offline", node_id="p")
    app["cluster_state"] = SimpleNamespace(members=lambda: [peer])
    watcher = recovery.Recovery(app)

    async def go():
        await _cycles(watcher, manager, "serving", 1)
        await _cycles(watcher, manager, "failed", 20)
        assert launched == []
        peer.status = "online"
        await _cycles(watcher, manager, "failed", 1)

    _run(go())
    assert [e.node_ids for e in launched] == [["n", "p"]]
