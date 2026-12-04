"""POST /canatune/canary actions, against a stand-in runtime."""

import asyncio
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from canatune.api.control import create_control_router


def client(overload: str):
    calls = []

    async def force_full_effort(reason):
        calls.append(("full_effort", reason))
        await asyncio.sleep(0)
        return True

    runtime = SimpleNamespace(
        router=SimpleNamespace(settings=SimpleNamespace(overload=overload)),
        controller=SimpleNamespace(force_full_effort=force_full_effort),
        canary=SimpleNamespace(running=True, abort=lambda reason: calls.append(("abort", reason)),
                               request=lambda action, reason: (True, "ok")),
    )
    app = FastAPI()
    app.include_router(create_control_router(runtime))
    return TestClient(app), calls


def test_full_effort_action_enters_through_the_controller():
    c, calls = client("best_effort")
    with c:
        reply = c.post("/canatune/canary", json={"action": "full_effort"}).json()
    assert reply == {"ok": True, "experiment_running": True}
    assert calls == [("full_effort", "api_interrupt")]  # not the bare abort


def test_full_effort_action_refused_without_best_effort():
    c, calls = client("serve")
    reply = c.post("/canatune/canary", json={"action": "full_effort"}).json()
    assert reply["ok"] is False and calls == []


def test_abort_action_unchanged():
    c, calls = client("best_effort")
    assert c.post("/canatune/canary", json={"action": "abort"}).json() == {"ok": True}
    assert calls == [("abort", "api")]
