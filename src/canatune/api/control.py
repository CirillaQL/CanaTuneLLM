"""State and Canary control endpoints under `/canatune`."""

import asyncio
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter
from pydantic import BaseModel

if TYPE_CHECKING:
    from canatune.service import Runtime


class CanaryRequest(BaseModel):
    # "full", "relocate", "recheck", "verify", "abort" or "full_effort"
    action: str


def create_control_router(runtime: "Runtime") -> APIRouter:
    router = APIRouter(prefix="/canatune")
    background: set[asyncio.Task] = set()  # keep forced full-effort entries alive

    @router.get("/state")
    async def state() -> dict[str, Any]:
        return {
            "router": runtime.router.state(),
            "controller": runtime.controller.state(),
            "canary": runtime.canary.state(),
            "lengths": runtime.lengths.summary().__dict__,
        }

    @router.get("/tiers")
    async def tiers() -> dict[str, Any]:
        table = runtime.tiers.table
        return {
            "max_point": runtime.tiers.max_point.key(),
            "table": None if table is None else table.to_json(),
        }

    @router.get("/risk")
    async def risk() -> dict[str, Any]:
        return {
            "table": runtime.router.table.to_json(),
            "exploration_queue": runtime.router.table.exploration_candidates(
                runtime.router.settings.theta
            )[:50],
        }

    @router.post("/canary")
    async def canary(request: CanaryRequest) -> dict[str, Any]:
        """Start an experiment now (start conditions still apply) or abort one.

        "abort" cancels the experiment only: the Canary returns at its tier.
        "full_effort" takes the path of production pressure instead (all groups at MAX,
        baseline routing, experiment aborted, Canary reclaimed after its drain check).
        It returns at once; the drain can take seconds (the "full_effort" control_mode
        and "canary_abort" events carry reason "api_interrupt")."""
        if request.action == "full_effort":
            if runtime.router.settings.overload != "best_effort":
                return {"ok": False, "reason": "full effort needs router.overload=best_effort"}
            running = runtime.canary.running
            task = asyncio.create_task(runtime.controller.force_full_effort("api_interrupt"))
            background.add(task)
            task.add_done_callback(background.discard)
            return {"ok": True, "experiment_running": running}
        if request.action == "abort":
            runtime.canary.abort("api")
            return {"ok": True}
        if request.action in ("full", "relocate", "recheck", "verify"):
            ok, reason = runtime.canary.request(request.action, "api")
            return {"ok": ok, "reason": reason}
        return {
            "ok": False,
            "reason": "action must be full, relocate, recheck, verify, abort or full_effort",
        }

    return router
