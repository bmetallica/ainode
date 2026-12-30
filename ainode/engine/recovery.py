"""Restart a model whose engine died while it was serving.

An engine that crashed stayed FAILED until somebody unloaded it and applied the
profile again. This does those two steps for that one model, with the
parameters it was running with.

Limits, all deliberate:

- Only an engine that had been serving. A launch that never came up is a
  configuration problem, and repeating it hides it.
- ``MAX_ATTEMPTS`` per ``WINDOW_SECONDS``. After that it stays FAILED.
- A distributed model only with all of its nodes online, on the same nodes.
  Never re-planned for fewer (see "Losing a member node" in AGENTS.md).
- ``auto_recover: false`` in the config turns it off.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

#: Sync cycles (5 s each) an instance has to stay failed. One lost probe is not
#: a crash.
FAILED_CYCLES = 6
MAX_ATTEMPTS = 3
WINDOW_SECONDS = 3600.0
#: Crash logs kept in AINODE_HOME/logs.
KEEP_CRASH_LOGS = 10


@dataclass
class _Watch:
    backend: object
    served: bool = False
    failed_cycles: int = 0
    attempts: List[float] = field(default_factory=list)
    gave_up: bool = False


class Recovery:
    def __init__(self, app):
        self.app = app
        self._watches: Dict[str, _Watch] = {}
        self._task: Optional[asyncio.Task] = None
        self._busy_model = ""

    def observe(self) -> Optional[asyncio.Task]:
        """Called once per sync cycle, after the instance statuses are set.
        Returns the restart task when this call started one."""
        manager = self.app.get("instances")
        config = self.app.get("config")
        if manager is None or getattr(config, "auto_recover", True) is False:
            return None
        if self._task is not None and not self._task.done():
            return None
        if _applying(self.app):
            return None

        present = set()
        due = None
        for inst in manager.instances():
            model = inst.record.model
            present.add(model)
            watch = self._watches.get(model)
            if watch is None or watch.backend is not inst.backend:
                # Loaded by somebody else: a clean slate.
                watch = self._watches[model] = _Watch(inst.backend)
            status = inst.record.status
            if status == "serving":
                watch.served, watch.failed_cycles = True, 0
            elif status != "failed":
                watch.failed_cycles = 0
            elif watch.served:
                watch.failed_cycles += 1
                if watch.failed_cycles >= FAILED_CYCLES and due is None \
                        and self._may_try(model, watch):
                    due = (inst, watch)
        # Unloaded means unloaded.
        for model in [m for m in self._watches if m not in present]:
            del self._watches[model]

        if due is None:
            return None
        self._task = asyncio.get_event_loop().create_task(self._restart(*due))
        return self._task

    def _may_try(self, model: str, watch: _Watch) -> bool:
        now = time.monotonic()
        watch.attempts = [t for t in watch.attempts if now - t < WINDOW_SECONDS]
        if len(watch.attempts) < MAX_ATTEMPTS:
            watch.gave_up = False
            return True
        if not watch.gave_up:
            watch.gave_up = True
            logger.error("recovery: %s failed again after %d restarts within "
                         "%d min; leaving it FAILED", model, MAX_ATTEMPTS,
                         int(WINDOW_SECONDS // 60))
        return False

    async def _restart(self, inst, watch: _Watch) -> None:
        from ainode.models.api_routes import save_instance_manifest
        from ainode.profiles import apply
        from ainode.profiles.store import ProfileEntry

        model = inst.record.model
        try:
            missing = _missing_peers(self.app, inst.record)
            if missing:
                # Not an attempt: nothing was tried. Asked again next cycle.
                logger.debug("recovery: %s waits for %s", model, missing)
                return
            spec = next((s for s in apply.local_launch_specs(self.app)
                         if s["model"] == model), None)
            if spec is None:
                return
            entry = ProfileEntry(**spec)
            watch.attempts.append(time.monotonic())
            watch.failed_cycles = 0
            loop = asyncio.get_event_loop()
            saved = await loop.run_in_executor(None, _save_crash_log, inst)
            logger.warning("recovery: %s stopped serving, restarting it "
                           "(attempt %d of %d)%s", model, len(watch.attempts),
                           MAX_ATTEMPTS, f"; engine log in {saved}" if saved else "")

            await loop.run_in_executor(None, apply._stop_llm, self.app, inst)
            await apply._wait_memory_released(
                extra=10.0 if entry.is_distributed else 0.0)
            manager = self.app.get("instances")
            if _applying(self.app) or manager.by_model(model) is not None:
                return  # somebody else is on it by now

            try:
                result = await apply._start_llm_entry(self.app, entry)
            except Exception as exc:
                logger.exception("recovery: restarting %s raised", model)
                result = {"ok": False, "error": str(exc)}
            started = manager.by_model(model)
            if result.get("ok") and started is not None:
                # Ours, so the count carries over and a death during this load
                # is retried too.
                watch.backend = started.backend
            else:
                logger.error("recovery: could not restart %s: %s", model,
                             result.get("error"))
                if started is None:
                    # Keep the FAILED card, with its UNLOAD button.
                    inst.record.status = "failed"
                    manager.add(inst.record, inst.backend)
            save_instance_manifest(self.app)
        except Exception:
            logger.exception("recovery: %s", model)


def _applying(app) -> bool:
    from ainode.profiles.jobs import current_job

    job = current_job(app)
    return job is not None and job.state == "running"


def _missing_peers(app, record) -> List[str]:
    """The addresses of this instance's nodes that are not online."""
    peers = list(getattr(record, "peer_ips", None) or [])
    if not peers:
        return []
    cluster = app.get("cluster_state")
    online = set()
    for node in (cluster.members() if cluster is not None else []):
        if str(getattr(node.status, "value", node.status)).lower() == "online":
            online.add((node.fabric_ip or "").strip())
    return [ip for ip in peers if ip not in online]


def _save_crash_log(inst) -> str:
    """The engine's last lines, before the restart overwrites them."""
    from ainode.core.config import AINODE_HOME

    try:
        text = inst.backend.logs(400)
        if not text:
            return ""
        folder = Path(AINODE_HOME) / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", inst.record.model)
        path = folder / f"crash-{time.strftime('%Y%m%d-%H%M%S')}-{name}.log"
        path.write_text(str(text), encoding="utf-8")
        for old in sorted(folder.glob("crash-*.log"))[:-KEEP_CRASH_LOGS]:
            old.unlink()
        return str(path)
    except Exception:
        logger.debug("could not save the crash log", exc_info=True)
        return ""
