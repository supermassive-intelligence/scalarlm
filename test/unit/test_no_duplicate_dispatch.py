"""A request the restart watchdog re-queues must not run twice."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cray_infra.api.work_queue import get_in_memory_results as memory
from cray_infra.api.work_queue import get_work_item as gwi
from cray_infra.one_server import create_generate_worker as worker


@pytest.mark.asyncio
async def test_worker_skips_request_that_is_still_running(monkeypatch):
    release = asyncio.Event()
    started = []

    async def generate(request, app):
        started.append(request["request_id"])
        await release.wait()
        return {"request_id": request["request_id"], "response": "done"}

    monkeypatch.setattr(worker, "async_generate_task", generate)
    monkeypatch.setattr(worker, "get_config", lambda: {"api_url": "http://api"})
    monkeypatch.setattr(worker, "get_global_session", MagicMock())

    inflight = worker._InflightCounter()
    request = {"request_id": "group_000000000"}

    first = await worker.process_requests(None, [request], inflight)
    again = await worker.process_requests(None, [request], inflight)
    await asyncio.wait([again], timeout=1)

    assert started == ["group_000000000"]
    assert inflight.count == 1

    release.set()
    await asyncio.gather(first, again)
    assert inflight.count == 0

    # Once it is no longer running, the same id can be retried.
    await (await worker.process_requests(None, [request], inflight))
    assert len(started) == 2


@pytest.mark.asyncio
async def test_restarted_group_skips_finished_requests(tmp_path, monkeypatch):
    path = tmp_path / "group.json"
    path.write_text(json.dumps([{"prompt": "finished"}, {"prompt": "running"}]))
    finished = {gwi.make_id("group", 0): {"is_acked": True}}
    monkeypatch.setitem(memory.in_memory_results, "group", {"results": finished})
    monkeypatch.setattr(gwi, "in_memory_work_queue", [])
    queue = MagicMock(get=AsyncMock(return_value=({"path": str(path)}, 7)))

    with patch.object(
        gwi, "group_request_id_to_response_path", return_value="/nonexistent/path"
    ):
        await gwi.fill_work_queue(queue)

    assert gwi.in_memory_work_queue == [
        ({"prompt": "running"}, gwi.make_id("group", 1))
    ]
