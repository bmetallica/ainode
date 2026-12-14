"""GET /metrics answers, and cached_tokens survives the proxy."""

from __future__ import annotations

import json

import aiohttp
import pytest
from aiohttp import web

from ainode.api import server
from ainode.core.config import NodeConfig
from ainode.metrics.api_routes import register_metrics_routes
from ainode.metrics.collector import MetricsCollector

USAGE = {"prompt_tokens": 6091, "completion_tokens": 32,
         "prompt_tokens_details": {"cached_tokens": 6080}}


@pytest.mark.asyncio
async def test_the_scrape_path_answers(aiohttp_client):
    # It was a 500: aiohttp refuses a Content-Type header beside content_type.
    app = web.Application()
    register_metrics_routes(app, MetricsCollector())
    resp = await (await aiohttp_client(app)).get("/metrics")
    assert resp.status == 200
    assert resp.headers["Content-Type"] == "text/plain; version=0.0.4; charset=utf-8"
    assert "ainode_requests_total 0" in await resp.text()


async def _upstream(request):
    if not (await request.json()).get("stream"):
        return web.json_response({"choices": [], "usage": USAGE})
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    await resp.write(b"data: " + json.dumps({"choices": [], "usage": USAGE}).encode()
                     + b"\n\ndata: [DONE]\n\n")
    return resp


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [
    {}, {"stream": True, "stream_options": {"include_usage": True}}])
async def test_cached_tokens_pass_through(aiohttp_server, aiohttp_client, extra):
    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", _upstream)
    up = await aiohttp_server(upstream)
    app = web.Application()
    app["config"] = NodeConfig(node_id="n", api_port=up.port)
    app["metrics_collector"] = MetricsCollector()

    async def _session(app):
        app["client_session"] = aiohttp.ClientSession()
        yield
        await app["client_session"].close()

    app.cleanup_ctx.append(_session)
    app.router.add_post("/v1/chat/completions", server.proxy_to_vllm)
    resp = await (await aiohttp_client(app)).post(
        "/v1/chat/completions", json={"model": "M", "messages": [], **extra})
    assert '"cached_tokens": 6080' in await resp.text()
