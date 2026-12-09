"""The queue worker must size batches on vLLM with and without the fork's
get_current_kv_cache_size. Without a fallback the worker raised
AttributeError on upstream vLLM and shut the whole server down."""

from __future__ import annotations

import asyncio
import types

from cray_infra.one_server.kv_cache_capacity import free_kv_cache_tokens


def _upstream_client(total, max_model_len=1000):
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(max_model_len=max_model_len),
        vllm_config=types.SimpleNamespace(
            cache_config=types.SimpleNamespace(kv_cache_size_tokens=total)
        ),
    )


def test_fork_reports_free_tokens():
    async def get_free():
        return 42

    client = types.SimpleNamespace(get_current_kv_cache_size=get_free)
    assert asyncio.run(free_kv_cache_tokens(client)) == 42


def test_upstream_falls_back_to_total_tokens():
    assert asyncio.run(free_kv_cache_tokens(_upstream_client(5000))) == 5000


def test_fallback_always_leaves_room_for_one_request():
    for total in (None, 0, 999):
        assert asyncio.run(free_kv_cache_tokens(_upstream_client(total))) == 1000
