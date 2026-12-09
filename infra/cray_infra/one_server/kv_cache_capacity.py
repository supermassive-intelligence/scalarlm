"""How many KV cache tokens the engine can take on.

Kept free of heavy imports (torch, vllm) so it can be unit tested without
the full inference stack, same as vllm_cli_args.py.
"""

from __future__ import annotations


async def free_kv_cache_tokens(engine_client) -> int:
    """Return the KV cache tokens available for new requests.

    ScalarLM's vLLM fork reports the free tokens. Upstream vLLM has no such
    call, so there this returns the cache's total size, which vLLM resolves at
    startup. The queue worker then relies on max_inflight_requests for
    backpressure, and vLLM queues whatever doesn't fit.

    The total is never reported as less than one full-length request: vLLM
    refuses to start unless one fits, and a smaller number would leave the
    worker waiting forever for space that can't appear.
    """
    get_free = getattr(engine_client, "get_current_kv_cache_size", None)
    if get_free is not None:
        return await get_free()

    total = engine_client.vllm_config.cache_config.kv_cache_size_tokens or 0
    return max(total, engine_client.model_config.max_model_len)
