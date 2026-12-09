"""The vLLM internals ScalarLM uses, across the vLLM versions it runs on.

ScalarLM builds against its own fork (v0.27.1) and, for inference-only
deployments, against an upstream release image (Dockerfile.vllm-release).
Upstream has moved several of these modules since v0.27.1, and the fork has
one method upstream never had. Every version difference lives here.
"""

from __future__ import annotations

try:
    # v0.29.0 and later
    from vllm.entrypoints.launchers.api_server.app_state import init_app_state
    from vllm.entrypoints.launchers.api_server.entry import (
        build_async_engine_client,
    )
    from vllm.entrypoints.launchers.app import build_app
    from vllm.entrypoints.launchers.launcher import serve_http, setup_server
    from vllm.entrypoints.launchers.utils.server_utils import (
        get_uvicorn_log_config,
    )
except ModuleNotFoundError as exc:
    if exc.name != "vllm.entrypoints.launchers":
        raise
    from vllm.entrypoints.launcher import serve_http
    from vllm.entrypoints.openai.api_server import (
        build_app,
        build_async_engine_client,
        get_uvicorn_log_config,
        init_app_state,
        setup_server,
    )

try:
    # v0.35.0
    from vllm.entrypoints.common.cli_args import make_arg_parser
except ModuleNotFoundError as exc:
    if exc.name not in (
        "vllm.entrypoints.common",
        "vllm.entrypoints.common.cli_args",
    ):
        raise
    try:
        # v0.29.0
        from vllm.entrypoints.launchers.cli_args import make_arg_parser
    except ModuleNotFoundError as inner:
        if inner.name not in (
            "vllm.entrypoints.launchers",
            "vllm.entrypoints.launchers.cli_args",
        ):
            raise
        from vllm.entrypoints.openai.cli_args import make_arg_parser

try:
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse
except ModuleNotFoundError as exc:
    if exc.name not in (
        "vllm.entrypoints.serve.engine",
        "vllm.entrypoints.serve.engine.protocol",
    ):
        raise
    from vllm.entrypoints.openai.engine.protocol import ErrorResponse

from vllm.utils.system_utils import decorate_logs

from cray_infra.one_server.kv_cache_capacity import free_kv_cache_tokens

__all__ = [
    "ErrorResponse",
    "build_app",
    "build_async_engine_client",
    "decorate_logs",
    "free_kv_cache_tokens",
    "get_uvicorn_log_config",
    "init_app_state",
    "make_arg_parser",
    "serve_http",
    "setup_server",
]
