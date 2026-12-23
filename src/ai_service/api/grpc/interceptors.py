"""Shared gRPC server interceptor for NUL-byte validation and error sanitization (B4)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

import grpc
from google.protobuf.descriptor import FieldDescriptor

logger = logging.getLogger(__name__)


def find_nul_field(message: Any, prefix: str = "") -> str | None:
    """Recursively inspect a protobuf message for NUL (\\x00) in any string field.

    Covers scalar strings, repeated strings, map keys/values, and nested messages
    (both singular and repeated). Returns the dotted field path of the first
    offending field, or None if clean.
    """
    list_fields = getattr(message, "ListFields", None)
    if list_fields is None:
        return None

    for field_desc, value in list_fields():
        field_path = f"{prefix}.{field_desc.name}" if prefix else field_desc.name

        if field_desc.type == FieldDescriptor.TYPE_STRING:
            if isinstance(value, str):
                if "\x00" in value:
                    return field_path
            else:
                for idx, item in enumerate(value):
                    if isinstance(item, str) and "\x00" in item:
                        return f"{field_path}[{idx}]"

        elif field_desc.type == FieldDescriptor.TYPE_MESSAGE:
            msg_type = field_desc.message_type
            is_map = bool(msg_type is not None and msg_type.GetOptions().map_entry)
            if is_map:
                for k, v in value.items():
                    if isinstance(k, str) and "\x00" in k:
                        return f"{field_path}[{k!r}]"
                    if isinstance(v, str):
                        if "\x00" in v:
                            return f"{field_path}[{k!r}]"
                    else:
                        nested = find_nul_field(v, f"{field_path}[{k!r}]")
                        if nested is not None:
                            return nested
            elif hasattr(value, "ListFields"):
                nested = find_nul_field(value, field_path)
                if nested is not None:
                    return nested
            else:
                for idx, item in enumerate(value):
                    nested = find_nul_field(item, f"{field_path}[{idx}]")
                    if nested is not None:
                        return nested

    return None


class RequestValidationAndErrorInterceptor(grpc.aio.ServerInterceptor):  # type: ignore[misc]
    """Rejects NUL bytes in all incoming RPC strings and hides internal error details."""

    async def intercept_service(
        self,
        continuation: Callable[
            [grpc.HandlerCallDetails],
            Awaitable[grpc.RpcMethodHandler | None],
        ],
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler | None:
        handler = await continuation(handler_call_details)
        if handler is None or handler.unary_unary is None:
            return handler

        orig_unary_unary = handler.unary_unary
        method = handler_call_details.method

        async def _wrapped(
            request: Any,
            context: grpc.aio.ServicerContext,
        ) -> Any:
            bad_field = find_nul_field(request)
            if bad_field is not None:
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"Field '{bad_field}' must not contain NUL bytes",
                )
            try:
                return await orig_unary_unary(request, context)
            except grpc.aio.AbortError:
                raise
            except Exception:
                logger.exception("Unhandled exception in gRPC RPC %s", method)
                await context.abort(
                    grpc.StatusCode.INTERNAL,
                    "Internal server error",
                )

        return grpc.unary_unary_rpc_method_handler(
            _wrapped,
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )
