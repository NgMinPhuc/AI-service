"""OpenTelemetry tracing setup and gRPC aio server interceptor."""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import grpc
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

logger = logging.getLogger(__name__)


def configure_telemetry(service_name: str, otlp_endpoint: str) -> trace.Tracer:
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    if otlp_endpoint:
        exporter = OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True)
        provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return trace.get_tracer(service_name)


class OTelServerInterceptor(grpc.aio.ServerInterceptor):  # type: ignore[misc]
    """Creates an OTel span and logs method latency/status (never request payloads)."""

    def __init__(self, tracer: trace.Tracer | None = None) -> None:
        self._tracer = tracer or trace.get_tracer("ai-service")

    async def intercept_service(
        self,
        continuation: Callable[
            [grpc.HandlerCallDetails], Awaitable[grpc.RpcMethodHandler | None]
        ],
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler | None:
        handler = await continuation(handler_call_details)
        if handler is None:
            return None

        method = handler_call_details.method
        tracer = self._tracer

        if handler.unary_unary is not None:
            orig_unary = handler.unary_unary

            async def traced_unary(request: Any, context: grpc.aio.ServicerContext) -> Any:
                start = time.perf_counter()
                with tracer.start_as_current_span(method) as span:
                    span.set_attribute("rpc.system", "grpc")
                    span.set_attribute("rpc.method", method)
                    try:
                        return await orig_unary(request, context)
                    finally:
                        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                        logger.info(
                            "grpc_call_completed",
                            extra={"method": method, "latency_ms": elapsed_ms},
                        )

            return grpc.unary_unary_rpc_method_handler(
                traced_unary,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        if handler.unary_stream is not None:
            orig_stream = handler.unary_stream

            async def traced_stream(request: Any, context: grpc.aio.ServicerContext) -> Any:
                start = time.perf_counter()
                with tracer.start_as_current_span(method) as span:
                    span.set_attribute("rpc.system", "grpc")
                    span.set_attribute("rpc.method", method)
                    try:
                        async for item in orig_stream(request, context):
                            yield item
                    finally:
                        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                        logger.info(
                            "grpc_stream_completed",
                            extra={"method": method, "latency_ms": elapsed_ms},
                        )

            return grpc.unary_stream_rpc_method_handler(
                traced_stream,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        return handler
