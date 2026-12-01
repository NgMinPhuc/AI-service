"""JWT RS256 verification via Identity GetJwks and gRPC aio auth interceptor."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any, Protocol

import grpc
import jwt
from identity import identity_pb2, identity_pb2_grpc
from jwt.algorithms import RSAAlgorithm

from ai_service.domain.errors import PermissionDeniedError, UnauthenticatedError
from ai_service.domain.models import AuthContext, Role

logger = logging.getLogger(__name__)

_AUTH_CONTEXT_VAR: ContextVar[AuthContext | None] = ContextVar("ai_auth_context", default=None)

_PUBLIC_METHOD_PREFIXES = (
    "/grpc.health.v1.Health/",
    "/grpc.reflection.v1.ServerReflection/",
    "/grpc.reflection.v1alpha.ServerReflection/",
)

_ADMIN_SERVICE_PREFIX = "/ai.AdminService/"
_SESSION_SERVICE_PREFIX = "/ai.SessionService/"
_KNOWLEDGE_SERVICE_PREFIX = "/ai.KnowledgeService/"


def get_auth_context() -> AuthContext:
    ctx = _AUTH_CONTEXT_VAR.get()
    if ctx is None:
        raise UnauthenticatedError("Missing authentication context")
    return ctx


class JwksProvider(Protocol):
    async def fetch_jwks(self) -> list[dict[str, str]]: ...


class IdentityJwksProvider:
    """Fetches public RSA JWKs from Identity-service via gRPC GetJwks."""

    def __init__(self, identity_addr: str, timeout_seconds: float = 5.0) -> None:
        self._identity_addr = identity_addr
        self._timeout_seconds = timeout_seconds

    async def fetch_jwks(self) -> list[dict[str, str]]:
        async with grpc.aio.insecure_channel(self._identity_addr) as channel:
            stub = identity_pb2_grpc.IdentityServiceStub(channel)  # type: ignore[no-untyped-call]
            response = await stub.GetJwks(
                identity_pb2.GetJwksRequest(),
                timeout=self._timeout_seconds,
            )
            return [
                {
                    "kty": k.kty,
                    "kid": k.kid,
                    "use": k.use,
                    "alg": k.alg,
                    "n": k.n,
                    "e": k.e,
                }
                for k in response.keys
            ]


class JwtVerifier:
    """Verifies RS256 JWTs against cached JWKS with refresh on unknown kid."""

    def __init__(
        self,
        jwks_provider: JwksProvider,
        *,
        cache_ttl_seconds: float = 300.0,
        expected_issuer: str = "",
        expected_audience: str = "",
        min_forced_refresh_interval_seconds: float = 30.0,
        fetch_failure_backoff_seconds: float = 10.0,
        forced_failure_backoff_seconds: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._min_forced_refresh_interval = min_forced_refresh_interval_seconds
        self._failure_backoff = fetch_failure_backoff_seconds
        self._forced_failure_backoff = forced_failure_backoff_seconds
        self._last_forced_refresh: float | None = None
        self._retry_after: float = 0.0
        self._jwks_provider = jwks_provider
        self._cache_ttl_seconds = cache_ttl_seconds
        self._expected_issuer = expected_issuer
        self._expected_audience = expected_audience
        self._keys: dict[str, Any] = {}
        self._last_refresh: float = 0.0
        self._lock = asyncio.Lock()

    def _is_fresh(self, now: float) -> bool:
        return bool(self._keys) and (now - self._last_refresh) < self._cache_ttl_seconds

    async def _refresh_keys(self, force: bool = False) -> None:
        now = self._clock()
        if not force and self._is_fresh(now):
            return
        if now < self._retry_after:
            return
        if force:
            last = self._last_forced_refresh
            if last is not None and (now - last) < self._min_forced_refresh_interval:
                return
        if self._lock.locked() and self._keys:
            return

        async with self._lock:
            now = self._clock()
            if (not force and self._is_fresh(now)) or now < self._retry_after:
                return
            try:
                jwk_dicts = await self._jwks_provider.fetch_jwks()
                parsed: dict[str, Any] = {}
                for item in jwk_dicts:
                    kid = item.get("kid", "")
                    if not kid:
                        continue
                    parsed[kid] = RSAAlgorithm.from_jwk(json.dumps(item))
            except Exception:
                self._retry_after = now + (
                    self._forced_failure_backoff if force else self._failure_backoff
                )
                logger.warning("jwks_refresh_failed", extra={"stale_key_count": len(self._keys)})
                return
            self._keys = parsed
            self._last_refresh = self._clock()
            if force:
                self._last_forced_refresh = self._last_refresh
            logger.info("jwks_refreshed", extra={"key_count": len(self._keys)})

    async def verify_token(self, token: str) -> AuthContext:
        if not token:
            raise UnauthenticatedError("Empty bearer token")

        try:
            header = jwt.get_unverified_header(token)
        except jwt.InvalidTokenError as exc:
            raise UnauthenticatedError("Malformed JWT header") from exc

        if header.get("alg") != "RS256":
            raise UnauthenticatedError("Unsupported JWT algorithm")

        kid = header.get("kid")
        await self._refresh_keys(force=False)

        public_key = self._select_key(kid)
        if public_key is None:
            await self._refresh_keys(force=True)
            public_key = self._select_key(kid)

        if public_key is None:
            raise UnauthenticatedError("Unknown JWT signing key")

        options: dict[str, Any] = {
            "verify_signature": True,
            "verify_exp": True,
            "verify_iss": bool(self._expected_issuer),
            "verify_aud": bool(self._expected_audience),
        }
        decode_kwargs: dict[str, Any] = {
            "algorithms": ["RS256"],
            "options": options,
        }
        if self._expected_issuer:
            decode_kwargs["issuer"] = self._expected_issuer
        if self._expected_audience:
            decode_kwargs["audience"] = self._expected_audience

        try:
            claims = jwt.decode(token, public_key, **decode_kwargs)
        except jwt.ExpiredSignatureError as exc:
            raise UnauthenticatedError("JWT token expired") from exc
        except jwt.InvalidTokenError as exc:
            raise UnauthenticatedError("Invalid JWT token") from exc

        user_id = str(claims.get("userId") or claims.get("sub") or "").strip()
        if not user_id:
            raise UnauthenticatedError("JWT missing subject/userId")

        roles = _parse_roles(claims)
        return AuthContext(user_id=user_id, roles=roles, raw_token=token)

    def _select_key(self, kid: str | None) -> Any | None:
        if kid:
            return self._keys.get(kid)
        if len(self._keys) == 1:
            return next(iter(self._keys.values()))
        return None


def _parse_roles(claims: dict[str, Any]) -> frozenset[Role]:
    raw_roles: list[str] = []
    if isinstance(claims.get("roles"), list):
        raw_roles.extend(str(r) for r in claims["roles"])
    if isinstance(claims.get("role"), str):
        raw_roles.append(claims["role"])
    if str(claims.get("type", "")).lower() == "service":
        raw_roles.append("SERVICE")

    parsed: set[Role] = set()
    for raw in raw_roles:
        normalized = raw.upper().removeprefix("ROLE_")
        if normalized in Role.__members__:
            parsed.add(Role[normalized])
    if not parsed:
        parsed.add(Role.CANDIDATE)
    return frozenset(parsed)


def _extract_bearer_token(metadata: tuple[tuple[str, str | bytes], ...] | None) -> str:
    if not metadata:
        return ""
    for key, value in metadata:
        if key.lower() == "authorization":
            text = value.decode("utf-8") if isinstance(value, bytes) else value
            if text.lower().startswith("bearer "):
                return text[7:].strip()
    return ""


def _authorize_method(method: str, auth_ctx: AuthContext) -> None:
    if method.startswith(_ADMIN_SERVICE_PREFIX):
        if not auth_ctx.is_admin:
            raise PermissionDeniedError("AdminService requires ADMIN role")
        return
    if method.startswith(_SESSION_SERVICE_PREFIX):
        if not auth_ctx.is_service:
            raise PermissionDeniedError("SessionService requires SERVICE role")
        return
    if method.startswith(_KNOWLEDGE_SERVICE_PREFIX):
        # SERVICE token or forwarded user JWT from CV-service.
        return
    raise PermissionDeniedError(f"Unauthorized method: {method}")


class AuthServerInterceptor(grpc.aio.ServerInterceptor):  # type: ignore[misc]
    """Verifies RS256 JWT on incoming gRPC calls and enforces service-level RBAC."""

    def __init__(self, verifier: JwtVerifier) -> None:
        self._verifier = verifier

    async def intercept_service(
        self,
        continuation: Callable[
            [grpc.HandlerCallDetails], Awaitable[grpc.RpcMethodHandler | None]
        ],
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler | None:
        method = handler_call_details.method
        if method.startswith(_PUBLIC_METHOD_PREFIXES):
            return await continuation(handler_call_details)

        handler = await continuation(handler_call_details)
        if handler is None:
            return None

        token = _extract_bearer_token(handler_call_details.invocation_metadata)
        try:
            auth_ctx = await self._verifier.verify_token(token)
            _authorize_method(method, auth_ctx)
        except UnauthenticatedError as exc:
            return _abort_handler(handler, grpc.StatusCode.UNAUTHENTICATED, str(exc))
        except PermissionDeniedError as exc:
            return _abort_handler(handler, grpc.StatusCode.PERMISSION_DENIED, str(exc))
        except Exception:
            logger.exception("auth_verification_unexpected_error", extra={"method": method})
            return _abort_handler(
                handler, grpc.StatusCode.UNAUTHENTICATED, "Authentication failed"
            )

        if handler.unary_unary is not None:
            orig_unary = handler.unary_unary

            async def wrapped_unary(request: Any, context: grpc.aio.ServicerContext) -> Any:
                reset_token = _AUTH_CONTEXT_VAR.set(auth_ctx)
                try:
                    return await orig_unary(request, context)
                finally:
                    _AUTH_CONTEXT_VAR.reset(reset_token)

            return grpc.unary_unary_rpc_method_handler(
                wrapped_unary,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        if handler.unary_stream is not None:
            orig_stream = handler.unary_stream

            async def wrapped_stream(request: Any, context: grpc.aio.ServicerContext) -> Any:
                reset_token = _AUTH_CONTEXT_VAR.set(auth_ctx)
                try:
                    async for item in orig_stream(request, context):
                        yield item
                finally:
                    _AUTH_CONTEXT_VAR.reset(reset_token)

            return grpc.unary_stream_rpc_method_handler(
                wrapped_stream,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        return handler


def _abort_handler(
    handler: grpc.RpcMethodHandler,
    code: grpc.StatusCode,
    details: str,
) -> grpc.RpcMethodHandler:
    if handler.unary_stream is not None:

        async def abort_stream(_request: Any, context: grpc.aio.ServicerContext) -> Any:
            await context.abort(code, details)
            if False:  # pragma: no cover - makes this an async generator
                yield None

        return grpc.unary_stream_rpc_method_handler(
            abort_stream,
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )

    async def abort_unary(_request: Any, context: grpc.aio.ServicerContext) -> Any:
        await context.abort(code, details)

    return grpc.unary_unary_rpc_method_handler(
        abort_unary,
        request_deserializer=handler.request_deserializer,
        response_serializer=handler.response_serializer,
    )
