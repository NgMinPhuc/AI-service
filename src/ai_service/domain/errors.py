"""Domain error hierarchy (pure stdlib)."""

from __future__ import annotations


class DomainError(Exception):
    """Base error for all AI-service domain failures."""


class ValidationError(DomainError):
    """Input or invariant validation failure."""


class NotFoundError(DomainError):
    """Requested entity was not found."""


class ConflictError(DomainError):
    """State conflict (e.g. duplicate resource or invalid transition)."""


class UnauthenticatedError(DomainError):
    """Caller failed authentication."""


class PermissionDeniedError(DomainError):
    """Caller lacks required role or permission."""


class BudgetExceededError(DomainError):
    """Daily or per-request LLM cost budget exceeded."""


class ExternalServiceError(DomainError):
    """Downstream LLM, verifier, reranker, or guard failure."""
