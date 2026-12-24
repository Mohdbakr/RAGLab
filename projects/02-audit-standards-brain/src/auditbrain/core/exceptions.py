"""Failures at a service boundary. The CLI turns these into a clean exit code."""

from __future__ import annotations


class AuditBrainError(Exception):
    """Base class for all auditbrain errors."""


class CatalogError(AuditBrainError):
    """The catalog, label rules or question set can't be read at all."""


class ReadError(AuditBrainError):
    """A document couldn't be read, or its structure wasn't recognized."""


class IndexStoreError(AuditBrainError):
    """The on-disk index is missing, damaged or built with other settings."""


class ProviderError(AuditBrainError):
    """An embedding, rerank or chat call failed, or returned something unusable."""
