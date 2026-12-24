"""Numeric verbosity-controlled progress output."""

from __future__ import annotations

DEFAULT_VERBOSITY = 1
DETAIL_THRESHOLD = 100
DIAGNOSTIC_THRESHOLD = 1000
_log_enabled = True


def set_log_enabled(enabled: bool) -> None:
    """Enable/disable progress output (rank 0 only under MPI)."""
    global _log_enabled
    _log_enabled = bool(enabled)


def log_info(message: str, verbose: int = DEFAULT_VERBOSITY) -> None:
    # Level 1 (and any smaller value) is the mandatory progress level.
    del verbose
    if _log_enabled:
        print(message, flush=True)


def log_detail(message: str, verbose: int = DEFAULT_VERBOSITY) -> None:
    if verbose > DETAIL_THRESHOLD and _log_enabled:
        print(message, flush=True)


def log_diagnostic(message: str, verbose: int = DEFAULT_VERBOSITY) -> None:
    if verbose > DIAGNOSTIC_THRESHOLD and _log_enabled:
        print(message, flush=True)
