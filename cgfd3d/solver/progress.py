"""Numeric verbosity-controlled progress output."""

from __future__ import annotations

DEFAULT_VERBOSITY = 1
DETAIL_THRESHOLD = 100
DIAGNOSTIC_THRESHOLD = 1000
PROGRESS_INTERVAL = 50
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


def log_progress(completed: int, total: int, dt: float, t0: float,
                 elapsed: float, interval: int = PROGRESS_INTERVAL) -> None:
    if interval <= 0 or completed <= 0 or completed % interval != 0:
        return
    if not _log_enabled:
        return
    percent = 100.0 * completed / total if total > 0 else 0.0
    remaining = max(total - completed, 0)
    eta = elapsed / completed * remaining if completed > 0 else 0.0
    print(
        f"progress: step {completed}/{total} ({percent:.1f}%), "
        f"t={t0 + completed * dt:.6g} s, elapsed={elapsed:.2f} s, "
        f"eta={eta:.2f} s",
        flush=True,
    )
