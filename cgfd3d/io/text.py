"""Text token helpers used by media input parsers."""

from __future__ import annotations

from typing import Iterator


def iter_media_tokens(path: str) -> Iterator[str]:
    """Yield whitespace tokens, skipping comment/empty media-file lines."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or line.startswith("\n"):
                continue
            for tok in line.split():
                yield tok
