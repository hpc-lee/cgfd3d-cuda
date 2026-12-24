"""Exporter translating the source dictionary to ``.src`` ASCII text.

This module is a small wrapper around :mod:`source_io`.
"""

from __future__ import annotations

from .source_io import json_to_src_text, write_src_from_json, write_src_text

__all__ = ["json_to_src_text", "write_src_from_json", "write_src_text"]
