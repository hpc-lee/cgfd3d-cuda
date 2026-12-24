"""Exporter translating the source dictionary to the original ``.src`` text.

This module is a small wrapper around :mod:`source_io` so the original
``src_export`` workflow has a matching entry point in Python.
"""

from __future__ import annotations

from .source_io import json_to_src_text, write_src_from_json, write_src_text

__all__ = ["json_to_src_text", "write_src_from_json", "write_src_text"]
