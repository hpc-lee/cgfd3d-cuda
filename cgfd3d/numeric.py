"""Shared float32 scalar rounding and arithmetic helpers."""

from __future__ import annotations

import struct
from typing import Any


def f32(value: Any) -> float:
    """Round a Python scalar to float32 and return it as a Python float."""
    try:
        return struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError(f"float32 overflow: {value}") from exc


def f32_add(a: float, b: float) -> float:
    """FP32 scalar addition ``f32(float(a) + float(b))``."""
    return f32(float(a) + float(b))


def f32_sub(a: float, b: float) -> float:
    """FP32 scalar subtraction ``f32(float(a) - float(b))``."""
    return f32(float(a) - float(b))


def f32_mul(a: float, b: float) -> float:
    """FP32 scalar multiplication ``f32(float(a) * float(b))``."""
    return f32(float(a) * float(b))


def f32_div(a: float, b: float) -> float:
    """FP32 scalar division ``f32(float(a) / float(b))``."""
    return f32(float(a) / float(b))
