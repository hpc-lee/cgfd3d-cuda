"""Shared helpers for 3-D post-processing modules."""

from __future__ import annotations

import json
from typing import Iterable, Tuple

import torch


def event_name(fname: str) -> str:
    """Return the event name from a JSON source input file."""
    with open(fname, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    event = raw.get("event") if isinstance(raw, dict) else None
    if not isinstance(event, str) or not event:
        raise ValueError(f"source file {fname} has no string event name")
    return event


def colormap(name):
    if name == "parula":
        return "viridis"
    return name


def to_plot_array(value):
    """Convert a torch tensor to the array view matplotlib expects."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().__array__()
    return value


def axis_bounds(length: int, sub: int, cnt: int, step: int,
                name: str = "axis") -> Tuple[int, int, int]:
    """Resolve 1-based ``subs/subc/subt`` into a Python slice ``(start, stop, step)``.

    ``sub=1`` starts at index 0, ``cnt=-1`` selects all remaining samples and
    ``step`` is the stride. The returned values feed ``slice(start, stop, step)``.
    """
    length = int(length)
    if length <= 0:
        raise ValueError(f"{name}: array has no samples")
    sub = int(sub)
    cnt = int(cnt)
    step = int(step)
    if sub < 1:
        raise ValueError(f"{name}: start index must be >= 1, got {sub}")
    if step <= 0:
        raise ValueError(f"{name}: stride must be > 0, got {step}")
    start = sub - 1
    if start >= length:
        raise ValueError(
            f"{name}: start index {sub} exceeds array length {length}"
        )
    if cnt == -1:
        stop = length
    elif cnt > 0:
        stop = min(length, start + cnt * step)
    else:
        raise ValueError(
            f"{name}: count must be -1 or > 0, got {cnt}"
        )
    return start, stop, step


def axis_slice(length: int, sub: int, cnt: int, step: int,
               name: str = "axis"):
    start, stop, stride = axis_bounds(length, sub, cnt, step, name)
    return slice(start, stop, stride), len(range(start, stop, stride))


def resolve_index(length: int, index: int, name: str = "index") -> int:
    """Resolve a possibly negative axis index and validate its range."""
    length = int(length)
    idx = int(index)
    if length <= 0:
        raise ValueError(f"{name}: axis has no samples")
    if idx < 0:
        idx += length
    if idx < 0 or idx >= length:
        raise ValueError(
            f"{name}: index {index} out of range for axis length {length}"
        )
    return idx


def select_plane(v, x, y, z, axis: str = "z", index: int = -1):
    """Select a 2-D plane from 3-D ``(k, j, i)`` tensors.

    Returns ``(plane, c1, c2, axis_names)`` where ``axis_names`` identifies
    the horizontal/vertical coordinate axes, e.g. ``("x", "z")`` for a
    y-slice.
    """
    import numpy as np

    va = np.asarray(v)
    xa = np.asarray(x)
    ya = np.asarray(y)
    za = np.asarray(z)
    if va.ndim != 3:
        raise ValueError(
            f"select_plane expects 3-D (k, j, i) data, got shape {va.shape}"
        )
    nk, nj, ni = va.shape
    axis = str(axis).lower()
    if axis == "z":
        k = resolve_index(nk, index, "slice k index")
        return va[k, :, :], xa[k, :, :], ya[k, :, :], ("x", "y")
    if axis == "y":
        j = resolve_index(nj, index, "slice j index")
        return va[:, j, :], xa[:, j, :], za[:, j, :], ("x", "z")
    if axis == "x":
        i = resolve_index(ni, index, "slice i index")
        return va[:, :, i], ya[:, :, i], za[:, :, i], ("y", "z")
    raise ValueError(f"slice axis must be 'x', 'y' or 'z', got {axis!r}")


def squeeze_plane(data, x, y, z):
    """Return a 2-D plane and its coordinate pair from a 3-D sub-volume.

    The arrays have layout ``(k, j, i)`` and singleton dimensions are removed.
    When more than one axis remains, the surface/highest ``k`` plane is used.
    """
    import numpy as np

    arr = np.asarray(data)
    xa = np.asarray(x)
    ya = np.asarray(y)
    za = np.asarray(z)
    if arr.ndim != 3:
        return arr, xa, ya, za
    nk, nj, ni = arr.shape
    active = [n > 1 for n in (nk, nj, ni)]
    if sum(active) <= 2:
        if active[0] and active[1] and not active[2]:
            # X-Y plane.
            return arr[:, :, 0], xa[:, :, 0], ya[:, :, 0], za[:, :, 0]
        if active[0] and active[2] and not active[1]:
            return arr[:, 0, :], xa[:, 0, :], ya[:, 0, :], za[:, 0, :]
        if active[1] and active[2] and not active[0]:
            return arr[0, :, :], xa[0, :, :], ya[0, :, :], za[0, :, :]
        if active[2]:
            return arr[0, 0, :], xa[0, 0, :], ya[0, 0, :], za[0, 0, :]
        if active[1]:
            return arr[0, :, 0], xa[0, :, 0], ya[0, :, 0], za[0, :, 0]
        if active[0]:
            return arr[:, 0, 0], xa[:, 0, 0], ya[:, 0, 0], za[:, 0, 0]
        return arr[0, 0, 0], xa[0, 0, 0], ya[0, 0, 0], za[0, 0, 0]
    # Full volume: default to the free-surface (last k) X-Y plane.
    return arr[-1, :, :], xa[-1, :, :], ya[-1, :, :], za[-1, :, :]
