"""Running-mean smoothing matching the original MATLAB ``smooth2.m`` helper."""

from __future__ import annotations

from typing import Optional

import numpy as np


def _smooth_axis(arr: np.ndarray, n: int, axis: int) -> np.ndarray:
    if n <= 0:
        return arr.copy()
    arr = np.moveaxis(arr, axis, -1)
    length = arr.shape[-1]
    out = np.empty_like(arr)
    # Interior samples use a symmetric 2*n+1 running mean.
    if length > 2 * n:
        kernel = np.ones(2 * n + 1, dtype=np.float64)
        for i in range(arr.shape[0]):
            out[i, ..., n:length - n] = np.convolve(
                arr[i].astype(np.float64), kernel / kernel.sum(), mode="valid"
            ).reshape(arr.shape[1:-1] + (length - 2 * n,))
    else:
        # Fall back to explicit windows when the vector is too short.
        for i in range(arr.shape[0]):
            flat = arr[i].reshape(-1, length)
            for r in range(flat.shape[0]):
                row = flat[r].astype(np.float64)
                for j in range(length):
                    lo = max(0, j - n)
                    hi = min(length, j + n + 1)
                    if j < n:
                        lo, hi = 0, min(length, j + n + 1)
                    elif j >= length - n:
                        lo, hi = max(0, j - n), length
                    out[i].reshape(-1, length)[r, j] = row[lo:hi].mean()
        out = np.moveaxis(out, -1, axis)
        return out
    for j in range(1, n + 1):
        out[..., j - 1] = arr[..., :j + n].astype(np.float64).mean(axis=-1)
        out[..., length - j] = arr[..., length - j - n - 1:].astype(
            np.float64
        ).mean(axis=-1)
    arr_out = np.moveaxis(out, -1, axis)
    return arr_out


def smooth2(matrix, nr: int, nc: Optional[int] = None) -> np.ndarray:
    """Smooth a 2-D matrix over ``2*nr+1`` x ``2*nc+1`` running windows.

    As in the MATLAB helper, the last axis (columns) is smoothed first with
    ``nr`` and the first axis (rows) with ``nc``; one-sided means are used at
    the ends.
    """
    if nc is None:
        nc = nr
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("smooth2 expects a 2-D matrix")
    arr = _smooth_axis(arr, int(nr), axis=1)
    arr = _smooth_axis(arr, int(nc), axis=0)
    return arr
