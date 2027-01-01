"""Source-time function wavelets used by the source preparation scripts.

The analytic formulas follow the MATLAB source-preparation scripts; the
solver evaluates the corresponding wavelets directly in float32.  These functions
accept scalars or NumPy arrays and return ``float64`` values.
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np

ArrayLike = Union[float, np.ndarray]


def _as_array(t: ArrayLike) -> np.ndarray:
    return np.asarray(t, dtype=np.float64)


def ricker(t: ArrayLike, fc: float, t0: float = 0.0) -> np.ndarray:
    """Ricker wavelet ``f0 * (u^2/4 - 1/2) * exp(-u^2/4)``."""
    u = (_as_array(t) - float(t0)) * 2.0 * math.pi * float(fc)
    f0 = math.sqrt(math.pi) / 2.0
    return (u * u / 4.0 - 0.5) * np.exp(-u * u / 4.0) * f0


def ricker_deriv(t: ArrayLike, fc: float, t0: float = 0.0) -> np.ndarray:
    """First derivative of the Ricker wavelet."""
    u = (_as_array(t) - float(t0)) * 2.0 * math.pi * float(fc)
    f0 = math.sqrt(math.pi) / 2.0
    return (
        u * (1.5 - u * u / 4.0) * np.exp(-u * u / 4.0)
        * f0 * math.pi * float(fc)
    )


def gauss(t: ArrayLike, a: float, t0: float = 0.0) -> np.ndarray:
    """Gaussian wavelet windowed to ``[0, 2*t0]`` as in the MATLAB script."""
    t_arr = _as_array(t)
    out = np.zeros_like(t_arr, dtype=np.float64)
    mask = (t_arr >= 0.0) & (t_arr <= 2.0 * float(t0))
    out[mask] = np.exp(-((t_arr[mask] - float(t0)) ** 2) / (float(a) ** 2)) / (
        math.sqrt(math.pi) * float(a)
    )
    return out


def gauss_deriv(t: ArrayLike, a: float, t0: float = 0.0) -> np.ndarray:
    """First derivative of the windowed Gaussian wavelet."""
    t_arr = _as_array(t)
    out = np.zeros_like(t_arr, dtype=np.float64)
    mask = (t_arr >= 0.0) & (t_arr <= 2.0 * float(t0))
    d = t_arr[mask] - float(t0)
    a2 = float(a) ** 2
    out[mask] = (
        np.exp(-(d * d) / a2) / (math.sqrt(math.pi) * float(a))
        * (-2.0 * d / a2)
    )
    return out


WAVELETS = {
    "ricker": ricker,
    "ricker_deriv": ricker_deriv,
    "gaussian": gauss,
    "gaussian_deriv": gauss_deriv,
}


def evaluate(name: str, t: ArrayLike, coefs) -> np.ndarray:
    """Evaluate a named wavelet with the first two coefficients."""
    if name not in WAVELETS:
        raise ValueError(
            f"unknown wavelet {name!r}; expected one of "
            + ", ".join(sorted(WAVELETS))
        )
    c0 = float(coefs[0]) if len(coefs) > 0 else 0.0
    c1 = float(coefs[1]) if len(coefs) > 1 else 0.0
    return WAVELETS[name](t, c0, c1)
