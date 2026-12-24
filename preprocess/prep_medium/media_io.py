"""Read/write C-compatible 3-D layered (``.md3lay``) and grid (``.md3grd``) models.

The ASCII token layout matches the original 3-D readers/writers:

- ``.md3lay``: ``media_type``, ``NI``, ``NX NY X0 Y0 DX DY``, then for every
  interface and every ``(j, i)`` sample a row of
  ``elevation name name_grad name_pow ...`` (one triple per property).
- ``.md3grd``: ``media_type``, ``NL``, ``NGz[0..NL-1]``,
  ``NX NY X0 Y0 DX DY``, then for every layer row and every ``(j, i)`` sample
  a row of ``elevation prop ...``.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from cgfd3d.io.media import GRID_FIELDS, MEDIA_FIELDS, MEDIA_TYPE_CODES


def _as_float_array(value, label: str) -> np.ndarray:
    t = torch.as_tensor(value, dtype=torch.float32).detach().cpu().contiguous()
    arr = t.numpy()
    if not np.isfinite(arr).all():
        raise ValueError(f"{label}: non-finite value")
    return arr


def _write_numeric_rows(fh, columns: List[np.ndarray]) -> None:
    arr = np.stack([c.reshape(-1) for c in columns], axis=1)
    np.savetxt(fh, arr, fmt="%.10g")


def export_md3lay(path: str, model: Dict) -> None:
    """Write a layered model dictionary (``make_layer_model``) to ``.md3lay``."""
    media_type = model["media_type"]
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(f"unsupported media_type: {media_type}")
    mt = MEDIA_TYPE_CODES[media_type]
    props = list(MEDIA_FIELDS[mt])
    fields = model["fields"]
    ni = int(model.get("num_of_intfce", fields["elevation"].shape[0]))
    nx = int(model["nx"])
    ny = int(model["ny"])
    elev = _as_float_array(fields["elevation"], "elevation")
    if elev.shape != (ni, ny, nx):
        raise ValueError(
            f"elevation shape {elev.shape} != expected {(ni, ny, nx)}"
        )
    columns: List[np.ndarray] = [elev]
    for name in props:
        for suffix in ("", "_grad", "_pow"):
            key = name + suffix
            if key not in fields:
                raise ValueError(f"missing layer field: {key}")
            value = _as_float_array(fields[key], key)
            if value.shape != (ni, ny, nx):
                raise ValueError(
                    f"{key} shape {value.shape} != expected {(ni, ny, nx)}"
                )
            columns.append(value)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{media_type}\n")
        fh.write(f"{ni}\n")
        fh.write(
            f"{nx} {ny} {format(float(model['x0']), '.10g')} "
            f"{format(float(model['y0']), '.10g')} "
            f"{format(float(model['dx']), '.10g')} "
            f"{format(float(model['dy']), '.10g')}\n"
        )
        _write_numeric_rows(fh, columns)


def export_md3grd(path: str, model: Dict) -> None:
    """Write a regular-grid model dictionary to ``.md3grd``."""
    media_type = model["media_type"]
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(f"unsupported media_type: {media_type}")
    mt = MEDIA_TYPE_CODES[media_type]
    props = list(GRID_FIELDS[mt])[1:]
    ngz = [int(v) for v in model["ngz"]]
    ni = sum(ngz)
    nx = int(model["nx"])
    ny = int(model["ny"])
    fields = model["fields"]
    elev = _as_float_array(fields["elevation"], "elevation")
    if elev.shape != (ni, ny, nx):
        raise ValueError(
            f"elevation shape {elev.shape} != expected {(ni, ny, nx)}"
        )
    columns: List[np.ndarray] = [elev]
    for name in props:
        if name not in fields:
            raise ValueError(f"missing grid field: {name}")
        value = _as_float_array(fields[name], name)
        if value.shape != (ni, ny, nx):
            raise ValueError(
                f"{name} shape {value.shape} != expected {(ni, ny, nx)}"
            )
        columns.append(value)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{media_type}\n")
        fh.write(f"{len(ngz)}\n")
        fh.write(" ".join(str(v) for v in ngz) + "\n")
        fh.write(
            f"{nx} {ny} {format(float(model['x0']), '.10g')} "
            f"{format(float(model['y0']), '.10g')} "
            f"{format(float(model['dx']), '.10g')} "
            f"{format(float(model['dy']), '.10g')}\n"
        )
        _write_numeric_rows(fh, columns)


def import_md3lay(path: str) -> Dict:
    """Read a ``.md3lay`` file into a model dictionary (translation helper)."""
    tokens = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            for tok in line.split():
                if tok.startswith("#"):
                    break
                tokens.append(tok)
    it = iter(tokens)
    try:
        media_type = next(it)
        ni = int(next(it))
        nx = int(next(it))
        ny = int(next(it))
        x0 = float(next(it))
        y0 = float(next(it))
        dx = float(next(it))
        dy = float(next(it))
    except StopIteration as exc:
        raise ValueError(f"truncated md3lay header in {path}") from exc
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(f"unsupported media_type: {media_type}")
    props = list(MEDIA_FIELDS[MEDIA_TYPE_CODES[media_type]])
    names = ["elevation"]
    for name in props:
        names.extend([name, name + "_grad", name + "_pow"])
    total = ni * ny * nx
    data = np.empty((total, len(names)), dtype=np.float32)
    for r in range(total):
        for c, _ in enumerate(names):
            try:
                data[r, c] = float(next(it))
            except StopIteration as exc:
                raise ValueError(f"truncated md3lay data in {path}") from exc
    fields = {}
    for c, name in enumerate(names):
        fields[name] = torch.from_numpy(
            data[:, c].reshape(ni, ny, nx).copy()
        )
    return {
        "media_type": media_type,
        "media_type_code": int(MEDIA_TYPE_CODES[media_type]),
        "num_of_intfce": ni,
        "nx": nx,
        "ny": ny,
        "x0": x0,
        "y0": y0,
        "dx": dx,
        "dy": dy,
        "fields": fields,
    }


def import_md3grd(path: str) -> Dict:
    """Read a ``.md3grd`` file into a model dictionary (translation helper)."""
    tokens = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            tokens.extend(line.split())
    it = iter(tokens)
    try:
        media_type = next(it)
        nl = int(next(it))
        ngz = [int(next(it)) for _ in range(nl)]
        nx = int(next(it))
        ny = int(next(it))
        x0 = float(next(it))
        y0 = float(next(it))
        dx = float(next(it))
        dy = float(next(it))
    except StopIteration as exc:
        raise ValueError(f"truncated md3grd header in {path}") from exc
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(f"unsupported media_type: {media_type}")
    props = list(GRID_FIELDS[MEDIA_TYPE_CODES[media_type]])[1:]
    names = ["elevation"] + props
    ni = sum(ngz)
    total = ni * ny * nx
    data = np.empty((total, len(names)), dtype=np.float32)
    for r in range(total):
        for c, _ in enumerate(names):
            try:
                data[r, c] = float(next(it))
            except StopIteration as exc:
                raise ValueError(f"truncated md3grd data in {path}") from exc
    fields = {}
    for c, name in enumerate(names):
        fields[name] = torch.from_numpy(
            data[:, c].reshape(ni, ny, nx).copy()
        )
    return {
        "media_type": media_type,
        "media_type_code": int(MEDIA_TYPE_CODES[media_type]),
        "num_of_intfce": nl,
        "ngz": ngz,
        "nx": nx,
        "ny": ny,
        "x0": x0,
        "y0": y0,
        "dx": dx,
        "dy": dy,
        "fields": fields,
    }
