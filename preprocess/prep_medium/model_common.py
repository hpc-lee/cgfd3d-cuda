"""Shared 3-D basin geometry and model-assembly helpers for medium generators."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

F32 = torch.float32
NGHOST = 3

# Default sampling used by the original 3-D MATLAB example models: the mesh
# includes three ghost columns/rows around the physical simulation domain.
DEFAULT_NX = 126
DEFAULT_NY = 106
DEFAULT_X0 = -300.0
DEFAULT_Y0 = -300.0
DEFAULT_DX = 100.0
DEFAULT_DY = 100.0


def xy_grid(nx: int = DEFAULT_NX, ny: int = DEFAULT_NY,
            x0: float = DEFAULT_X0, y0: float = DEFAULT_Y0,
            dx: float = DEFAULT_DX, dy: float = DEFAULT_DY):
    """Return ``(x2d, y2d, x1d, y1d)`` with ``x2d/y2d`` shape ``(ny, nx)``."""
    x1d = x0 + torch.arange(int(nx), dtype=torch.float64) * float(dx)
    y1d = y0 + torch.arange(int(ny), dtype=torch.float64) * float(dy)
    x2d = x1d.view(1, -1).expand(int(ny), int(nx)).contiguous()
    y2d = y1d.view(-1, 1).expand(int(ny), int(nx)).contiguous()
    return x2d, y2d, x1d, y1d


def basin_elevations(x2d: torch.Tensor, y2d: torch.Tensor,
                     x1d: torch.Tensor, y1d: torch.Tensor,
                     dx: float = DEFAULT_DX,
                     basin_radius_factor: float = 15.0,
                     depth_basin: float = 3000.0,
                     depth_bottom: float = 10000.0) -> List[torch.Tensor]:
    """Build the four basin-model interface elevations (shallow -> deep).

    The geometry follows the original 3-D MATLAB basin model: a flat free
    surface, a circular basin bottom centred near column 50 / row 53, a
    sinusoidal third interface, and a flat bottom.  When a custom mesh is too
    small for the original centre indices, the nearest valid sample is used.
    """
    ny, nx = x2d.shape
    ix = min(49, nx - 1)
    iy = min(52, ny - 1)
    basin_x0 = float(x1d[ix])
    basin_y0 = float(y1d[iy])
    radius = float(basin_radius_factor) * float(dx)
    length_x = float(x1d[-1] - x1d[0])
    length_y = float(y1d[-1] - y1d[0])
    r2d = torch.sqrt((x2d - basin_x0) ** 2 + (y2d - basin_y0) ** 2)
    inside = r2d <= radius
    basin = torch.zeros_like(x2d)
    basin[inside] = -torch.sqrt(
        torch.clamp(radius * radius - r2d[inside] ** 2, min=0.0)
    )
    topo_elev = (
        torch.cos(3.0 * x2d / length_x * 2.0 * torch.pi)
        * torch.cos(1.0 * y2d / length_y * 2.0 * torch.pi)
        * 5.0 * float(dx)
        - float(depth_basin)
    )
    flat = torch.zeros_like(x2d)
    return [
        flat,
        basin,
        topo_elev,
        torch.full_like(x2d, -float(depth_bottom)),
    ]


def _broadcast_field(value, shape: Tuple[int, int]) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        t = value.to(dtype=torch.float32)
        if tuple(t.shape) != shape:
            t = t.expand(shape)
    else:
        t = torch.full(shape, float(value), dtype=torch.float32)
    return t.contiguous()


def make_layer_model(media_type: str, elevs: Sequence[torch.Tensor],
                     layers: Sequence[Dict[str, Tuple]]) -> Dict:
    """Assemble a layered model dictionary from per-interface specifications.

    ``elevs`` has one ``(ny, nx)`` elevation per interface. ``layers`` has
    one entry per interface; each maps a medium property name to
    ``(base, grad, pow)`` where each element is a scalar or a tensor of shape
    ``(ny, nx)``.  Missing ``grad``/``pow`` default to ``0`` and ``1``.
    """
    from cgfd3d.io.media import MEDIA_FIELDS, MEDIA_TYPE_CODES

    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(f"unsupported media_type: {media_type}")
    mt = MEDIA_TYPE_CODES[media_type]
    props = list(MEDIA_FIELDS[mt])
    ni = len(elevs)
    if ni < 1 or len(layers) != ni:
        raise ValueError("elevs and layers must have the same nonzero length")
    shape = tuple(elevs[0].shape)
    fields: Dict[str, torch.Tensor] = {
        "elevation": torch.stack(
            [_broadcast_field(e, shape) for e in elevs], dim=0
        )
    }
    for name in props:
        base_list = []
        grad_list = []
        pow_list = []
        for ilay, layer in enumerate(layers):
            if name not in layer:
                raise ValueError(f"layer {ilay}: missing property {name}")
            spec = layer[name]
            if isinstance(spec, (tuple, list)):
                base = spec[0]
                grad = spec[1] if len(spec) > 1 else 0.0
                pwr = spec[2] if len(spec) > 2 else 1.0
            else:
                base, grad, pwr = spec, 0.0, 1.0
            base_list.append(_broadcast_field(base, shape))
            grad_list.append(_broadcast_field(grad, shape))
            pow_list.append(_broadcast_field(pwr, shape))
        fields[name] = torch.stack(base_list, dim=0)
        fields[name + "_grad"] = torch.stack(grad_list, dim=0)
        fields[name + "_pow"] = torch.stack(pow_list, dim=0)
    x2d, y2d, x1d, y1d = None, None, None, None
    return {
        "media_type": media_type,
        "media_type_code": int(mt),
        "num_of_intfce": ni,
        "nx": int(shape[1]),
        "ny": int(shape[0]),
        "fields": fields,
    }


def make_grid_model(media_type: str, ngz: Sequence[int],
                    elevation: torch.Tensor,
                    props: Dict[str, torch.Tensor],
                    nx: int, ny: int, x0: float, y0: float,
                    dx: float, dy: float) -> Dict:
    """Assemble a regular-grid model dictionary (``.md3grd`` layout)."""
    from cgfd3d.io.media import GRID_FIELDS, MEDIA_TYPE_CODES

    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(f"unsupported media_type: {media_type}")
    mt = MEDIA_TYPE_CODES[media_type]
    ngz_list = [int(v) for v in ngz]
    ni = sum(ngz_list)
    shape = (ni, int(ny), int(nx))
    elev = torch.as_tensor(elevation, dtype=torch.float32)
    if tuple(elev.shape) != shape:
        raise ValueError(
            f"elevation shape {tuple(elev.shape)} != expected {shape}"
        )
    names = list(GRID_FIELDS[mt])[1:]
    fields = {"elevation": elev.contiguous()}
    for name in names:
        if name not in props:
            raise ValueError(f"missing grid property: {name}")
        value = torch.as_tensor(props[name], dtype=torch.float32)
        if tuple(value.shape) != shape:
            raise ValueError(
                f"{name} shape {tuple(value.shape)} != expected {shape}"
            )
        fields[name] = value.contiguous()
    return {
        "media_type": media_type,
        "media_type_code": int(mt),
        "num_of_intfce": len(ngz_list),
        "ngz": ngz_list,
        "nx": int(nx),
        "ny": int(ny),
        "x0": float(x0),
        "y0": float(y0),
        "dx": float(dx),
        "dy": float(dy),
        "fields": fields,
    }


def layer_rows_from_columns(x1d: torch.Tensor, y1d: torch.Tensor,
                            elevs: Sequence[torch.Tensor],
                            props: Sequence[Dict[str, Tuple]]
                            ) -> Tuple[List[torch.Tensor], Dict[str, torch.Tensor]]:
    """Sample a horizontal layer model from one-dimensional property curves.

    ``elevs`` and each ``props[ilay][name] = (base, grad, pow)`` may contain
    scalars or 1-D arrays sampled along ``x1d``; values are broadcast over y.
    Returns ``(elev_list, fields)`` where each field has shape ``(ni, ny, nx)``.
    """
    nx = int(x1d.numel())
    ny = int(y1d.numel())
    shape = (ny, nx)
    ni = len(elevs)

    def to_2d(val):
        if isinstance(val, torch.Tensor):
            t = val.to(dtype=torch.float32)
            if t.ndim == 1:
                t = t.view(1, nx).expand(ny, nx)
            elif tuple(t.shape) == shape:
                pass
            else:
                t = t.expand(shape)
            return t.contiguous()
        return torch.full(shape, float(val), dtype=torch.float32)

    elev_list = [to_2d(e) for e in elevs]
    # Discover property names from the first layer.
    names = list(props[0].keys())
    fields: Dict[str, torch.Tensor] = {
        "elevation": torch.stack(elev_list, dim=0)
    }
    for name in names:
        base_l, grad_l, pow_l = [], [], []
        for ilay in range(ni):
            spec = props[ilay][name]
            if isinstance(spec, (tuple, list)):
                base = spec[0]
                grad = spec[1] if len(spec) > 1 else 0.0
                pwr = spec[2] if len(spec) > 2 else 1.0
            else:
                base, grad, pwr = spec, 0.0, 1.0
            base_l.append(to_2d(base))
            grad_l.append(to_2d(grad))
            pow_l.append(to_2d(pwr))
        fields[name] = torch.stack(base_l, dim=0)
        fields[name + "_grad"] = torch.stack(grad_l, dim=0)
        fields[name + "_pow"] = torch.stack(pow_l, dim=0)
    return elev_list, fields


def build_layered_grid_rows(elevs: Sequence[torch.Tensor],
                            ngz: Sequence[int],
                            layer_props: Sequence[Dict[str, Tuple]],
                            bottom_dz: float = 100.0):
    """Sample vertical rows inside each layer for a ``.md3grd`` model.

    ``elevs`` supplies the top/bottom elevations of the layers (``len(ngz)``
    boundaries, or ``len(ngz)+1`` where the last layer bottom is extrapolated
    by ``(ngz[-1]-1)*bottom_dz``).  Property values are sample-wise scalars or
    ``(ny, nx)`` tensors interpolated vertically with the same linear rule as
    the MATLAB grid generator.
    """
    nl = len(ngz)
    if len(elevs) == nl:
        elev_boundaries = list(elevs)
    elif len(elevs) == nl + 1:
        elev_boundaries = list(elevs[:nl])
    else:
        raise ValueError("elevs must have len(ngz) or len(ngz)+1 entries")
    nx = int(elev_boundaries[0].shape[1])
    ny = int(elev_boundaries[0].shape[0])
    total = sum(int(v) for v in ngz)
    names = list(layer_props[0].keys())
    elevation = torch.zeros((total, ny, nx), dtype=torch.float32)
    props = {name: torch.zeros((total, ny, nx), dtype=torch.float32)
             for name in names}
    k0 = 0
    for ilay, npts in enumerate(ngz):
        npts = int(npts)
        top = torch.as_tensor(elev_boundaries[ilay], dtype=torch.float32)
        if ilay + 1 < len(elev_boundaries):
            bot = torch.as_tensor(elev_boundaries[ilay + 1],
                                  dtype=torch.float32)
        else:
            bot = top - float(max(npts - 1, 0)) * float(bottom_dz)
        for ipt in range(npts):
            j = k0 + ipt
            if npts == 1:
                frac = 0.0
            else:
                frac = float(ipt) / float(npts - 1)
            elevation[j] = top + (bot - top) * frac
            for name in names:
                spec = layer_props[ilay][name]
                if isinstance(spec, (tuple, list)):
                    value = spec[0]
                else:
                    value = spec
                if isinstance(value, torch.Tensor):
                    value = value.to(dtype=torch.float32)
                    if tuple(value.shape) != (ny, nx):
                        value = value.expand(ny, nx)
                    props[name][j] = value
                else:
                    props[name][j] = float(value)
        k0 += npts
    return elevation, props
