"""Optional CUDA path for grid/layer equivalent-medium evaluation."""

from __future__ import annotations

import os
from typing import Any, Dict, List

import torch

from .io.media import ANISO_COMPONENT_NAMES
from .medium_common import make_xy_vectors
from .numeric import f32

_METHOD_CODES = {"loc": 0, "har": 1, "ari": 2}


def enabled(num_points: int) -> bool:
    """Return True when the CUDA equivalent-medium path should be used."""
    mode = os.environ.get("CGFD3D_MEDIUM_CUDA", "auto").strip().lower()
    if mode in ("0", "off", "false", "no", "cpu"):
        return False
    if not torch.cuda.is_available():
        return False
    try:
        from . import _cuda
        if not hasattr(_cuda, "medium_evaluate"):
            return False
    except Exception:
        return False
    # 3D equivalent-medium evaluation always uses CUDA when available.
    # Auto/force modes both select the GPU; CGFD3D_MEDIUM_CUDA=0 above is the
    # explicit CPU fallback.  num_points is kept for API compatibility.
    return True


def _output_names(kind: int) -> List[str]:
    if kind == 0:
        return ["var"]
    if kind == 1:
        return ["rho", "kappa"]
    if kind == 2:
        return ["rho", "lambda", "mu"]
    if kind == 3:
        return ["rho", "c11", "c13", "c33", "c55", "c66"]
    if kind == 4:
        return list(ANISO_COMPONENT_NAMES)
    raise RuntimeError(f"unsupported medium kind: {kind}")


def _bounds(model: Dict[str, Any]):
    nx = int(model["NX"])
    ny = int(model["NY"])
    minx = float(model["MINX"])
    miny = float(model["MINY"])
    dx = float(model["DX"])
    dy = float(model["DY"])
    maxx = f32(f32(f32(float(nx - 1)) * dx) + minx)
    maxy = f32(f32(f32(float(ny - 1)) * dy) + miny)
    return minx, miny, maxx, maxy


def _evaluate(
    inputs,
    model: Dict[str, Any],
    kind: int,
    method: str,
    coords: Dict[str, Any],
    mt: int,
    props: List[str],
    fields: Dict[str, torch.Tensor],
    is_layer: bool,
) -> Dict[str, torch.Tensor]:
    from . import _cuda

    method_code = _METHOD_CODES[method]
    device = torch.device("cuda", torch.cuda.current_device())
    if is_layer:
        field_order = ["elevation"]
        for name in props:
            field_order.extend([name, name + "_grad", name + "_pow"])
    else:
        field_order = ["elevation"] + list(props)
    fields_flat = torch.stack(
        [fields[name].detach().to(dtype=torch.float32).contiguous()
         for name in field_order],
        dim=0,
    ).to(device=device).contiguous()

    nz, ny, nx = int(coords["nz"]), int(coords["ny"]), int(coords["nx"])
    x = coords["x"].detach().reshape(-1).to(
        device=device, dtype=torch.float32
    ).contiguous()
    y = coords["y"].detach().reshape(-1).to(
        device=device, dtype=torch.float32
    ).contiguous()
    z = coords["z"].detach().reshape(-1).to(
        device=device, dtype=torch.float32
    ).contiguous()
    xvec_cpu, yvec_cpu = make_xy_vectors(model)
    xvec = xvec_cpu.detach().to(device=device, dtype=torch.float32).contiguous()
    yvec = yvec_cpu.detach().to(device=device, dtype=torch.float32).contiguous()

    NI = int(model["NI"])
    NYm = int(model["NY"])
    NXm = int(model["NX"])
    if int(fields_flat.shape[1]) != NI or int(fields_flat.shape[2]) != NYm \
            or int(fields_flat.shape[3]) != NXm:
        raise RuntimeError("medium field shape mismatch for CUDA evaluation")

    if is_layer:
        NL = 0
        mark_rows: List[int] = []
        layer_indx: List[int] = []
    else:
        NL = int(model["NL"])
        ngz = [int(v) for v in model["NGz"]]
        mark_rows = []
        cum = 0
        for li in range(NL):
            mark_rows.append(cum)
            cum += ngz[li]
        layer_indx = []
        cum = 0
        for li in range(NL - 1):
            cum += ngz[li]
            layer_indx.append(cum)

    minx, miny, maxx, maxy = _bounds(model)
    names = _output_names(int(kind))
    out_tensors = [
        torch.empty((nz, ny, nx), dtype=torch.float32, device=device)
        for _ in names
    ]

    _cuda.medium_evaluate(
        fields_flat,
        x, y, z,
        xvec, yvec,
        1 if is_layer else 0,
        int(kind), method_code, int(mt),
        nz, ny, nx,
        NI, NYm, NXm, NL, len(props),
        mark_rows, layer_indx,
        float(minx), float(miny), float(maxx), float(maxy),
        out_tensors,
    )
    return {
        name: tensor.cpu().contiguous()
        for name, tensor in zip(names, out_tensors)
    }


def evaluate_grid(inputs, model: Dict[str, Any], kind: int, method: str,
                  coords: Dict[str, Any], mt: int, props: List[str],
                  fields: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return _evaluate(
        inputs, model, kind, method, coords, mt, props, fields,
        is_layer=False,
    )


def evaluate_layer(inputs, model: Dict[str, Any], kind: int, method: str,
                   coords: Dict[str, Any], mt: int, props: List[str],
                   fields: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return _evaluate(
        inputs, model, kind, method, coords, mt, props, fields,
        is_layer=True,
    )
