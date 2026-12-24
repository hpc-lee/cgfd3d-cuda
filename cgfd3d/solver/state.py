"""PyTorch-owned 3D wavefield and PML auxiliary time levels."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch

_LOWMEM_CHUNK_ELEMS = 1 << 22
_LOWMEM_ABLEXP_ROWS = 32


class WaveLevels:
    """Four-level wave/PML state with Python-side RK and ABLEXP helpers."""

    def __init__(
        self,
        wave: torch.Tensor,
        ncmp: int,
        nz: int,
        ny: int,
        nx: int,
        ablexp_ex: torch.Tensor | None = None,
        ablexp_ey: torch.Tensor | None = None,
        ablexp_ez: torch.Tensor | None = None,
        bounds: Tuple[int, int, int, int, int, int] = (3, 0, 3, 0, 3, 0),
        aux: torch.Tensor | None = None,
        ablexp_enabled: bool = False,
    ) -> None:
        if wave.ndim == 4:
            wave = wave.reshape(wave.shape[0], wave.shape[1], -1)
        if wave.ndim != 3 or int(wave.shape[0]) != 4:
            raise ValueError(
                "wave state must have shape (4, ncmp, siz_icmp)"
            )
        self.wave = wave
        self._lowmem = bool(wave.dtype == torch.float16)
        self.pre = wave[0]
        self.tmp = wave[1]
        self.rhs = wave[2]
        self.end = wave[3]
        self.aux = (
            aux if (aux is not None and aux.ndim == 2 and
                    int(aux.shape[0]) == 4 and int(aux.shape[1]) > 0)
            else None
        )
        if self.aux is not None:
            self.aux_pre = self.aux[0]
            self.aux_tmp = self.aux[1]
            self.aux_rhs = self.aux[2]
            self.aux_end = self.aux[3]
        else:
            self.aux_pre = self.aux_tmp = None
            self.aux_rhs = self.aux_end = None
        self.ncmp = int(ncmp)
        self.nz = int(nz)
        self.ny = int(ny)
        self.nx = int(nx)
        self.wave_numel = self.ncmp * self.nz * self.ny * self.nx
        self._ablexp_ex = ablexp_ex
        self._ablexp_ey = ablexp_ey
        self._ablexp_ez = ablexp_ez
        self._bounds = tuple(int(v) for v in bounds)
        self._ablexp_enabled = bool(ablexp_enabled)

    @classmethod
    def from_buffers(
        cls,
        buffers: Dict[str, torch.Tensor],
        boundary_data: Dict[str, Any],
        boundary_params: Dict[str, Any],
        ncmp: int,
        nx: int,
        ny: int,
        nz: int,
        bounds: Tuple[int, int, int, int, int, int] = (3, 0, 3, 0, 3, 0),
        ablexp_enabled: bool = False,
    ) -> "WaveLevels":
        del boundary_params
        wave = buffers["wave"]
        aux = buffers.get("pml_aux")
        return cls(
            wave,
            ncmp,
            nz,
            ny,
            nx,
            buffers.get("boundary_ablexp_Ex"),
            buffers.get("boundary_ablexp_Ey"),
            buffers.get("boundary_ablexp_Ez"),
            bounds=bounds,
            aux=aux,
            ablexp_enabled=ablexp_enabled,
        )

    def _lowmem_component_chunks(self):
        comp_size = self.nz * self.ny * self.nx
        for c in range(self.ncmp):
            base = c * comp_size
            for off in range(0, comp_size, _LOWMEM_CHUNK_ELEMS):
                yield slice(
                    base + off,
                    base + min(off + _LOWMEM_CHUNK_ELEMS, comp_size),
                )

    def rk_combine_tmp(self, coef_a: float) -> None:
        if not self._lowmem:
            torch.add(self.pre, self.rhs, alpha=float(coef_a), out=self.tmp)
        else:
            a = float(coef_a)
            pre = self.pre.reshape(-1)
            rhs = self.rhs.reshape(-1)
            tmp = self.tmp.reshape(-1)
            for sl in self._lowmem_component_chunks():
                p32 = pre[sl].to(torch.float32)
                r32 = rhs[sl].to(torch.float32)
                tmp[sl].copy_(
                    torch.add(p32, r32, alpha=a).to(torch.float16)
                )
        if self.aux is not None:
            torch.add(
                self.aux_pre, self.aux_rhs, alpha=float(coef_a),
                out=self.aux_tmp,
            )

    def apply_ablexp(self) -> None:
        """Multiply the active end layer by min(Ex, Ey, Ez) (pyTorch path)."""
        if not self._ablexp_enabled:
            return
        if (self._ablexp_ex is None or self._ablexp_ey is None or
                self._ablexp_ez is None):
            return
        ni1, ni2, nj1, nj2, nk1, nk2 = self._bounds
        if ni2 < ni1 or nj2 < nj1 or nk2 < nk1:
            return
        # ABLEXP damps the base wavefield components (9 elastic or 4
        # acoustic); GMB memory variables are left untouched as in the
        # reference solver.
        nbase = 4 if self.ncmp == 4 else min(9, self.ncmp)
        wave = self.end[:nbase * self.nz * self.ny * self.nx].view(
            nbase, self.nz, self.ny, self.nx
        )
        ex = self._ablexp_ex[ni1:ni2 + 1].reshape(1, 1, 1, -1)
        ey = self._ablexp_ey[nj1:nj2 + 1].reshape(1, 1, -1, 1)
        if not self._lowmem:
            ez = self._ablexp_ez[nk1:nk2 + 1].reshape(1, -1, 1, 1)
            mask = torch.minimum(torch.minimum(ex, ey), ez)
            region = wave[:, nk1:nk2 + 1, nj1:nj2 + 1, ni1:ni2 + 1]
            region.mul_(mask)
        else:
            for c in range(nbase):
                for kk in range(nk1, nk2 + 1, _LOWMEM_ABLEXP_ROWS):
                    ke = min(kk + _LOWMEM_ABLEXP_ROWS, nk2 + 1)
                    ez = self._ablexp_ez[kk:ke].reshape(1, -1, 1, 1)
                    mask = torch.minimum(torch.minimum(ex, ey), ez)
                    region = wave[c, kk:ke, nj1:nj2 + 1, ni1:ni2 + 1]
                    vals = region.to(torch.float32) * mask
                    region.copy_(vals.to(torch.float16))

    def rotate_levels(self) -> None:
        self.pre, self.end = self.end, self.pre
        if self.aux is not None:
            self.aux_pre, self.aux_end = self.aux_end, self.aux_pre
