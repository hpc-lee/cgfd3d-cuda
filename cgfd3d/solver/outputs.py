"""Streaming NetCDF writers for 3D snapshots, stations, and receiver lines."""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import torch
from netCDF4 import Dataset

from ..config.models import SimulationConfig, SourceConfig


def estimate_snapshot_bytes(cfg: SimulationConfig, steps: int) -> int:
    """Estimate total snapshot output size in bytes."""
    is_acoustic = cfg.medium.kind == 1
    total = 0
    for snap in cfg.snapshots:
        if steps <= snap.time_start:
            frames = 0
        else:
            frames = (steps - 1 - snap.time_start) // snap.time_increment + 1
        npoints = (
            max(0, snap.count[0]) * max(0, snap.count[1])
            * max(0, snap.count[2])
        )
        ncomp = 0
        if snap.save_velocity:
            ncomp += 3
        if snap.save_stress:
            ncomp += 1 if is_acoustic else 6
        if snap.save_strain and not is_acoustic:
            ncomp += 6
        total += frames * npoints * ncomp * 4
    return total


def _create_f4_variable(ds: Dataset, name: str, dims):
    return ds.createVariable(name, "f4", dims)


def _to_netcdf_array(value):
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    return value.detach().cpu().contiguous().__array__()


def _compute_strain_traces(seismo, cmp_names, lam0: float, mu0: float):
    """Convert isotropic stress traces to strain (original 3D formulas)."""
    if isinstance(seismo, torch.Tensor):
        arr = seismo.detach().cpu().numpy()
    else:
        arr = np.asarray(seismo)
    idx = {name: i for i, name in enumerate(cmp_names)}
    Txx = np.asarray(arr[idx["Txx"]], dtype=np.float32)
    Tyy = np.asarray(arr[idx["Tyy"]], dtype=np.float32)
    Tzz = np.asarray(arr[idx["Tzz"]], dtype=np.float32)
    Txy = np.asarray(arr[idx["Txy"]], dtype=np.float32)
    Txz = np.asarray(arr[idx["Txz"]], dtype=np.float32)
    Tyz = np.asarray(arr[idx["Tyz"]], dtype=np.float32)

    lam = np.float32(lam0)
    mu = np.float32(mu0)
    E1 = np.float32((lam + mu) / (mu * (3.0 * lam + 2.0 * mu)))
    E2 = np.float32(-lam / (2.0 * mu * (3.0 * lam + 2.0 * mu)))
    E3 = np.float32(1.0 / mu)
    E0 = np.asarray(E2 * np.asarray(Txx + Tyy + Tzz, dtype=np.float32),
                    dtype=np.float32)
    diff = np.float32(E2 - E1)
    Exx = np.asarray(E0 - np.asarray(diff * Txx, dtype=np.float32),
                     dtype=np.float32)
    Eyy = np.asarray(E0 - np.asarray(diff * Tyy, dtype=np.float32),
                     dtype=np.float32)
    Ezz = np.asarray(E0 - np.asarray(diff * Tzz, dtype=np.float32),
                     dtype=np.float32)
    Exy = np.asarray(0.5 * E3 * Txy.astype(np.float64), dtype=np.float32)
    Exz = np.asarray(0.5 * E3 * Txz.astype(np.float64), dtype=np.float32)
    Eyz = np.asarray(0.5 * E3 * Tyz.astype(np.float64), dtype=np.float32)
    return {
        "Exx": Exx, "Eyy": Eyy, "Ezz": Ezz,
        "Exy": Exy, "Exz": Exz, "Eyz": Eyz,
    }


class _SnapshotWriter:
    def __init__(self, directory: str, meta: Dict[str, Any]):
        self.meta = meta
        self.nk = int(meta["nk"])
        self.nj = int(meta["nj"])
        self.ni = int(meta["ni"])
        path = os.path.join(directory, f"{meta['name']}.nc")
        self.ds = Dataset(path, "w", format="NETCDF3_64BIT_OFFSET")
        self.ds.createDimension("time", None)
        self.ds.createDimension("k", self.nk)
        self.ds.createDimension("j", self.nj)
        self.ds.createDimension("i", self.ni)
        self.time = _create_f4_variable(self.ds, "time", ("time",))
        self.variables = {}
        is_acoustic = int(meta["is_acoustic"]) == 1
        dims = ("time", "k", "j", "i")
        if int(meta["out_vel"]) == 1:
            for name in ("Vx", "Vy", "Vz"):
                self.variables[name] = _create_f4_variable(
                    self.ds, name, dims
                )
        if int(meta["out_stress"]) == 1:
            if is_acoustic:
                self.variables["Tii"] = _create_f4_variable(
                    self.ds, "Tii", dims
                )
            else:
                for name in ("Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz"):
                    self.variables[name] = _create_f4_variable(
                        self.ds, name, dims
                    )
        if int(meta["out_strain"]) == 1:
            if is_acoustic:
                # The original acoustic snapshot layout defines Eii but does
                # not populate it; keep the variable for format parity.
                self.ds.createVariable("Eii", "f4", dims)
            else:
                for name in ("Exx", "Eyy", "Ezz", "Exy", "Exz", "Eyz"):
                    self.variables[name] = _create_f4_variable(
                        self.ds, name, dims
                    )
        self.ds.setncattr(
            "first_index_to_snapshot_output",
            torch.tensor([
                int(meta["i1_to_glob"]),
                int(meta["j1_to_glob"]),
                int(meta["k1_to_glob"]),
            ], dtype=torch.int32).__array__(),
        )
        self.ds.setncattr(
            "first_index_in_this_thread_with_ghosts",
            torch.tensor([
                int(meta["i1"]), int(meta["j1"]), int(meta["k1"]),
            ], dtype=torch.int32).__array__(),
        )
        self.ds.setncattr(
            "index_stride_in_this_thread",
            torch.tensor([
                int(meta["di"]), int(meta["dj"]), int(meta["dk"]),
            ], dtype=torch.int32).__array__(),
        )
        self.offset = 0

    def append(self, snap_chunk: Dict[str, Any]) -> None:
        nframes = len(snap_chunk["times"])
        if nframes == 0:
            return
        sl = slice(self.offset, self.offset + nframes)
        self.time[sl] = _to_netcdf_array(snap_chunk["times"])
        for name, var in self.variables.items():
            data = torch.as_tensor(snap_chunk[name], dtype=torch.float32)
            var[sl, :, :, :] = _to_netcdf_array(
                data.reshape(nframes, self.nk, self.nj, self.ni)
            )
        self.offset += nframes

    def close(self) -> None:
        self.ds.close()


class _StationWriter:
    def __init__(self, directory: str, event: str,
                 stations: list, cmp_names: list, include_strain: bool):
        self.stations = stations
        self.cmp_names = list(cmp_names)
        self.include_strain = include_strain
        nsta = len(stations)
        self.nsta = nsta
        max_len = max([len(st["name"]) for st in stations] + [1])
        path = os.path.join(directory, f"{event}.stations.nc")
        self.ds = Dataset(path, "w", format="NETCDF3_64BIT_OFFSET")
        self.ds.createDimension("time", None)
        self.ds.createDimension("station", nsta)
        self.ds.createDimension("name_len", max_len)
        self.time = _create_f4_variable(self.ds, "time", ("time",))
        names_var = self.ds.createVariable(
            "station_name", "S1", ("station", "name_len")
        )
        buf = b"".join(
            st["name"].encode("utf-8")[:max_len].ljust(max_len, b" ")
            for st in stations
        )
        names_var[:] = [
            [bytes([c]) for c in buf[i * max_len:(i + 1) * max_len]]
            for i in range(nsta)
        ]
        x_var = _create_f4_variable(self.ds, "x", ("station",))
        y_var = _create_f4_variable(self.ds, "y", ("station",))
        z_var = _create_f4_variable(self.ds, "z", ("station",))
        x_var[:] = _to_netcdf_array(
            torch.tensor([st["x"] for st in stations], dtype=torch.float32)
        )
        y_var[:] = _to_netcdf_array(
            torch.tensor([st["y"] for st in stations], dtype=torch.float32)
        )
        z_var[:] = _to_netcdf_array(
            torch.tensor([st["z"] for st in stations], dtype=torch.float32)
        )
        self.variables = {
            name: _create_f4_variable(self.ds, name, ("time", "station"))
            for name in self.cmp_names
        }
        if include_strain:
            for name in ("Exx", "Eyy", "Ezz", "Exy", "Exz", "Eyz"):
                self.variables[name] = _create_f4_variable(
                    self.ds, name, ("time", "station")
                )
        self.offset = 0

    def append(self, chunk: Dict[str, Any]) -> None:
        n = int(chunk["nsteps"])
        if n == 0:
            return
        sl = slice(self.offset, self.offset + n)
        self.time[sl] = _to_netcdf_array(chunk["times"])
        data = torch.as_tensor(chunk["receivers"], dtype=torch.float32)
        for icmp, name in enumerate(self.cmp_names):
            self.variables[name][sl, :] = _to_netcdf_array(
                data[:, icmp, :].T
            )
        if self.include_strain:
            out = {
                key: np.empty((n, self.nsta), dtype=np.float32)
                for key in ("Exx", "Eyy", "Ezz", "Exy", "Exz", "Eyz")
            }
            for i, st in enumerate(self.stations):
                traces = _compute_strain_traces(
                    data[i], self.cmp_names,
                    float(st["lam0"]), float(st["mu0"]),
                )
                for key in out:
                    out[key][:, i] = traces[key]
            for key, arr in out.items():
                self.variables[key][sl, :] = _to_netcdf_array(arr)
        self.offset += n

    def close(self) -> None:
        self.ds.close()


class _LineWriter:
    def __init__(self, directory: str, event: str, line: Dict[str, Any],
                 cmp_names: list):
        self.cmp_names = list(cmp_names)
        self.line = line
        nr = int(line["nr"])
        self.nr = nr
        path = os.path.join(directory, f"{event}.{line['name']}.nc")
        self.ds = Dataset(path, "w", format="NETCDF3_64BIT_OFFSET")
        self.ds.createDimension("time", None)
        self.ds.createDimension("record", nr)
        self.time = _create_f4_variable(self.ds, "time", ("time",))
        seq_var = self.ds.createVariable("seq", "i4", ("record",))
        seq_var[:] = torch.tensor(
            line["recv_seq"], dtype=torch.int32
        ).__array__()
        x_var = _create_f4_variable(self.ds, "x", ("record",))
        y_var = _create_f4_variable(self.ds, "y", ("record",))
        z_var = _create_f4_variable(self.ds, "z", ("record",))
        x_var[:] = _to_netcdf_array(
            torch.tensor(line["recv_x"], dtype=torch.float32)
        )
        y_var[:] = _to_netcdf_array(
            torch.tensor(line["recv_y"], dtype=torch.float32)
        )
        z_var[:] = _to_netcdf_array(
            torch.tensor(line["recv_z"], dtype=torch.float32)
        )
        self.variables = {
            name: _create_f4_variable(self.ds, name, ("time", "record"))
            for name in self.cmp_names
        }
        self.offset = 0

    def append(self, chunk: Dict[str, Any], data: torch.Tensor) -> None:
        n = int(chunk["nsteps"])
        if n == 0:
            return
        sl = slice(self.offset, self.offset + n)
        self.time[sl] = _to_netcdf_array(chunk["times"])
        arr = torch.as_tensor(data, dtype=torch.float32)
        for icmp, name in enumerate(self.cmp_names):
            self.variables[name][sl, :] = _to_netcdf_array(
                arr[:, icmp, :].T
            )
        self.offset += n

    def close(self) -> None:
        self.ds.close()


_PGVAD_NAMES = (
    "PGV", "PGVh", "PGVx", "PGVy", "PGVz",
    "PGA", "PGAh", "PGAx", "PGAy", "PGAz",
    "PGD", "PGDh", "PGDx", "PGDy", "PGDz",
)


def write_pgvad_file(directory: str, pg: torch.Tensor, nx: int, ny: int,
                     ni: int, nj: int, px: int = 0, py: int = 0,
                     pz: int = 0, global_start=(0, 0)) -> None:
    """Write the free-surface PGV/PGA/PGD file (full ghost-inclusive plane)."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(
        directory, f"PG_V_A_D_px{int(px)}_py{int(py)}_pz{int(pz)}.nc"
    )
    arr = torch.as_tensor(pg, dtype=torch.float32).reshape(
        len(_PGVAD_NAMES), ny, nx
    )
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("j", ny)
        ds.createDimension("i", nx)
        for name in _PGVAD_NAMES:
            ds.createVariable(name, "f4", ("j", "i"))
        ds.setncattr(
            "global_index_of_first_physical_points",
            torch.tensor(global_start, dtype=torch.int32).__array__(),
        )
        ds.setncattr(
            "count_index_of_physical_points",
            torch.tensor([ni, nj], dtype=torch.int32).__array__(),
        )
        ds.setncattr(
            "coords_of_mpi_topo",
            torch.tensor([px, py, pz], dtype=torch.int32).__array__(),
        )
        for q, name in enumerate(_PGVAD_NAMES):
            ds.variables[name][:] = _to_netcdf_array(arr[q])


class OutputWriters:
    """Create all output files before the run and append each chunk."""

    def __init__(self, cfg: SimulationConfig, meta: Dict[str, Any],
                 src_cfg: SourceConfig):
        out_dir = cfg.output.directory
        os.makedirs(out_dir, exist_ok=True)
        self.snapshots = [
            _SnapshotWriter(out_dir, snap) for snap in meta["snapshots"]
        ]
        stations = meta["receivers"]
        self.stations = None
        if stations:
            self.stations = _StationWriter(
                out_dir, src_cfg.evtnm, stations, meta["cmp_names"],
                int(meta["medium_type"]) == 2,
            )
        self.lines = [
            _LineWriter(out_dir, src_cfg.evtnm, line, meta["cmp_names"])
            for line in meta["lines"]
        ]

    def write(self, chunk: Dict[str, Any]) -> None:
        for snap_chunk in chunk["snapshots"]:
            self.snapshots[int(snap_chunk["index"])].append(snap_chunk)
        if self.stations is not None:
            self.stations.append(chunk)
        for idx, line_data in enumerate(chunk["lines"]):
            self.lines[idx].append(chunk, line_data)

    def close(self) -> None:
        writers = [*self.snapshots, self.stations, *self.lines]
        for writer in writers:
            if writer is not None:
                writer.close()
