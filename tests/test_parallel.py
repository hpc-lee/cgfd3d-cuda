"""Tests for 3D domain decomposition and local MPI preparation."""

import json
import os
import tempfile
import unittest

import torch

from cgfd3d.config.models import (
    BoundaryConfig,
    BoundarySideConfig,
    GridConfig,
)
from cgfd3d.fd import build_fd_tables
from cgfd3d.grid import (
    _METRIC_NAMES,
    calc_metric,
    calc_metric_local,
    export_metric,
    generate_cartesian,
    generate_local_grid,
    import_coords,
    import_metric_local,
)
from cgfd3d.io.media import read_grid_media_file
from cgfd3d.io.netcdf import (
    read_coord_file,
    write_coord_file,
    write_metric_file,
)
from cgfd3d.io.source import parse_source_file
from cgfd3d.io.station import parse_station_file
from cgfd3d.locate import resolve_stations
from cgfd3d.medium import build_medium
from cgfd3d.parallel import (
    NGHOSTS,
    _axis_partition,
    local_boundary_dict,
    make_partition,
    mpi_launched,
    pml_layers_from_boundaries,
)
from cgfd3d.source import localize_sources_local
from cgfd3d.solver.inputs import SolverInputs


def _pml_boundaries(layers_x=(2, 2), layers_y=(2, 2), layers_z=(2, 0)):
    def side(n):
        if n:
            return BoundarySideConfig(
                type="cfspml", number_of_layers=n,
                alpha_max=3.0, beta_max=2.5, ref_vel=5000.0,
            )
        return BoundarySideConfig(type="none")

    return BoundaryConfig(
        x_left=side(layers_x[0]), x_right=side(layers_x[1]),
        y_front=side(layers_y[0]), y_back=side(layers_y[1]),
        z_bottom=side(layers_z[0]), z_top=side(layers_z[1]),
    )


def _write_curved_coords(directory, ni, nj, nk):
    i = torch.arange(ni, dtype=torch.float32)[None, None, :]
    j = torch.arange(nj, dtype=torch.float32)[None, :, None]
    k = torch.arange(nk, dtype=torch.float32)[:, None, None]
    x = (i * 50.0 + 5.0 * torch.sin(j * 0.31)
         + 2.0 * torch.sin(k * 0.23)).expand(nk, nj, ni).contiguous()
    y = (j * 50.0 + 4.0 * torch.sin(i * 0.27)
         + 3.0 * torch.cos(k * 0.19) + 20.0).expand(
             nk, nj, ni
         ).contiguous()
    z = (-800.0 + k * 50.0
         + 3.0 * torch.sin(i * 0.21) * torch.cos(j * 0.17)).expand(
             nk, nj, ni
         ).contiguous()
    write_coord_file(directory, x, y, z, ni, nj, nk)


class TestPartition(unittest.TestCase):
    def test_axis_rule_matches_gd_t(self):
        part = make_partition(
            (20, 18, 16), 8,
            _pml_boundaries((1, 2), (2, 1), (2, 0)),
            process_grid=(2, 2, 2),
        )
        # Rule: effective = total + pml_low + pml_high; avg/rem; subtract
        # boundary PML layers; remainder goes to lower coordinates.
        for axis, part_axis in (("x", part.x), ("y", part.y),
                                ("z", part.z)):
            total = part_axis.total
            p0, p1 = part_axis.pml_low, part_axis.pml_high
            eff = total + p0 + p1
            avg, rem = divmod(eff, part_axis.nprocs)
            sizes = []
            starts = []
            cursor = 0
            for coord in range(part_axis.nprocs):
                n = avg - (p0 if coord == 0 else 0) \
                    - (p1 if coord == part_axis.nprocs - 1 else 0) \
                    + (1 if coord < rem else 0)
                sizes.append(n)
                starts.append(cursor)
                cursor += n
            self.assertEqual(list(part_axis.sizes), sizes, axis)
            self.assertEqual(list(part_axis.starts), starts, axis)
            self.assertEqual(cursor, total, axis)
        self.assertEqual(part.nprocs, 8)
        for rank in range(8):
            ix, iy, iz = part.coords(rank)
            self.assertEqual(part.rank(ix, iy, iz), rank)
            gi0, gj0, gk0, ni, nj, nk = part.block(ix, iy, iz)
            self.assertEqual((gi0, gj0, gk0),
                             (part.x.starts[ix], part.y.starts[iy],
                              part.z.starts[iz]))
            self.assertEqual((ni, nj, nk),
                             (part.x.sizes[ix], part.y.sizes[iy],
                              part.z.sizes[iz]))
        self.assertEqual(part.rank(0, 0, 0), 0)
        self.assertEqual(part.rank(1, 0, 0), 4)
        self.assertEqual(part.rank(0, 1, 0), 2)
        self.assertEqual(part.rank(0, 0, 1), 1)

    def test_neighbors_six_faces(self):
        part = make_partition((16, 16, 16), 8, None,
                              process_grid=(2, 2, 2))
        mid = part.neighbors(0, 0, 0)
        self.assertEqual(mid, {
            "x_low": None, "x_high": 4,
            "y_front": None, "y_back": 2,
            "z_low": None, "z_high": 1,
        })
        corner = part.neighbors(1, 1, 1)
        self.assertEqual(corner, {
            "x_low": 3, "x_high": None,
            "y_front": 5, "y_back": None,
            "z_low": 6, "z_high": None,
        })
        all_neighbors = set()
        for rank in range(8):
            ix, iy, iz = part.coords(rank)
            for value in part.neighbors(ix, iy, iz).values():
                if value is not None:
                    all_neighbors.add((rank, value))
        self.assertEqual(len(all_neighbors), 24)  # 12 faces * 2 directions

    def test_partition_validation(self):
        with self.assertRaisesRegex(ValueError, "multiply"):
            make_partition((16, 16, 16), 4, None, process_grid=(2, 1, 1))
        with self.assertRaisesRegex(ValueError, "average"):
            make_partition((10, 10, 10), 2, None, process_grid=(2, 1, 1))
        with self.assertRaisesRegex(ValueError, "PML layers"):
            make_partition(
                (10, 16, 16), 2, _pml_boundaries((12, 0), (0, 0), (0, 0)),
                process_grid=(2, 1, 1),
            )
        with self.assertRaisesRegex(ValueError, "process_grid"):
            make_partition((16, 16, 16), 2, None, process_grid=None)
        with self.assertRaises(ValueError):
            _axis_partition(0, 0, 0, 1, nghosts=NGHOSTS)
        with self.assertRaises(ValueError):
            _axis_partition(16, 0, 0, 0, nghosts=NGHOSTS)

    def test_pml_layers_extraction(self):
        b = BoundaryConfig(
            x_left=BoundarySideConfig(type="cfspml", number_of_layers=2),
            x_right=BoundarySideConfig(type="ablexp", number_of_layers=3),
            y_front=BoundarySideConfig(type="free"),
            y_back=BoundarySideConfig(type="cfspml",
                                      number_of_layers=1),
            z_bottom=BoundarySideConfig(type="none"),
            z_top=BoundarySideConfig(type="cfspml",
                                     number_of_layers=4),
        )
        self.assertEqual(
            pml_layers_from_boundaries(b),
            ((2, 0), (0, 1), (0, 4)),
        )
        self.assertEqual(pml_layers_from_boundaries(None),
                         ((0, 0), (0, 0), (0, 0)))

    def test_singleton_mpi_environment_is_not_a_launch(self):
        keys = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE",
                "MV2_COMM_WORLD_SIZE", "PMIX_RANK", "OMPI_MCA_ess")
        saved = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ.pop(k, None)
            self.assertFalse(mpi_launched())
            os.environ["PMIX_RANK"] = "0"
            os.environ["OMPI_MCA_ess"] = "singleton"
            self.assertFalse(mpi_launched())
            os.environ["OMPI_COMM_WORLD_SIZE"] = "1"
            self.assertTrue(mpi_launched())
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_local_boundary_dict(self):
        b = _pml_boundaries((2, 2), (2, 2), (2, 0))
        b.z_top = BoundarySideConfig(type="free")
        # Rank at process corner (ix=0, iy=last, iz=0): x_right, y_front
        # and z_top are process splits.
        local = local_boundary_dict(b, (True, False, False, True, True,
                                        False))
        for name in ("x_left", "y_back", "z_bottom"):
            expected = b.to_dict()[name]
            self.assertEqual(local[name], expected)
        for name in ("x_right", "y_front", "z_top"):
            self.assertEqual(local[name]["pml"], 0)
            self.assertEqual(local[name]["num_layers"], 0)
            self.assertEqual(local[name]["free_surf"], 0)
        self.assertEqual(set(local), set(b.to_dict()))
        full = local_boundary_dict(b, (True,) * 6)
        self.assertEqual(full, b.to_dict())


class TestLocalPreparation(unittest.TestCase):
    def test_local_cartesian_grid_metric_matches_serial(self):
        shape = (16, 14, 12)
        serial = generate_cartesian(
            *shape, 50.0, 50.0, 50.0, 0.0, 0.0, -600.0
        )
        calc_metric(serial)
        cfg = GridConfig(
            shape=shape, type="cartesian", origin=(0.0, 0.0, -600.0),
            spacing=(50.0, 50.0, 50.0),
        )
        b = _pml_boundaries((2, 2), (2, 2), (2, 0))
        part = make_partition(shape, 8, b, process_grid=(2, 2, 2))
        for rank in range(8):
            ix, iy, iz = part.coords(rank)
            gi0, gj0, gk0, ni, nj, nk = part.block(ix, iy, iz)
            physical = (
                ix == 0, ix == part.npx - 1,
                iy == 0, iy == part.npy - 1,
                iz == 0, iz == part.npz - 1,
            )
            gd, (x_pad, y_pad, z_pad) = generate_local_grid(
                cfg, gi0, gj0, gk0, ni, nj, nk, physical, shape
            )
            sl = (slice(gk0, gk0 + nk + 6),
                  slice(gj0, gj0 + nj + 6),
                  slice(gi0, gi0 + ni + 6))
            for name in ("x", "y", "z"):
                self.assertTrue(torch.equal(
                    getattr(gd, name), getattr(serial, name)[sl]
                ), f"coord {name} rank {rank}")
            calc_metric_local(gd, x_pad, y_pad, z_pad)
            for name in _METRIC_NAMES:
                self.assertTrue(torch.equal(
                    getattr(gd, name), getattr(serial, name)[sl]
                ), f"metric {name} rank {rank}")

    def test_local_curved_grid_metric_calc_and_import(self):
        shape = (16, 14, 12)
        with tempfile.TemporaryDirectory() as tmp:
            _write_curved_coords(tmp, *shape)
            x, y, z = read_coord_file(tmp)
            serial = import_coords(*shape, x, y, z)
            calc_metric(serial)
            mdir = os.path.join(tmp, "metric")
            write_metric_file(mdir, export_metric(serial), *shape)
            cfg = GridConfig(shape=shape, type="import", directory=tmp)
            b = _pml_boundaries((2, 2), (2, 2), (2, 0))
            part = make_partition(shape, 8, b, process_grid=(2, 2, 2))
            for rank in range(8):
                ix, iy, iz = part.coords(rank)
                gi0, gj0, gk0, ni, nj, nk = part.block(ix, iy, iz)
                physical = (
                    ix == 0, ix == part.npx - 1,
                    iy == 0, iy == part.npy - 1,
                    iz == 0, iz == part.npz - 1,
                )
                gd, (x_pad, y_pad, z_pad) = generate_local_grid(
                    cfg, gi0, gj0, gk0, ni, nj, nk, physical, shape
                )
                sl = (slice(gk0, gk0 + nk + 6),
                      slice(gj0, gj0 + nj + 6),
                      slice(gi0, gi0 + ni + 6))
                for name in ("x", "y", "z"):
                    self.assertTrue(torch.equal(
                        getattr(gd, name), getattr(serial, name)[sl]
                    ), f"curved coord {name} rank {rank}")
                calc_metric_local(gd, x_pad, y_pad, z_pad)
                for name in _METRIC_NAMES:
                    self.assertTrue(torch.equal(
                        getattr(gd, name), getattr(serial, name)[sl]
                    ), f"curved metric {name} rank {rank}")
                gd_imp, _ = generate_local_grid(
                    cfg, gi0, gj0, gk0, ni, nj, nk, physical, shape
                )
                import_metric_local(gd_imp, mdir)
                for name in _METRIC_NAMES:
                    self.assertTrue(torch.equal(
                        getattr(gd_imp, name),
                        getattr(serial, name)[sl],
                    ), f"imported metric {name} rank {rank}")

    def test_local_medium_code_and_grid_match_serial_interior(self):
        shape = (16, 14, 12)
        serial = generate_cartesian(
            *shape, 50.0, 50.0, 50.0, 0.0, 0.0, -600.0
        )
        calc_metric(serial)
        cfg = GridConfig(
            shape=shape, type="cartesian", origin=(0.0, 0.0, -600.0),
            spacing=(50.0, 50.0, 50.0),
        )
        part = make_partition(shape, 4, None, process_grid=(2, 2, 1))
        fd = build_fd_tables(siz_iy=serial.nx,
                             siz_iz=serial.nx * serial.ny)
        with tempfile.TemporaryDirectory() as tmp:
            grid_file = os.path.join(tmp, "model.md3grd")
            nx = ny = 8
            with open(grid_file, "w", encoding="utf-8") as f:
                f.write("elastic_isotropic\n2\n2 2\n")
                f.write(f"{nx} {ny} -200.0 -200.0 200.0 200.0\n")
                elev = [0.0, -400.0, -400.0, -1000.0]
                for row, e in enumerate(elev):
                    for iy in range(ny):
                        for ix in range(nx):
                            if row < 2:
                                rho = 1500 + 20 * ix + 10 * iy
                                vp = 3000 + 50 * ix + 30 * iy
                                vs = 2000 + 30 * ix + 20 * iy
                            else:
                                rho = 1800 + 15 * ix + 5 * iy
                                vp = 3500 + 40 * ix + 20 * iy
                                vs = 2200 + 20 * ix + 10 * iy
                            f.write(f"{e} {rho} {vp} {vs}\n")
            model = read_grid_media_file(
                grid_file, serial.xmin, serial.xmax,
                serial.ymin, serial.ymax,
            )
        for kind, params in (
            ("code", {"kind": 2, "input": "code"}),
            ("grid", {"kind": 2, "input": "grid", "grid_model": model,
                      "equivalent_method": "loc"}),
        ):
            serial_inputs = SolverInputs.from_grid_and_fd(serial, fd)
            smd = build_medium(serial_inputs, dict(params))
            for rank in range(4):
                ix, iy, iz = part.coords(rank)
                gi0, gj0, gk0, ni, nj, nk = part.block(ix, iy, iz)
                physical = (
                    ix == 0, ix == part.npx - 1,
                    iy == 0, iy == part.npy - 1,
                    iz == 0, iz == part.npz - 1,
                )
                gd, _ = generate_local_grid(
                    cfg, gi0, gj0, gk0, ni, nj, nk, physical, shape
                )
                local_inputs = SolverInputs.from_grid_and_fd(gd, fd)
                lmd = build_medium(local_inputs, dict(params))
                sl = (slice(gk0 + 3, gk0 + 3 + nk),
                      slice(gj0 + 3, gj0 + 3 + nj),
                      slice(gi0 + 3, gi0 + 3 + ni))
                for name in smd.component_names():
                    self.assertTrue(torch.equal(
                        lmd.export()[name],
                        smd.raw_component(name)[sl],
                    ), f"{kind} component {name} rank {rank}")

    def test_source_and_station_claims_on_block_corner(self):
        shape = (16, 14, 12)
        part = make_partition(shape, 8, None, process_grid=(2, 2, 2))
        cfg = GridConfig(
            shape=shape, type="cartesian", origin=(0.0, 0.0, -600.0),
            spacing=(50.0, 50.0, 50.0),
        )
        serial = generate_cartesian(
            *shape, 50.0, 50.0, 50.0, 0.0, 0.0, -600.0
        )
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "source.json")
            st_path = os.path.join(tmp, "station.json")
            with open(src_path, "w", encoding="utf-8") as f:
                json.dump({
                    "event": "corner", "coordinate_type": "physical",
                    "mechanism": "moment",
                    "stf": {"type": "analytic", "length": 0.002},
                    "sources": [{
                        "x": 400.0, "y": 350.0, "z": -300.0,
                        "tstart": 0.0,
                        "wavelet": {"type": "ricker",
                                    "coefficients": [20.0, 0.001]},
                        "moment": {"xx": 1.0, "yy": 1.0, "zz": 1.0,
                                   "xy": 0.0, "xz": 0.0, "yz": 0.0},
                    }],
                }, f)
            with open(st_path, "w", encoding="utf-8") as f:
                json.dump({
                    "coordinate_type": "physical",
                    "stations": [{"name": "corner",
                                  "x": 400.0, "y": 350.0, "z": -300.0}],
                }, f)
            src_cfg = parse_source_file(src_path)
            stations = parse_station_file(st_path)
        serial_st = resolve_stations(
            serial, stations, local_claim=False, global_shape=shape
        )["stations"][0]
        src_claims = []
        st_claims = []
        for rank in range(8):
            ix, iy, iz = part.coords(rank)
            gi0, gj0, gk0, ni, nj, nk = part.block(ix, iy, iz)
            physical = (
                ix == 0, ix == part.npx - 1,
                iy == 0, iy == part.npy - 1,
                iz == 0, iz == part.npz - 1,
            )
            gd, _ = generate_local_grid(
                cfg, gi0, gj0, gk0, ni, nj, nk, physical, shape
            )
            for claim in localize_sources_local(gd, src_cfg):
                src_claims.append((rank, claim))
            for st in resolve_stations(
                gd, stations, local_claim=True, global_shape=shape
            )["stations"]:
                st_claims.append((rank, st))
        self.assertEqual(len(src_claims), 1)
        rank, claim = src_claims[0]
        self.assertEqual(rank, 7)
        self.assertEqual(claim, (0, 11, 10, 9, 0.0, 0.0, 0.0))
        self.assertEqual(len(st_claims), 1)
        rank, st = st_claims[0]
        self.assertEqual(rank, 7)
        for key in ("name", "i", "j", "k", "di", "dj", "dk"):
            self.assertEqual(st[key], serial_st[key])

    def test_local_stability_estimate_matches_serial_min(self):
        shape = (14, 12, 10)
        with tempfile.TemporaryDirectory() as tmp:
            _write_curved_coords(tmp, *shape)
            x, y, z = read_coord_file(tmp)
            serial = import_coords(*shape, x, y, z)
            calc_metric(serial)
            cfg = GridConfig(shape=shape, type="import", directory=tmp)
            part = make_partition(shape, 4, None, process_grid=(2, 2, 1))
            fd = build_fd_tables(siz_iy=serial.nx,
                                 siz_iz=serial.nx * serial.ny)
            smd = build_medium(
                SolverInputs.from_grid_and_fd(serial, fd),
                {"kind": 2, "input": "code"},
            )
            serial_est = smd.estimate_dtmax(
                SolverInputs.from_grid_and_fd(serial, fd)
            )
            estimates = []
            for rank in range(4):
                ix, iy, iz = part.coords(rank)
                gi0, gj0, gk0, ni, nj, nk = part.block(ix, iy, iz)
                physical = (
                    ix == 0, ix == part.npx - 1,
                    iy == 0, iy == part.npy - 1,
                    iz == 0, iz == part.npz - 1,
                )
                gd, _ = generate_local_grid(
                    cfg, gi0, gj0, gk0, ni, nj, nk, physical, shape
                )
                inputs = SolverInputs.from_grid_and_fd(gd, fd)
                lmd = build_medium(inputs, {"kind": 2, "input": "code"})
                est = lmd.estimate_dtmax(inputs)
                estimates.append((
                    est["dtmax"], est["k"] + gk0,
                    est["j"] + gj0, est["i"] + gi0,
                ))
            best = min(estimates, key=lambda t: (t[0], t[1], t[2], t[3]))
            self.assertEqual(best[0], serial_est["dtmax"])
            self.assertEqual(best[1:], (
                serial_est["k"], serial_est["j"], serial_est["i"]
            ))


if __name__ == "__main__":
    unittest.main()
