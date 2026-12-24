import os
import tempfile
import unittest

import numpy as np
import torch
from netCDF4 import Dataset

from cgfd3d.io import netcdf as io_netcdf
from cgfd3d.io.text import iter_media_tokens


class TestNetcdfIO(unittest.TestCase):
    def test_coord_write_read_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            ni, nj, nk = 4, 3, 2
            base = torch.arange(nk * nj * ni, dtype=torch.float32).reshape(
                nk, nj, ni
            )
            x = base
            y = base * 1.5
            z = base - 7.0
            io_netcdf.write_coord_file(
                tmp, x, y, z, ni, nj, nk,
                px=1, py=2, pz=3, global_start=(10, 20, 30),
            )
            path = os.path.join(tmp, "coord_px1_py2_pz3.nc")
            self.assertTrue(os.path.isfile(path))
            with Dataset(path, "r") as ds:
                self.assertEqual(
                    {name: len(dim) for name, dim in ds.dimensions.items()},
                    {"i": ni, "j": nj, "k": nk},
                )
                self.assertEqual(set(ds.variables), {"x", "y", "z"})
                for name in ("x", "y", "z"):
                    var = ds.variables[name]
                    self.assertEqual(var.dimensions, ("k", "j", "i"))
                    self.assertEqual(var.shape, (nk, nj, ni))
                    self.assertEqual(var.dtype, np.dtype("float32"))
                self.assertEqual(
                    list(ds.getncattr("global_index_of_first_physical_points")),
                    [10, 20, 30],
                )
                self.assertEqual(
                    list(ds.getncattr("count_of_physical_points")),
                    [ni, nj, nk],
                )
                np.testing.assert_array_equal(
                    ds.variables["y"][:], y.numpy()
                )
                np.testing.assert_array_equal(
                    ds.variables["z"][:], z.numpy()
                )

            rx, ry, rz = io_netcdf.read_coord_file(tmp, px=1, py=2, pz=3)
            self.assertTrue(torch.equal(rx, x))
            self.assertTrue(torch.equal(ry, y))
            self.assertTrue(torch.equal(rz, z))

            gx, gy, gz = io_netcdf.read_coord_region(
                tmp, 1, 3, 0, 2, 1, 2, px=1, py=2, pz=3
            )
            self.assertTrue(torch.equal(gx, x[1:2, 0:2, 1:3]))
            self.assertTrue(torch.equal(gy, y[1:2, 0:2, 1:3]))
            self.assertTrue(torch.equal(gz, z[1:2, 0:2, 1:3]))
            with self.assertRaisesRegex(ValueError, "empty"):
                io_netcdf.read_coord_region(tmp, 1, 1, 0, 2, 0, 2,
                                           px=1, py=2, pz=3)

    def test_coord_flat_input_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ni, nj, nk = 3, 2, 2
            flat = torch.arange(nk * nj * ni, dtype=torch.float32)
            io_netcdf.write_coord_file(tmp, flat, flat, flat, ni, nj, nk)
            x, _, _ = io_netcdf.read_coord_file(tmp)
            self.assertTrue(torch.equal(x, flat.reshape(nk, nj, ni)))
            with self.assertRaisesRegex(ValueError, "shape"):
                io_netcdf.write_coord_file(
                    tmp, torch.zeros(nk, ni, nj), flat, flat, ni, nj, nk
                )
            with self.assertRaisesRegex(ValueError, "element count"):
                io_netcdf.write_coord_file(
                    tmp, torch.zeros(2), flat, flat, ni, nj, nk
                )
            with self.assertRaises(FileNotFoundError):
                io_netcdf.read_coord_file(tmp, px=5)

    def test_metric_write_read_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            ni, nj, nk = 3, 4, 2
            metric = {
                name: torch.full((nk, nj, ni), float(i + 1),
                                 dtype=torch.float32)
                for i, name in enumerate(io_netcdf.METRIC_VAR_NAMES)
            }
            io_netcdf.write_metric_file(
                tmp, metric, ni, nj, nk, global_start=(1, 2, 3)
            )
            path = os.path.join(tmp, "metric_px0_py0_pz0.nc")
            self.assertTrue(os.path.isfile(path))
            with Dataset(path, "r") as ds:
                self.assertEqual(
                    list(ds.variables), list(io_netcdf.METRIC_VAR_NAMES)
                )
                self.assertEqual(
                    {name: len(dim) for name, dim in ds.dimensions.items()},
                    {"i": ni, "j": nj, "k": nk},
                )
                for name in io_netcdf.METRIC_VAR_NAMES:
                    var = ds.variables[name]
                    self.assertEqual(var.dimensions, ("k", "j", "i"))
                    np.testing.assert_array_equal(
                        var[:], metric[name].numpy()
                    )
                self.assertEqual(
                    list(ds.getncattr("global_index_of_first_physical_points")),
                    [1, 2, 3],
                )
                self.assertEqual(
                    list(ds.getncattr("count_of_physical_points")),
                    [ni, nj, nk],
                )

            loaded = io_netcdf.read_metric_file(tmp)
            self.assertEqual(
                list(loaded), list(io_netcdf.METRIC_VAR_NAMES)
            )
            for name in io_netcdf.METRIC_VAR_NAMES:
                self.assertTrue(torch.equal(loaded[name], metric[name]))

            names = ["jac", "xi_x"]
            region = io_netcdf.read_metric_region(
                tmp, names, 0, 2, 1, 3, 0, 2
            )
            self.assertEqual(set(region), set(names))
            for name in names:
                self.assertTrue(torch.equal(
                    region[name], metric[name][0:2, 1:3, 0:2]
                ))
            with self.assertRaisesRegex(ValueError, "empty"):
                io_netcdf.read_metric_region(tmp, names, 0, 0, 0, 1, 0, 1)

            missing = dict(metric)
            del missing["xi_z"]
            with self.assertRaisesRegex(ValueError, "missing metric"):
                io_netcdf.write_metric_file(tmp, missing, ni, nj, nk)
            bad = dict(metric)
            bad["jac"] = torch.zeros(nk, nj)
            with self.assertRaisesRegex(ValueError, "element count"):
                io_netcdf.write_metric_file(tmp, bad, ni, nj, nk)


class TestTextIO(unittest.TestCase):
    def test_iter_media_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "media.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("# comment line\n")
                f.write("  alpha   beta\n")
                f.write("\n")
                f.write("1 2.5\n")
                f.write("# tail\n")
            self.assertEqual(
                list(iter_media_tokens(path)),
                ["alpha", "beta", "1", "2.5"],
            )
            empty = os.path.join(tmp, "empty.txt")
            with open(empty, "w", encoding="utf-8") as f:
                f.write("# only comment\n\n")
            self.assertEqual(list(iter_media_tokens(empty)), [])


if __name__ == "__main__":
    unittest.main()
