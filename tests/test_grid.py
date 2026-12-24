import os
import tempfile
import unittest

import numpy as np
import torch

from cgfd3d.config import GridConfig
from cgfd3d.fd import centered_operator
from cgfd3d.grid import (
    Grid,
    _symmetry_sides,
    build_grid,
    calc_metric,
    export_coord_x,
    export_coord_y,
    export_coord_z,
    export_metric,
    export_physical,
    generate_cartesian,
    import_coords,
    import_metric,
)
from cgfd3d.io import netcdf as io_netcdf
from cgfd3d.numeric import f32

_METRIC_NAMES = (
    "jac", "xi_x", "xi_y", "xi_z",
    "eta_x", "eta_y", "eta_z",
    "zeta_x", "zeta_y", "zeta_z",
)
_FDC_INDX = (-3, -2, -1, 0, 1, 2, 3)
_FDC_COEF = (
    -0.02084, 0.1667, -0.7709, 0.0, 0.7709, -0.1667, 0.02084,
)


def _np32(x):
    return np.float32(x)


def _ref_symmetry(arr, ni, nj, nk,
                  physical=(True, True, True, True, True, True)):
    xl, xr, yf, yb, zb, zt = physical
    ni1 = nj1 = nk1 = 3
    ni2 = ni1 + ni - 1
    nj2 = nj1 + nj - 1
    nk2 = nk1 + nk - 1
    if xl:
        for i in range(ni1):
            arr[:, :, i] = _np32(
                _np32(_np32(2.0) * arr[:, :, ni1]) - arr[:, :, 2 * ni1 - i]
            )
    if xr:
        for i in range(ni2 + 1, arr.shape[2]):
            arr[:, :, i] = _np32(
                _np32(_np32(2.0) * arr[:, :, ni2]) - arr[:, :, 2 * ni2 - i]
            )
    if yf:
        for j in range(nj1):
            arr[:, j, :] = _np32(
                _np32(_np32(2.0) * arr[:, nj1, :]) - arr[:, 2 * nj1 - j, :]
            )
    if yb:
        for j in range(nj2 + 1, arr.shape[1]):
            arr[:, j, :] = _np32(
                _np32(_np32(2.0) * arr[:, nj2, :]) - arr[:, 2 * nj2 - j, :]
            )
    if zb:
        for k in range(nk1):
            arr[k, :, :] = _np32(
                _np32(_np32(2.0) * arr[nk1, :, :]) - arr[2 * nk1 - k, :, :]
            )
    if zt:
        for k in range(nk2 + 1, arr.shape[0]):
            arr[k, :, :] = _np32(
                _np32(_np32(2.0) * arr[nk2, :, :]) - arr[2 * nk2 - k, :, :]
            )
    return arr


def _ref_deriv(arr, k, j, i, axis):
    shifts = []
    for sh in _FDC_INDX:
        if axis == 0:
            val = arr[k, j, i + sh]
        elif axis == 1:
            val = arr[k, j + sh, i]
        else:
            val = arr[k + sh, j, i]
        shifts.append(val)
    coefs = [_np32(c) for c in _FDC_COEF]
    out = _np32(coefs[0] * _np32(shifts[0]))
    for n in range(1, 7):
        out = _np32(out + _np32(coefs[n] * _np32(shifts[n])))
    return out


def _ref_cross(a, b):
    return (
        _np32(_np32(a[1] * b[2]) - _np32(a[2] * b[1])),
        _np32(_np32(a[2] * b[0]) - _np32(a[0] * b[2])),
        _np32(_np32(a[0] * b[1]) - _np32(a[1] * b[0])),
    )


def _ref_metric(x, y, z):
    nz, ny, nx = x.shape
    ni, nj, nk = nx - 6, ny - 6, nz - 6
    full = {
        name: np.zeros((nz, ny, nx), dtype=np.float32)
        for name in _METRIC_NAMES
    }
    for k in range(3, 3 + nk):
        for j in range(3, 3 + nj):
            for i in range(3, 3 + ni):
                x_xi = _ref_deriv(x, k, j, i, 0)
                y_xi = _ref_deriv(y, k, j, i, 0)
                z_xi = _ref_deriv(z, k, j, i, 0)
                x_et = _ref_deriv(x, k, j, i, 1)
                y_et = _ref_deriv(y, k, j, i, 1)
                z_et = _ref_deriv(z, k, j, i, 1)
                x_zt = _ref_deriv(x, k, j, i, 2)
                y_zt = _ref_deriv(y, k, j, i, 2)
                z_zt = _ref_deriv(z, k, j, i, 2)
                v1 = (x_xi, y_xi, z_xi)
                v2 = (x_et, y_et, z_et)
                v3 = (x_zt, y_zt, z_zt)
                c12 = _ref_cross(v1, v2)
                jac = _np32(0.0)
                jac = _np32(jac + _np32(c12[0] * v3[0]))
                jac = _np32(jac + _np32(c12[1] * v3[1]))
                jac = _np32(jac + _np32(c12[2] * v3[2]))
                xi = _ref_cross(v2, v3)
                eta = _ref_cross(v3, v1)
                vals = {
                    "jac": jac,
                    "xi_x": _np32(xi[0] / jac),
                    "xi_y": _np32(xi[1] / jac),
                    "xi_z": _np32(xi[2] / jac),
                    "eta_x": _np32(eta[0] / jac),
                    "eta_y": _np32(eta[1] / jac),
                    "eta_z": _np32(eta[2] / jac),
                    "zeta_x": _np32(c12[0] / jac),
                    "zeta_y": _np32(c12[1] / jac),
                    "zeta_z": _np32(c12[2] / jac),
                }
                for name, value in vals.items():
                    full[name][k, j, i] = value
    for name in _METRIC_NAMES:
        _ref_symmetry(full[name], ni, nj, nk)
    return full


class TestGrid(unittest.TestCase):
    def test_centered_operator(self):
        coef, indx = centered_operator()
        self.assertEqual(tuple(int(v) for v in indx), _FDC_INDX)
        expected = torch.tensor(_FDC_COEF, dtype=torch.float32)
        self.assertTrue(torch.equal(coef, expected))

    def test_generate_cartesian_values_and_layout(self):
        ni, nj, nk = 3, 4, 2
        dx, dy, dz = 10.0, 20.0, 30.0
        x0, y0, z0 = 100.0, -50.0, 200.0
        g = generate_cartesian(ni, nj, nk, dx, dy, dz, x0, y0, z0)
        self.assertEqual((g.ni, g.nj, g.nk), (ni, nj, nk))
        self.assertEqual(g.ni1, 3)
        self.assertEqual(g.ni2, 3 + ni - 1)
        self.assertEqual(g.nj1, 3)
        self.assertEqual(g.nj2, 3 + nj - 1)
        self.assertEqual(g.nk1, 3)
        self.assertEqual(g.nk2, 3 + nk - 1)
        self.assertEqual((g.nx, g.ny, g.nz), (ni + 6, nj + 6, nk + 6))
        self.assertEqual((g.siz_iy, g.siz_iz, g.siz_icmp),
                         (g.nx, g.nx * g.ny, g.nx * g.ny * g.nz))
        self.assertEqual(tuple(g.x.shape), (nk + 6, nj + 6, ni + 6))
        self.assertEqual(tuple(g.y.shape), (nk + 6, nj + 6, ni + 6))
        self.assertEqual(tuple(g.z.shape), (nk + 6, nj + 6, ni + 6))
        self.assertEqual(g.xmin, x0 - 3 * dx)
        self.assertEqual(g.xmax, x0 + (ni - 1 + 3) * dx)
        self.assertEqual(g.zmin_phy, z0)
        self.assertEqual(g.zmax_phy, z0 + (nk - 1) * dz)
        # x varies only along i (last axis), y along j, z along k.
        self.assertTrue(torch.equal(g.x[0, 0, :], g.x[-1, -1, :]))
        self.assertTrue(torch.equal(g.y[0, :, 0], g.y[-1, :, -1]))
        self.assertTrue(torch.equal(g.z[:, 0, 0], g.z[:, 0, -1]))
        # Values follow the original float32 formula.
        xs = np.array([
            _np32(_np32(_np32(x0) + _np32(_np32(-3.0) * _np32(dx)))
                  + _np32(_np32(float(i)) * _np32(dx)))
            for i in range(ni + 6)
        ], dtype=np.float32)
        np.testing.assert_array_equal(
            g.x[3, 3, :].numpy(), xs
        )
        self.assertEqual(float(g.x[3, 3, 3]), x0)
        self.assertEqual(float(g.y[3, 3, 3]), y0)
        self.assertEqual(float(g.z[3, 3, 3]), z0)

    def test_generate_cartesian_global_origin(self):
        gi0, gj0, gk0 = 4, 5, 6
        g = generate_cartesian(
            3, 3, 3, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0,
            gi0=gi0, gj0=gj0, gk0=gk0, global_shape=(12, 12, 12),
        )
        self.assertEqual(g.gi0, gi0)
        self.assertEqual(g.global_ni, 12)
        self.assertEqual(float(g.x[3, 3, 3]), gi0 * 10.0)
        self.assertEqual(float(g.y[3, 3, 3]), gj0 * 10.0)
        self.assertEqual(float(g.z[3, 3, 3]), gk0 * 10.0)

    def test_import_coords_symmetry(self):
        ni, nj, nk = 4, 3, 2
        ii = np.arange(ni, dtype=np.float32)[None, None, :]
        jj = np.arange(nj, dtype=np.float32)[None, :, None]
        kk = np.arange(nk, dtype=np.float32)[:, None, None]
        x = 100.0 * ii + 12.0 * jj + 3.0 * kk
        y = 7.0 * ii + 100.0 * jj + 5.0 * kk
        z = -100.0 + 2.0 * ii + 4.0 * jj + 50.0 * kk
        g = import_coords(
            ni, nj, nk,
            torch.tensor(x), torch.tensor(y), torch.tensor(z),
        )
        for arr, phys in ((g.x, x), (g.y, y), (g.z, z)):
            full = np.zeros((nk + 6, nj + 6, ni + 6), dtype=np.float32)
            full[3:3 + nk, 3:3 + nj, 3:3 + ni] = phys
            _ref_symmetry(full, ni, nj, nk)
            np.testing.assert_array_equal(arr.numpy(), full)
        self.assertEqual(tuple(export_coord_x(g).shape), (nk, nj, ni))
        np.testing.assert_array_equal(
            export_coord_x(g).numpy(), x.astype(np.float32)
        )

        with self.assertRaisesRegex(ValueError, "does not match"):
            import_coords(
                ni, nj, nk,
                torch.zeros(nk, nj, ni + 1),
                torch.zeros(nk, nj, ni),
                torch.zeros(nk, nj, ni),
            )

    def test_symmetry_sides_respects_physical_flags(self):
        v = torch.arange(7 * 7 * 7, dtype=torch.float32).reshape(7, 7, 7)
        original = v.numpy().copy()
        flags = (True, False, False, True, True, False)
        _symmetry_sides(v, 1, 1, 1, physical=flags)
        _ref_symmetry(original, 1, 1, 1, physical=flags)
        np.testing.assert_array_equal(v.numpy(), original)
        # Disabled sides retain their original values.
        self.assertTrue(torch.equal(
            v[:, :, 4:], torch.tensor(
                np.arange(7 * 7 * 7, dtype=np.float32).reshape(7, 7, 7)
            )[:, :, 4:]
        ))
        self.assertTrue(torch.equal(
            v[:, 0:3, :], torch.tensor(
                np.arange(7 * 7 * 7, dtype=np.float32).reshape(7, 7, 7)
            )[:, 0:3, :]
        ))
        self.assertTrue(torch.equal(
            v[4:, :, :], torch.tensor(
                np.arange(7 * 7 * 7, dtype=np.float32).reshape(7, 7, 7)
            )[4:, :, :]
        ))

    def test_metric_cartesian_matches_reference(self):
        ni, nj, nk = 5, 4, 3
        g = generate_cartesian(
            ni, nj, nk, 100.0, 120.0, 150.0, 0.0, 0.0, -1200.0
        )
        calc_metric(g)
        ref = _ref_metric(
            g.x.numpy(), g.y.numpy(), g.z.numpy()
        )
        for name in _METRIC_NAMES:
            arr = getattr(g, name)
            self.assertTrue(
                np.array_equal(arr.numpy(), ref[name]),
                f"metric {name} differs from scalar reference",
            )
        jac = g.jac[3:3 + nk, 3:3 + nj, 3:3 + ni]
        self.assertTrue(torch.allclose(
            jac, torch.tensor(100.0 * 120.0 * 150.0), rtol=1e-3
        ))
        self.assertTrue(torch.allclose(
            g.xi_x[3:3 + nk, 3:3 + nj, 3:3 + ni],
            torch.tensor(1.0 / 100.0), rtol=1e-3, atol=1e-6
        ))
        self.assertTrue(torch.allclose(
            g.eta_y[3:3 + nk, 3:3 + nj, 3:3 + ni],
            torch.tensor(1.0 / 120.0), rtol=1e-3, atol=1e-6
        ))
        self.assertTrue(torch.allclose(
            g.zeta_z[3:3 + nk, 3:3 + nj, 3:3 + ni],
            torch.tensor(1.0 / 150.0), rtol=1e-3, atol=1e-6
        ))
        exported = export_metric(g)
        self.assertEqual(set(exported), set(_METRIC_NAMES))
        for name in _METRIC_NAMES:
            self.assertTrue(np.array_equal(
                exported[name].numpy(),
                ref[name][3:3 + nk, 3:3 + nj, 3:3 + ni],
            ))

    def test_metric_curvilinear_matches_reference(self):
        ni, nj, nk = 5, 4, 4
        ii = np.arange(ni, dtype=np.float32)[None, None, :]
        jj = np.arange(nj, dtype=np.float32)[None, :, None]
        kk = np.arange(nk, dtype=np.float32)[:, None, None]
        x = 100.0 * ii + 12.0 * jj + 3.0 * kk + 0.5 * ii * jj
        y = 7.0 * ii + 100.0 * jj + 5.0 * kk + 0.25 * jj * kk
        z = -500.0 + 2.0 * ii + 4.0 * jj + 50.0 * kk + 0.1 * ii * kk
        g = import_coords(
            ni, nj, nk, torch.tensor(x), torch.tensor(y), torch.tensor(z)
        )
        calc_metric(g)
        ref = _ref_metric(
            g.x.numpy(), g.y.numpy(), g.z.numpy()
        )
        for name in _METRIC_NAMES:
            self.assertTrue(
                np.array_equal(getattr(g, name).numpy(), ref[name]),
                f"metric {name} differs from scalar reference",
            )

    def test_import_metric_and_export(self):
        ni, nj, nk = 5, 4, 3
        g = generate_cartesian(
            ni, nj, nk, 100.0, 120.0, 150.0, 0.0, 0.0, -1200.0
        )
        calc_metric(g)
        exported = export_metric(g)
        g2 = generate_cartesian(
            ni, nj, nk, 100.0, 120.0, 150.0, 0.0, 0.0, -1200.0
        )
        import_metric(g2, exported)
        ref = _ref_metric(
            g2.x.numpy(), g2.y.numpy(), g2.z.numpy()
        )
        for name in _METRIC_NAMES:
            self.assertTrue(np.array_equal(
                getattr(g2, name).numpy(), ref[name]
            ))
        with self.assertRaisesRegex(ValueError, "missing imported"):
            import_metric(g2, {"jac": exported["jac"]})
        bad = dict(exported)
        bad["jac"] = torch.zeros(nk, nj, ni + 1)
        with self.assertRaisesRegex(ValueError, "does not match"):
            import_metric(g2, bad)

    def test_build_grid_and_export_physical(self):
        with tempfile.TemporaryDirectory() as tmp:
            ni, nj, nk = 4, 3, 2
            x = torch.arange(nk * nj * ni, dtype=torch.float32).reshape(
                nk, nj, ni
            )
            y = x + 1.0
            z = x + 2.0
            io_netcdf.write_coord_file(tmp, x, y, z, ni, nj, nk)
            g = build_grid(GridConfig(
                shape=(ni, nj, nk), type="import", directory=tmp
            ))
            self.assertTrue(torch.equal(export_coord_x(g), x))
            self.assertTrue(torch.equal(export_coord_y(g), y))
            self.assertTrue(torch.equal(export_coord_z(g), z))
            with self.assertRaisesRegex(ValueError, "does not match"):
                build_grid(GridConfig(
                    shape=(ni + 1, nj, nk), type="import", directory=tmp
                ))

        g = build_grid(GridConfig(
            shape=(4, 3, 2), type="cartesian",
            origin=(0.0, 0.0, 0.0), spacing=(10.0, 10.0, 10.0),
        ))
        self.assertEqual(tuple(g.x.shape), (8, 9, 10))
        with self.assertRaisesRegex(ValueError, "unsupported grid type"):
            build_grid(GridConfig(shape=(4, 3, 2), type="other"))

    def test_grid_validation(self):
        x = torch.zeros(8, 9, 10)
        y = torch.zeros(8, 9, 10)
        z = torch.zeros(8, 9, 10)
        with self.assertRaisesRegex(ValueError, "six side flags"):
            Grid(4, 3, 2, x, y, z, physical=(True, True))
        with self.assertRaisesRegex(ValueError, "shape"):
            Grid(4, 3, 2, x[0], y, z)
        g = generate_cartesian(4, 3, 2, 1.0, 1.0, 1.0, 0, 0, 0)
        self.assertEqual(
            tuple(export_physical(g, g.x).shape), (2, 3, 4)
        )
        self.assertEqual(float(f32(0.1)), 0.10000000149011612)


if __name__ == "__main__":
    unittest.main()
