"""Boundary coefficient tests for 3D CFSPML, ABLEXP and free surface.

Standalone tests use a deterministic curved synthetic grid whose reference
values were produced by the original CUDA solver's boundary functions.
Setting ``CGFD3D_STEP4_REF_DIR`` to a directory containing the captured
``out_fd``/``out_pml``/``out_abl``/``out_free*`` dumps enables full bitwise
comparisons against all six faces.
"""

import os
import unittest

import numpy as np
import torch

from cgfd3d import grid as grid_mod
from cgfd3d.boundary import _geom_len, prepare_boundary
from cgfd3d.grid import Grid
from cgfd3d.medium import build_medium


_SIDES = ("x_left", "x_right", "y_front", "y_back", "z_bottom", "z_top")
_PML_GEOM = {
    (0, 0): (300.0021057128906, 100.00070190429688),
    (0, 1): (200.00062561035156, 100.00031280517578),
    (1, 0): (480.0044250488281, 120.00110626220703),
    (1, 1): (360.00506591796875, 120.0016860961914),
    (2, 0): (300.0003967285156, 150.0001983642578),
    (2, 1): (600.000732421875, 150.00018310546875),
}
_PML_LAYERS = ((3, 2), (4, 3), (2, 4))


def _bits(values):
    arr = np.asarray(values, dtype=np.float32)
    return arr.view(np.uint32)


def _assert_bits(testcase, got, expected, msg=""):
    got_b = _bits(got)
    exp_b = _bits(expected)
    testcase.assertEqual(got_b.shape, exp_b.shape, msg)
    testcase.assertTrue(
        np.array_equal(got_b, exp_b),
        f"{msg} got {np.asarray(got).tolist()} expected "
        f"{np.asarray(expected).tolist()}",
    )


def _blank_params():
    return {
        side: {
            "pml": 0, "ablexp": 0, "free_surf": 0, "num_layers": 0,
            "alpha_max": 0.0, "beta_max": 0.0, "ref_vel": 0.0,
        }
        for side in _SIDES
    }


def _make_case(ni=10, nj=8, nk=7):
    """Deterministic curved grid and metric matching the C++ harness."""
    nx, ny, nz = ni + 6, nj + 6, nk + 6
    n = nx * ny * nz
    idx = np.arange(n, dtype=np.int64)
    i = idx % nx
    j = (idx // nx) % ny
    k = idx // (nx * ny)
    fi = i.astype(np.float64)
    fj = j.astype(np.float64)
    fk = k.astype(np.float64)

    def f32(a):
        return a.astype(np.float32)

    x = f32(fi * 100.0 + 2.0 * np.sin(fj * 0.31)
            + 0.7 * np.cos(fk * 0.23))
    y = f32(fj * 120.0 + 1.6 * np.sin(fk * 0.27)
            + 0.5 * np.sin(fi * 0.19))
    z = f32(fk * 150.0 + 3.1 * np.cos(fi * 0.13 + fj * 0.17))
    jac = f32(1.0e5 + 40.0 * np.sin(idx * 0.0013))
    xx = f32(2.1e-3 + 1.2e-4 * np.sin(idx * 0.0021))
    xy = f32(1.3e-4 + 2.0e-5 * np.cos(idx * 0.0031))
    xz = f32(-3.1e-4 + 1.5e-5 * np.sin(idx * 0.0043))
    ex = f32(4.0e-5 + 1.0e-5 * np.cos(idx * 0.0017))
    ey = f32(1.7e-3 + 2.2e-4 * np.sin(idx * 0.0029))
    ez = f32(2.4e-4 + 3.0e-5 * np.cos(idx * 0.0037))
    zx = f32(-1.2e-4 + 1.0e-5 * np.sin(idx * 0.0011))
    zy = f32(2.0e-4 + 2.0e-5 * np.cos(idx * 0.0053))
    zz = f32(1.86e-3 + 2.5e-4 * np.sin(idx * 0.0023))
    shape = (nz, ny, nx)
    gd = Grid(
        ni, nj, nk,
        torch.from_numpy(x.reshape(shape)).clone(),
        torch.from_numpy(y.reshape(shape)).clone(),
        torch.from_numpy(z.reshape(shape)).clone(),
    )
    for name, arr in (
        ("jac", jac), ("xi_x", xx), ("xi_y", xy), ("xi_z", xz),
        ("eta_x", ex), ("eta_y", ey), ("eta_z", ez),
        ("zeta_x", zx), ("zeta_y", zy), ("zeta_z", zz),
    ):
        setattr(gd, name, torch.from_numpy(arr.reshape(shape)).clone())
    return gd, idx, shape


class _StubMd:
    def __init__(self, kind, comps, visco_kind=0):
        self.kind = kind
        self._comps = comps
        self.visco_kind = visco_kind

    def component_names(self):
        return list(self._comps.keys())

    def raw_component(self, name):
        return self._comps[name]


def _stub_md(kind, idx, shape, visco_kind=0):
    def f32(a):
        return a.astype(np.float32)

    def tensor(a):
        return torch.from_numpy(f32(a).reshape(shape)).clone()

    s = np.sin(idx * 0.0019)
    lam = tensor(7.0e9 + 1.0e8 * (0.5 + s * 0.5))
    mu = tensor(5.0e9 + 8.0e7 * (0.5 + 0.5 * np.cos(idx * 0.0027)))
    cc = [
        25.0e9, 8.0e9, 9.0e9, 3.0e8, 4.0e8, 2.0e8,
        24.0e9, 7.5e9, 2.0e8, 3.0e8, 1.5e8,
        20.0e9, 2.5e8, 3.5e8, 2.2e8,
        6.0e9, 1.5e8, 2.0e8,
        5.5e9, 1.2e8, 6.5e9,
    ]
    cnames = [
        "c11", "c12", "c13", "c14", "c15", "c16",
        "c22", "c23", "c24", "c25", "c26",
        "c33", "c34", "c35", "c36",
        "c44", "c45", "c46",
        "c55", "c56", "c66",
    ]
    ccomps = {}
    for q, name in enumerate(cnames):
        vals = cc[q] * (1.0 + 0.01 * s) + (idx % 7) * 1.0e5
        ccomps[name] = tensor(vals)
    if kind == 2:
        return _StubMd(kind, {"lambda": lam, "mu": mu})
    if kind == 3:
        return _StubMd(kind, {k: ccomps[k] for k in
                              ("c11", "c13", "c33", "c55", "c66")})
    if kind == 4:
        return _StubMd(kind, ccomps)
    if kind == 5:
        return _StubMd(kind, {"lambda": lam, "mu": mu},
                       visco_kind=visco_kind)
    return _StubMd(kind, {})


class TestPmlBoundary(unittest.TestCase):
    def setUp(self):
        self.gd, self.idx, self.shape = _make_case()
        self.md = _stub_md(2, self.idx, self.shape)

    def _params(self):
        params = _blank_params()
        for idim, pair in enumerate(
            (("x_left", "x_right"), ("y_front", "y_back"),
             ("z_bottom", "z_top"))
        ):
            for iside, side in enumerate(pair):
                params[side].update({
                    "pml": 1,
                    "num_layers": _PML_LAYERS[idim][iside],
                    "alpha_max": 3.0,
                    "beta_max": 2.5,
                    "ref_vel": 5000.0,
                })
        return params

    def test_geometry_lengths_bitwise(self):
        for idim in range(3):
            for iside in range(2):
                nlay = _PML_LAYERS[idim][iside]
                ni1, ni2 = 3, 12
                nj1, nj2 = 3, 10
                nk1, nk2 = 3, 9
                if idim == 0 and iside == 0:
                    ni2 = ni1 + nlay
                elif idim == 0 and iside == 1:
                    ni1 = ni2 - nlay
                elif idim == 1 and iside == 0:
                    nj2 = nj1 + nlay
                elif idim == 1 and iside == 1:
                    nj1 = nj2 - nlay
                elif idim == 2 and iside == 0:
                    nk2 = nk1 + nlay
                else:
                    nk1 = nk2 - nlay
                L0, dh = _geom_len(
                    self.gd.x, self.gd.y, self.gd.z,
                    ni1, ni2, nj1, nj2, nk1, nk2, idim, True, None,
                )
                exp_L0, exp_dh = _PML_GEOM[(idim, iside)]
                self.assertEqual(L0, exp_L0)
                self.assertEqual(dh, exp_dh)

    def test_geometry_sequential_order_matches_loop(self):
        xs = self.gd.x.numpy().astype(np.float64)
        ys = self.gd.y.numpy().astype(np.float64)
        zs = self.gd.z.numpy().astype(np.float64)
        for idim in range(3):
            for iside in range(2):
                nlay = _PML_LAYERS[idim][iside]
                ni1, ni2 = 3, 12
                nj1, nj2 = 3, 10
                nk1, nk2 = 3, 9
                if idim == 0 and iside == 0:
                    ni2 = ni1 + nlay
                elif idim == 0 and iside == 1:
                    ni1 = ni2 - nlay
                elif idim == 1 and iside == 0:
                    nj2 = nj1 + nlay
                elif idim == 1 and iside == 1:
                    nj1 = nj2 - nlay
                elif idim == 2 and iside == 0:
                    nk2 = nk1 + nlay
                else:
                    nk1 = nk2 - nlay
                L = 0.0
                num = 0
                if idim == 0:
                    for k in range(nk1, nk2 + 1):
                        for j in range(nj1, nj2 + 1):
                            x0, y0, z0 = xs[k, j, ni1], ys[k, j, ni1], zs[k, j, ni1]
                            for i in range(ni1 + 1, ni2 + 1):
                                dx = xs[k, j, i] - x0
                                dy = ys[k, j, i] - y0
                                dz = zs[k, j, i] - z0
                                L += np.sqrt(dx * dx + dy * dy + dz * dz)
                                x0, y0, z0 = xs[k, j, i], ys[k, j, i], zs[k, j, i]
                                num += 1
                elif idim == 1:
                    for k in range(nk1, nk2 + 1):
                        for i in range(ni1, ni2 + 1):
                            x0, y0, z0 = xs[k, nj1, i], ys[k, nj1, i], zs[k, nj1, i]
                            for j in range(nj1 + 1, nj2 + 1):
                                dx = xs[k, j, i] - x0
                                dy = ys[k, j, i] - y0
                                dz = zs[k, j, i] - z0
                                L += np.sqrt(dx * dx + dy * dy + dz * dz)
                                x0, y0, z0 = xs[k, j, i], ys[k, j, i], zs[k, j, i]
                                num += 1
                else:
                    for j in range(nj1, nj2 + 1):
                        for i in range(ni1, ni2 + 1):
                            x0, y0, z0 = xs[nk1, j, i], ys[nk1, j, i], zs[nk1, j, i]
                            for k in range(nk1 + 1, nk2 + 1):
                                dx = xs[k, j, i] - x0
                                dy = ys[k, j, i] - y0
                                dz = zs[k, j, i] - z0
                                L += np.sqrt(dx * dx + dy * dy + dz * dz)
                                x0, y0, z0 = xs[k, j, i], ys[k, j, i], zs[k, j, i]
                                num += 1
                dh = np.float32(L / num).item()
                span = (ni2 - ni1 if idim == 0 else
                        nj2 - nj1 if idim == 1 else nk2 - nk1)
                L0 = np.float32(np.float32(dh) * np.float32(span)).item()
                got_L0, got_dh = _geom_len(
                    self.gd.x, self.gd.y, self.gd.z,
                    ni1, ni2, nj1, nj2, nk1, nk2, idim, True, None,
                )
                self.assertEqual(got_L0, L0)
                self.assertEqual(got_dh, dh)

    def test_pml_profiles_and_bounds(self):
        res = prepare_boundary(self._params(), self.gd, self.md, 0.001)
        self.assertEqual(res["is_enable_free"], 0)
        self.assertEqual(res["is_enable_ablexp"], 0)
        self.assertEqual(res["matVx2Vz2"].numel(), 0)
        expected_bounds = {
            (0, 0): (3, 6, 3, 10, 3, 9),
            (0, 1): (10, 12, 3, 10, 3, 9),
            (1, 0): (3, 12, 3, 7, 3, 9),
            (1, 1): (3, 12, 7, 10, 3, 9),
            (2, 0): (3, 12, 3, 10, 3, 5),
            (2, 1): (3, 12, 3, 10, 5, 9),
        }
        for idim in range(3):
            for iside in range(2):
                nlay = _PML_LAYERS[idim][iside]
                entry = res["pml"][idim][iside]
                b = expected_bounds[(idim, iside)]
                self.assertEqual(entry["is_pml"], 1)
                self.assertEqual(entry["num_layers"], nlay)
                self.assertEqual(
                    (entry["ni1"], entry["ni2"], entry["nj1"],
                     entry["nj2"], entry["nk1"], entry["nk2"]), b
                )
                self.assertEqual(entry["A"].numel(), nlay + 1)
                self.assertEqual(entry["B"].numel(), nlay + 1)
                self.assertEqual(entry["D"].numel(), nlay + 1)
                self.assertEqual(entry["A"].dtype, torch.float32)
                self.assertEqual(entry["A"].device.type, "cpu")

        _assert_bits(
            self, res["pml"][2][1]["A"].numpy(),
            [3.0, 6.654629707336426, 15.514730453491211,
             24.2662410736084, 30.832406997680664],
            "pml side 2,1 A",
        )
        _assert_bits(
            self, res["pml"][2][1]["B"].numpy(),
            [1.0, 0.9142857193946838, 0.7272727489471436,
             0.5423728823661804, 0.4000000059604645],
            "pml side 2,1 B",
        )
        _assert_bits(
            self, res["pml"][2][1]["D"].numpy(),
            [0.0, 4.404629707336426, 14.014730453491211,
             23.5162410736084, 30.832406997680664],
            "pml side 2,1 D",
        )
        _assert_bits(
            self, res["pml"][0][0]["A"].numpy(),
            [52.10792922973633, 35.73862075805664,
             14.40665054321289, 3.0],
            "pml side 0,0 A",
        )
        _assert_bits(
            self, res["pml"][0][0]["B"].numpy(),
            [0.4000000059604645, 0.5999999642372131,
             0.8571428656578064, 1.0],
            "pml side 0,0 B",
        )
        _assert_bits(
            self, res["pml"][0][0]["D"].numpy(),
            [52.10792922973633, 34.73862075805664,
             12.40665054321289, 0.0],
            "pml side 0,0 D",
        )

    def test_non_pml_side_returns_empty_profiles(self):
        params = _blank_params()
        params["x_left"].update({
            "pml": 1, "num_layers": 2,
            "alpha_max": 3.0, "beta_max": 2.5, "ref_vel": 5000.0,
        })
        res = prepare_boundary(params, self.gd, self.md, 0.001)
        self.assertEqual(res["pml"][0][0]["A"].numel(), 3)
        for idim in range(3):
            for iside in range(2):
                if (idim, iside) == (0, 0):
                    continue
                entry = res["pml"][idim][iside]
                self.assertEqual(entry["is_pml"], 0)
                self.assertEqual(entry["A"].numel(), 0)
                self.assertEqual(entry["B"].numel(), 0)
                self.assertEqual(entry["D"].numel(), 0)
        # num_layers=0 yields degenerate single-point bounds (ni1 == ni2).
        self.assertEqual(res["pml"][0][1]["ni1"], 12)
        self.assertEqual(res["pml"][0][1]["ni2"], 12)


class TestAblexpBoundary(unittest.TestCase):
    def setUp(self):
        self.gd, self.idx, self.shape = _make_case()
        self.md = _stub_md(2, self.idx, self.shape)

    def _params(self):
        params = _blank_params()
        layers = ((2, 3), (2, 2), (3, 2))
        vels = ((5000.0, 5000.0), (6000.0, 6000.0), (7000.0, 7000.0))
        for idim, pair in enumerate(
            (("x_left", "x_right"), ("y_front", "y_back"),
             ("z_bottom", "z_top"))
        ):
            for iside, side in enumerate(pair):
                params[side].update({
                    "ablexp": 1,
                    "num_layers": layers[idim][iside],
                    "ref_vel": vels[idim][iside],
                })
        return params

    def test_ablexp_masks_and_blocks(self):
        res = prepare_boundary(self._params(), self.gd, self.md, 0.001)
        self.assertEqual(res["is_enable_ablexp"], 1)
        expected_blocks = [
            {"enable": 1, "ni": 2, "ni1": 3, "ni2": 4,
             "nj": 8, "nj1": 3, "nj2": 10, "nk": 7, "nk1": 3, "nk2": 9},
            {"enable": 1, "ni": 3, "ni1": 10, "ni2": 12,
             "nj": 8, "nj1": 3, "nj2": 10, "nk": 7, "nk1": 3, "nk2": 9},
            {"enable": 1, "ni": 5, "ni1": 5, "ni2": 9,
             "nj": 2, "nj1": 3, "nj2": 4, "nk": 7, "nk1": 3, "nk2": 9},
            {"enable": 1, "ni": 5, "ni1": 5, "ni2": 9,
             "nj": 2, "nj1": 9, "nj2": 10, "nk": 7, "nk1": 3, "nk2": 9},
            {"enable": 1, "ni": 5, "ni1": 5, "ni2": 9,
             "nj": 4, "nj1": 5, "nj2": 8, "nk": 3, "nk1": 3, "nk2": 5},
            {"enable": 1, "ni": 5, "ni1": 5, "ni2": 9,
             "nj": 4, "nj1": 5, "nj2": 8, "nk": 2, "nk1": 8, "nk2": 9},
        ]
        for n, expected in enumerate(expected_blocks):
            for key, value in expected.items():
                self.assertEqual(res["blk"][n][key], value,
                                 f"blk {n} {key}")

        _assert_bits(
            self, res["ablexp_Ex"].numpy(),
            [1.0, 1.0, 1.0, 0.9543367028236389, 0.9883832931518555,
             1.0, 1.0, 1.0, 1.0, 1.0, 0.9965875148773193,
             0.986419677734375, 0.9697033762931824, 1.0, 1.0, 1.0],
            "ablexp Ex",
        )
        _assert_bits(
            self, res["ablexp_Ey"].numpy(),
            [1.0, 1.0, 1.0, 0.9543362259864807, 0.9883831739425659,
             1.0, 1.0, 1.0, 1.0, 0.9883831143379211, 0.9543358683586121,
             1.0, 1.0, 1.0],
            "ablexp Ey",
        )
        _assert_bits(
            self, res["ablexp_Ez"].numpy(),
            [1.0, 1.0, 1.0, 0.9713638424873352, 0.9871700406074524,
             0.9967769384384155, 1.0, 1.0, 0.988500714302063,
             0.9547902345657349, 1.0, 1.0, 1.0],
            "ablexp Ez",
        )

    def test_disabled_ablexp_keeps_unit_masks(self):
        res = prepare_boundary(_blank_params(), self.gd, self.md, 0.001)
        self.assertEqual(res["is_enable_ablexp"], 0)
        self.assertTrue(torch.equal(
            res["ablexp_Ex"], torch.ones(self.gd.nx, dtype=torch.float32)
        ))
        self.assertTrue(torch.equal(
            res["ablexp_Ey"], torch.ones(self.gd.ny, dtype=torch.float32)
        ))
        self.assertTrue(torch.equal(
            res["ablexp_Ez"], torch.ones(self.gd.nz, dtype=torch.float32)
        ))
        self.assertTrue(all(b["enable"] == 0 for b in res["blk"]))

    def test_masks_symmetric_and_bounded(self):
        res = prepare_boundary(self._params(), self.gd, self.md, 0.001)
        for key in ("ablexp_Ex", "ablexp_Ey", "ablexp_Ez"):
            arr = res[key]
            self.assertTrue(bool(((arr > 0.0) & (arr <= 1.0)).all()))
        # x_left (indices 3,4) and x_right (10,11,12) are independent.
        ex = res["ablexp_Ex"]
        self.assertLess(float(ex[3]), float(ex[4]))
        self.assertLess(float(ex[12]), float(ex[10]))


class TestFreeSurface(unittest.TestCase):
    _SEL = (459, 460, 461, 462, 463,
            1548, 1549, 1550, 1551, 1552, 1553, 1554, 1555, 1556)
    _REF_VX = {
        2: [0.3744926452636719, -0.14405232667922974,
            -1.1907821893692017, -0.051785945892333984,
            0.23589003086090088, 0.3743581771850586,
            -0.1497858166694641, -1.1750624179840088,
            -0.054065242409706116, 0.23626646399497986,
            -0.12547381222248077, -0.4759412407875061,
            -0.058426618576049805, 0.16526749730110168],
        3: [0.44794705510139465, -0.16475839912891388,
            -1.1830947399139404, -0.13240888714790344,
            0.23579664528369904, 0.4465585947036743,
            -0.17146822810173035, -1.1671981811523438,
            -0.1376611292362213, 0.2352360486984253,
            -0.13117624819278717, -0.5143061280250549,
            -0.06458579003810883, 0.1633908897638321],
        4: [0.395639032125473, -0.19754630327224731,
            -1.1826889514923096, -0.08301171660423279,
            0.19614094495773315, 0.39501893520355225,
            -0.2037941813468933, -1.1665871143341064,
            -0.08417034149169922, 0.1966954916715622,
            -0.12242279201745987, -0.5270508527755737,
            -0.06418312340974808, 0.16244862973690033],
    }
    _REF_VY = {
        2: [-0.26816901564598083, 0.022889122366905212,
            -0.040602363646030426, 0.06537184119224548,
            -0.43980348110198975, -0.26994723081588745,
            0.023550234735012054, -0.04140320420265198,
            0.06771396845579147, -0.45679640769958496,
            -0.9918326735496521, -0.024317709729075432,
            -0.3911580741405487, -0.09424012154340744],
        3: [-0.28669869899749756, 0.058635056018829346,
            -0.04631739854812622, 0.07352990657091141,
            -0.546917200088501, -0.29034101963043213,
            0.06034860759973526, -0.04761895909905434,
            0.07594653964042664, -0.5731737613677979,
            -0.9761031270027161, -0.02771647460758686,
            -0.4206744432449341, -0.09063377976417542],
        4: [-0.3096695840358734, 0.005209069699048996,
            -0.04131142050027847, 0.04205825924873352,
            -0.5439789295196533, -0.3141403794288635,
            0.00577067956328392, -0.04217349737882614,
            0.04373902454972267, -0.5689892768859863,
            -0.9788967370986938, -0.03495410457253456,
            -0.34484562277793884, -0.10101350396871567],
    }
    _REF_D5 = [0.9904744029045105, -0.0028204701375216246,
               0.06946995109319687, 0.003088862868025899,
               0.9999892115592957, 0.9891793727874756,
               0.005070673301815987, 0.06840378791093826,
               -0.005161916837096214, 0.9999865293502808,
               0.0005183580215089023, -0.06906968355178833,
               0.12882108986377716, 0.9892595410346985]

    def setUp(self):
        self.gd, self.idx, self.shape = _make_case()
        self.params = _blank_params()
        self.params["z_top"]["free_surf"] = 1

    def test_free_surface_matrices_bitwise(self):
        for mtype in (2, 3, 4, 5):
            md = _stub_md(mtype, self.idx, self.shape,
                          visco_kind=2 if mtype == 5 else 0)
            res = prepare_boundary(self.params, self.gd, md, 0.001)
            self.assertEqual(res["is_enable_free"], 1)
            self.assertEqual(res["timg"], 1)
            self.assertEqual(res["free_sides"], [[0, 0], [0, 0], [0, 1]])
            total = self.gd.nx * self.gd.ny * 9
            for key in ("matVx2Vz2", "matVy2Vz2", "matD"):
                self.assertEqual(res[key].numel(), total)
                self.assertEqual(res[key].dtype, torch.float32)
            vx = res["matVx2Vz2"].numpy()
            vy = res["matVy2Vz2"].numpy()
            dmat = res["matD"].numpy()
            # Only the interior top plane (10 x 8 points, 9 entries) is set.
            nz = np.flatnonzero(vx != 0.0)
            self.assertEqual(len(nz), 720)
            self.assertEqual(int(nz[0]), 459)
            self.assertEqual(int(nz[-1]), 1556)
            self.assertEqual(int(np.count_nonzero(dmat)), 720
                             if mtype == 5 else 0)
            if mtype in (2, 5):
                _assert_bits(self, vx[list(self._SEL)],
                             self._REF_VX[2], f"m{mtype} vx")
                _assert_bits(self, vy[list(self._SEL)],
                             self._REF_VY[2], f"m{mtype} vy")
            else:
                _assert_bits(self, vx[list(self._SEL)],
                             self._REF_VX[mtype], f"m{mtype} vx")
                _assert_bits(self, vy[list(self._SEL)],
                             self._REF_VY[mtype], f"m{mtype} vy")
            if mtype == 5:
                _assert_bits(self, dmat[list(self._SEL)],
                             self._REF_D5, "m5 matD")
            # Outside the top plane the flat buffers stay zero.
            mask = np.ones(total, dtype=bool)
            for j in range(3, 11):
                for i in range(3, 13):
                    base = (j * self.gd.nx + i) * 9
                    mask[base:base + 9] = False
            self.assertFalse(bool(vx[mask].any()))
            self.assertFalse(bool(vy[mask].any()))

    def test_acoustic_free_surface_has_zero_matrices_graves_has_iso(self):
        total = self.gd.nx * self.gd.ny * 9
        md_ac = _stub_md(1, self.idx, self.shape)
        res = prepare_boundary(self.params, self.gd, md_ac, 0.001)
        self.assertEqual(res["is_enable_free"], 1)
        self.assertEqual(res["timg"], 1)
        for key in ("matVx2Vz2", "matVy2Vz2", "matD"):
            self.assertEqual(res[key].numel(), total)
            self.assertFalse(bool(res[key].any()))
        md_gr = _stub_md(5, self.idx, self.shape, visco_kind=1)
        res = prepare_boundary(self.params, self.gd, md_gr, 0.001)
        self.assertEqual(res["is_enable_free"], 1)
        self.assertEqual(res["timg"], 1)
        self.assertTrue(bool(res["matVx2Vz2"].any()))
        self.assertTrue(bool(res["matVy2Vz2"].any()))
        self.assertEqual(res["matD"].numel(), total)
        self.assertFalse(bool(res["matD"].any()))

    def test_free_on_non_top_face_gives_metadata_and_zero_matrices(self):
        params = _blank_params()
        params["x_left"]["free_surf"] = 1
        res = prepare_boundary(params, self.gd, self.md_iso(), 0.001)
        self.assertEqual(res["is_enable_free"], 1)
        self.assertEqual(res["timg"], 0)
        self.assertEqual(res["free_sides"], [[1, 0], [0, 0], [0, 0]])
        total = self.gd.nx * self.gd.ny * 9
        self.assertEqual(res["matVx2Vz2"].numel(), total)
        self.assertFalse(bool(res["matVx2Vz2"].any()))

    def test_no_free_surface_returns_empty_tensors(self):
        res = prepare_boundary(
            _blank_params(), self.gd, self.md_iso(), 0.001
        )
        self.assertEqual(res["is_enable_free"], 0)
        self.assertEqual(res["timg"], 0)
        self.assertEqual(res["free_sides"], [[0, 0], [0, 0], [0, 0]])
        for key in ("matVx2Vz2", "matVy2Vz2", "matD"):
            self.assertEqual(res[key].numel(), 0)

    def md_iso(self):
        return _stub_md(2, self.idx, self.shape)


class TestGeometryMitigationHooks(unittest.TestCase):
    class _Comm:
        def __init__(self):
            self.calls = []

        def allreduce(self, value, op=None):
            self.calls.append((type(value), value, op))
            return value

    class _Parallel:
        def __init__(self):
            self.size = 2
            self.comm = TestGeometryMitigationHooks._Comm()

    def test_allreduce_sequence_and_serial_equivalence(self):
        try:
            from mpi4py import MPI  # noqa: F401
        except Exception:
            self.skipTest("mpi4py is not installed")
        gd, idx, shape = _make_case()
        md = _stub_md(2, idx, shape)
        params = _blank_params()
        for idim, pair in enumerate(
            (("x_left", "x_right"), ("y_front", "y_back"),
             ("z_bottom", "z_top"))
        ):
            for iside, side in enumerate(pair):
                params[side].update({
                    "pml": 1,
                    "num_layers": _PML_LAYERS[idim][iside],
                    "alpha_max": 3.0, "beta_max": 2.5, "ref_vel": 5000.0,
                })
        serial = prepare_boundary(params, gd, md, 0.001)
        parallel = TestGeometryMitigationHooks._Parallel()
        reduced = prepare_boundary(params, gd, md, 0.001, parallel=parallel)
        # Six PML faces and six ABLEXP blocks, each reducing L (float) and
        # its segment count (int).
        self.assertEqual(len(parallel.comm.calls), 24)
        for n, (ctype, _, _) in enumerate(parallel.comm.calls):
            self.assertEqual(ctype, float if n % 2 == 0 else int)
        for idim in range(3):
            for iside in range(2):
                self.assertTrue(torch.equal(
                    serial["pml"][idim][iside]["A"],
                    reduced["pml"][idim][iside]["A"],
                ))
                self.assertTrue(torch.equal(
                    serial["pml"][idim][iside]["D"],
                    reduced["pml"][idim][iside]["D"],
                ))


class TestBoundaryWithGridAndMedium(unittest.TestCase):
    def setUp(self):
        self.gd = grid_mod.generate_cartesian(
            8, 6, 5, 100.0, 120.0, 150.0, 0.0, 0.0, -600.0
        )
        grid_mod.calc_metric(self.gd)

    def _params(self):
        params = _blank_params()
        for side in ("x_left", "x_right", "y_front", "y_back",
                     "z_bottom"):
            params[side].update({
                "pml": 1, "num_layers": 2,
                "alpha_max": 3.0, "beta_max": 2.5, "ref_vel": 5000.0,
            })
        params["z_top"]["free_surf"] = 1
        return params

    def test_elastic_media_free_surface_and_pml(self):
        for kind in (2, 3, 4):
            md = build_medium(self.gd, {"kind": kind, "input": "code"})
            res = prepare_boundary(self._params(), self.gd, md, 0.001)
            self.assertEqual(res["is_enable_free"], 1)
            self.assertEqual(res["timg"], 1)
            total = self.gd.nx * self.gd.ny * 9
            self.assertEqual(res["matVx2Vz2"].numel(), total)
            self.assertTrue(bool(torch.isfinite(res["matVx2Vz2"]).all()))
            self.assertTrue(bool((res["matVx2Vz2"] != 0).any()))
            self.assertTrue(bool(torch.isfinite(res["matVy2Vz2"]).all()))
            self.assertTrue(bool(torch.isfinite(res["matD"]).all()))
            self.assertFalse(bool(res["matD"].any()))
            for idim in range(3):
                for iside in range(2):
                    entry = res["pml"][idim][iside]
                    if entry["is_pml"]:
                        for key in ("A", "B", "D"):
                            self.assertTrue(bool(torch.isfinite(
                                entry[key]).all()))

    def test_visco_gmb_and_graves_free_surfaces(self):
        gmb = build_medium(self.gd, {
            "kind": 5, "visco_kind": 2, "nmaxwell": 2, "Qs_freq": 1.0,
            "refer_freq": 5.0, "min_freq": 1.0, "max_freq": 15.0,
            "input": "code",
        })
        res = prepare_boundary(self._params(), self.gd, gmb, 0.001)
        self.assertTrue(bool(res["matVx2Vz2"].any()))
        self.assertTrue(bool(res["matD"].any()))
        self.assertTrue(bool(torch.isfinite(res["matD"]).all()))
        graves = build_medium(self.gd, {
            "kind": 5, "visco_kind": 1, "Qs_freq": 1.0, "input": "code",
        })
        res_g = prepare_boundary(self._params(), self.gd, graves, 0.001)
        self.assertEqual(res_g["is_enable_free"], 1)
        self.assertTrue(bool(res_g["matVx2Vz2"].any()))
        self.assertFalse(bool(res_g["matD"].any()))

    def test_acoustic_free_surface_uses_zero_matrices(self):
        md = build_medium(self.gd, {"kind": 1, "input": "code"})
        res = prepare_boundary(self._params(), self.gd, md, 0.001)
        self.assertEqual(res["timg"], 1)
        self.assertFalse(bool(res["matVx2Vz2"].any()))

    def test_boundary_config_object_accepted(self):
        from cgfd3d.config import BoundaryConfig, BoundarySideConfig
        cfg = BoundaryConfig(
            x_left=BoundarySideConfig(
                type="cfspml", number_of_layers=2, alpha_max=3.0,
                beta_max=2.5, ref_vel=5000.0,
            ),
            z_top=BoundarySideConfig(type="free"),
        )
        md = build_medium(self.gd, {"kind": 2, "input": "code"})
        res = prepare_boundary(cfg, self.gd, md, 0.001)
        self.assertEqual(res["pml"][0][0]["A"].numel(), 3)
        self.assertEqual(res["timg"], 1)


class TestBoundaryReferenceDumps(unittest.TestCase):
    def _ref(self):
        ref = os.environ.get("CGFD3D_STEP4_REF_DIR", "")
        if not ref:
            self.skipTest("CGFD3D_STEP4_REF_DIR is not set")
        return ref

    def _case(self):
        gd, idx, shape = _make_case()
        return gd, idx, shape

    def test_pml_reference_dumps_bitwise(self):
        ref = self._ref()
        meta = os.path.join(ref, "out_pml", "pml_meta.txt")
        if not os.path.exists(meta):
            self.skipTest(f"reference PML dump not found: {meta}")
        gd, idx, shape = self._case()
        md = _stub_md(2, idx, shape)
        params = _blank_params()
        for idim, pair in enumerate(
            (("x_left", "x_right"), ("y_front", "y_back"),
             ("z_bottom", "z_top"))
        ):
            for iside, side in enumerate(pair):
                params[side].update({
                    "pml": 1,
                    "num_layers": _PML_LAYERS[idim][iside],
                    "alpha_max": 3.0, "beta_max": 2.5, "ref_vel": 5000.0,
                })
        res = prepare_boundary(params, gd, md, 0.001)
        with open(meta, encoding="utf-8") as handle:
            meta_lines = handle.read().splitlines()
        aux_iter = iter([line for line in meta_lines
                         if line.startswith("aux")])
        for line in meta_lines:
            if line.startswith("side"):
                p = line.split()
                idim, iside = int(p[1]), int(p[2])
                entry = res["pml"][idim][iside]
                self.assertEqual(entry["is_pml"], int(p[4]))
                self.assertEqual(entry["num_layers"], int(p[6]))
                self.assertEqual(
                    [entry["ni1"], entry["ni2"], entry["nj1"],
                     entry["nj2"], entry["nk1"], entry["nk2"]],
                    list(map(int, p[8:14])),
                )
                aux = next(aux_iter).split()
                self.assertEqual(
                    [int(aux[1]), int(aux[2]), int(aux[3])],
                    [entry["ni2"] - entry["ni1"] + 1,
                     entry["nj2"] - entry["nj1"] + 1,
                     entry["nk2"] - entry["nk1"] + 1],
                )
                self.assertEqual(
                    int(aux[4]),
                    9 * (entry["ni2"] - entry["ni1"] + 1)
                    * (entry["nj2"] - entry["nj1"] + 1)
                    * (entry["nk2"] - entry["nk1"] + 1),
                )
            elif line.startswith("geom"):
                p = line.split()
                exp = _PML_GEOM[(int(p[1]), int(p[2]))]
                self.assertEqual(float(np.float32(p[4])), exp[0])
                self.assertEqual(float(np.float32(p[6])), exp[1])
        for idim in range(3):
            for iside in range(2):
                entry = res["pml"][idim][iside]
                if not entry["is_pml"]:
                    continue
                for key in ("A", "B", "D"):
                    path = os.path.join(
                        ref, "out_pml", f"pml_{key}_{idim}_{iside}.bin"
                    )
                    ref_arr = np.fromfile(path, dtype=np.float32)
                    _assert_bits(
                        self, entry[key].numpy(), ref_arr,
                        f"pml {idim},{iside} {key}",
                    )

    def test_ablexp_reference_dumps_bitwise(self):
        ref = self._ref()
        meta = os.path.join(ref, "out_abl", "ablexp_meta.txt")
        if not os.path.exists(meta):
            self.skipTest(f"reference ABLEXP dump not found: {meta}")
        gd, idx, shape = self._case()
        md = _stub_md(2, idx, shape)
        params = _blank_params()
        layers = ((2, 3), (2, 2), (3, 2))
        vels = ((5000.0, 5000.0), (6000.0, 6000.0), (7000.0, 7000.0))
        for idim, pair in enumerate(
            (("x_left", "x_right"), ("y_front", "y_back"),
             ("z_bottom", "z_top"))
        ):
            for iside, side in enumerate(pair):
                params[side].update({
                    "ablexp": 1,
                    "num_layers": layers[idim][iside],
                    "ref_vel": vels[idim][iside],
                })
        res = prepare_boundary(params, gd, md, 0.001)
        with open(meta, encoding="utf-8") as handle:
            meta_lines = handle.read().splitlines()
        for line in meta_lines:
            p = line.split()
            if p[0] == "blk":
                n = int(p[1])
                got = res["blk"][n]
                self.assertEqual(got["enable"], int(p[3]))
                self.assertEqual(got["ni"], int(p[5]))
                self.assertEqual(got["ni1"], int(p[6]))
                self.assertEqual(got["ni2"], int(p[7]))
                self.assertEqual(got["nj"], int(p[9]))
                self.assertEqual(got["nj1"], int(p[10]))
                self.assertEqual(got["nj2"], int(p[11]))
                self.assertEqual(got["nk"], int(p[13]))
                self.assertEqual(got["nk1"], int(p[14]))
                self.assertEqual(got["nk2"], int(p[15]))
        for key in ("Ex", "Ey", "Ez"):
            ref_arr = np.fromfile(
                os.path.join(ref, "out_abl", f"ablexp_{key}.bin"),
                dtype=np.float32,
            )
            _assert_bits(
                self, res[f"ablexp_{key}"].numpy(), ref_arr,
                f"ablexp {key}",
            )

    def test_free_surface_reference_dumps_bitwise(self):
        ref = self._ref()
        if not os.path.isdir(os.path.join(ref, "out_free2")):
            self.skipTest("reference free-surface dumps not found")
        gd, idx, shape = self._case()
        params = _blank_params()
        params["z_top"]["free_surf"] = 1
        for mtype in (2, 3, 4, 5):
            subdir = os.path.join(ref, f"out_free{mtype}")
            if not os.path.isdir(subdir):
                continue
            md = _stub_md(mtype, idx, shape,
                          visco_kind=2 if mtype == 5 else 0)
            res = prepare_boundary(params, gd, md, 0.001)
            for key in ("matVx2Vz2", "matVy2Vz2", "matD"):
                ref_arr = np.fromfile(
                    os.path.join(subdir, f"{key}.bin"), dtype=np.float32
                )
                _assert_bits(
                    self, res[key].numpy(), ref_arr,
                    f"free m{mtype} {key}",
                )


if __name__ == "__main__":
    unittest.main()
