import os
import unittest

import numpy as np
import torch

from cgfd3d.fd import (
    CFL,
    FDX_NGHOSTS,
    FDY_NGHOSTS,
    FDZ_NGHOSTS,
    FDC_LEN,
    KMAX_STENCIL,
    NUM_RK_PAIRS,
    NUM_RK_STAGES,
    build_fd_tables,
    centered_operator,
)


def _bits(values, dtype=np.float32):
    arr = np.asarray(values, dtype=dtype)
    return arr.view(np.uint32 if dtype == np.float32 else np.int32)


def _assert_bits(testcase, got, expected):
    got_b = _bits(got)
    exp_b = _bits(expected)
    testcase.assertEqual(got_b.shape, exp_b.shape)
    testcase.assertTrue(
        np.array_equal(got_b, exp_b),
        f"bitwise mismatch: got {got}, expected {expected}",
    )


_FD_FLAGS = (
    (0, 0, 0),
    (1, 1, 0),
    (1, 1, 1),
    (0, 0, 1),
    (0, 1, 0),
    (1, 0, 0),
    (1, 0, 1),
    (0, 1, 1),
)


class TestFdTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = build_fd_tables(siz_iy=16, siz_iz=224)

    def test_centered_operator_api(self):
        coef, indx = centered_operator()
        self.assertEqual(indx.dtype, torch.int32)
        self.assertEqual(coef.dtype, torch.float32)
        self.assertEqual(indx.tolist(), [-3, -2, -1, 0, 1, 2, 3])
        _assert_bits(
            self,
            coef.numpy(),
            [
                -0.02084, 0.1667, -0.7709, 0.0,
                0.7709, -0.1667, 0.02084,
            ],
        )

    def test_rk_coefficients(self):
        t = self.tables
        _assert_bits(self, t.rk_a.numpy(), [0.5, 0.5, 1.0])
        _assert_bits(
            self,
            t.rk_b.numpy(),
            [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0],
        )
        _assert_bits(self, t.rk_rhs_time.numpy(), [0.0, 0.5, 0.5, 1.0])
        self.assertEqual(t.rk_a.dtype, torch.float32)
        self.assertEqual(t.rk_b.dtype, torch.float32)
        self.assertEqual(t.rk_rhs_time.dtype, torch.float32)
        self.assertEqual(t.num_rk_stages, NUM_RK_STAGES)
        self.assertEqual(t.num_of_pairs, NUM_RK_PAIRS)
        self.assertEqual(t.cfl, CFL)
        self.assertAlmostEqual(t.cfl, 1.3, places=6)

    def test_pair_direction_layout(self):
        t = self.tables
        self.assertEqual(t.pair_fdx_indx.shape, (8, 4, 4, KMAX_STENCIL))
        self.assertEqual(t.pair_fdy_indx.shape, (8, 4, 4, KMAX_STENCIL))
        self.assertEqual(t.pair_fdz_indx.shape, (8, 4, 4, KMAX_STENCIL))
        for ipair, flags in enumerate(_FD_FLAGS):
            for istage in range(NUM_RK_STAGES):
                for axis, (indx, length) in enumerate((
                    (t.pair_fdx_indx, t.pair_fdx_len),
                    (t.pair_fdy_indx, t.pair_fdy_len),
                    (t.pair_fdz_indx, t.pair_fdz_len),
                )):
                    direction = (flags[axis] + istage) % 2
                    n0 = int(length[ipair, istage, 0])
                    self.assertEqual(n0, 2)
                    self.assertEqual(
                        indx[ipair, istage, 0, :n0].tolist(),
                        [-1, 0] if direction == 0 else [0, 1],
                    )
                    n3 = int(length[ipair, istage, 3])
                    self.assertEqual(n3, 5)
                    self.assertEqual(
                        indx[ipair, istage, 3, :n3].tolist(),
                        [-3, -2, -1, 0, 1] if direction == 0
                        else [-1, 0, 1, 2, 3],
                    )
        # Spot checks of layer lengths and left/right counts.
        self.assertEqual(t.pair_fdz_len[0, 0].tolist(), [2, 2, 3, 5])
        self.assertEqual(t.pair_fdx_len[2, 0].tolist(), [2, 2, 3, 5])
        self.assertEqual(t.pair_fdx_left_len[0, 0].tolist(), [1, 1, 2, 3])
        self.assertEqual(t.pair_fdx_right_len[0, 0].tolist(), [0, 0, 0, 1])
        self.assertEqual(t.pair_fdx_left_len[0, 1].tolist(), [0, 0, 0, 1])
        self.assertEqual(t.pair_fdx_right_len[0, 1].tolist(), [1, 1, 2, 3])

    def test_stencil_coefficients_and_derivative_moment(self):
        t = self.tables
        # Exact reference coefficients from the original fd_t.cu tables.
        _assert_bits(
            self, t.pair_fdx_coef[0, 0, 0, :2].numpy(), [-1.0, 1.0]
        )
        _assert_bits(
            self,
            t.pair_fdx_coef[0, 0, 2, :3].numpy(),
            [1.0 / 6.0, -8.0 / 6.0, 7.0 / 6.0],
        )
        _assert_bits(
            self,
            t.pair_fdx_coef[2, 0, 3, :5].numpy(),
            [-0.291647047, -0.666745142, 1.250117713,
             -0.333411808, 0.041686285],
        )
        _assert_bits(
            self,
            t.pair_fdx_coef[0, 0, 3, :5].numpy(),
            [-0.041686285, 0.333411808, -1.250117713,
             0.666745142, 0.291647047],
        )
        for axis, (indx, coef, length) in enumerate((
            (t.pair_fdx_indx, t.pair_fdx_coef, t.pair_fdx_len),
            (t.pair_fdy_indx, t.pair_fdy_coef, t.pair_fdy_len),
            (t.pair_fdz_indx, t.pair_fdz_coef, t.pair_fdz_len),
        )):
            for ipair in range(NUM_RK_PAIRS):
                for istage in range(NUM_RK_STAGES):
                    for ilay in range(4):
                        n = int(length[ipair, istage, ilay])
                        idx = indx[ipair, istage, ilay, :n].to(
                            torch.float64
                        ).numpy()
                        c = coef[ipair, istage, ilay, :n].to(
                            torch.float64
                        ).numpy()
                        # Derivative stencils annihilate constants and
                        # reproduce unit slope for linear functions.
                        self.assertAlmostEqual(
                            float(c.sum()), 0.0, delta=1.0e-6
                        )
                        self.assertAlmostEqual(
                            float((c * idx).sum()), 1.0, delta=1.0e-6
                        )

    def test_centered_tables(self):
        t = self.tables
        self.assertEqual(t.center_indx.shape, (4, 7))
        self.assertEqual(t.center_len.tolist(), [3, 3, 5, 7])
        self.assertEqual(t.center_half_len.tolist(), [1, 1, 2, 3])
        self.assertEqual(t.fdc_len, FDC_LEN)
        self.assertEqual(t.fdc_half_len, 3)
        self.assertEqual(t.fdc_nghosts, 3)
        _assert_bits(
            self,
            t.fdc_coef.numpy(),
            [-0.02084, 0.1667, -0.7709, 0.0,
             0.7709, -0.1667, 0.02084],
        )
        self.assertEqual(t.fdc_indx.tolist(), [-3, -2, -1, 0, 1, 2, 3])
        _assert_bits(
            self,
            t.center_coef[2, :5].numpy(),
            [0.08333333, -0.6666666, 0.0, 0.6666666, -0.08333333],
        )
        _assert_bits(
            self, t.center_coef[0, :3].numpy(), [-0.5, 0.0, 0.5]
        )

    def test_shift_layout(self):
        t = self.tables
        self.assertEqual(t.pair_fdx_shift.dtype, torch.int64)
        self.assertEqual(t.pair_fdy_shift.dtype, torch.int64)
        self.assertEqual(t.pair_fdz_shift.dtype, torch.int64)
        self.assertTrue(torch.equal(
            t.pair_fdx_shift, t.pair_fdx_indx.to(torch.int64)
        ))
        self.assertTrue(torch.equal(
            t.pair_fdy_shift, t.pair_fdy_indx.to(torch.int64) * 16
        ))
        self.assertTrue(torch.equal(
            t.pair_fdz_shift, t.pair_fdz_indx.to(torch.int64) * 224
        ))
        # Negative indices stay negative in the signed shift tables.
        self.assertEqual(int(t.pair_fdy_shift[0, 0, 3, 0]), -3 * 16)
        self.assertEqual(int(t.pair_fdz_shift[0, 0, 3, 0]), -3 * 224)

    def test_metadata_and_to_dict(self):
        t = self.tables
        self.assertEqual(t.fdx_nghosts, FDX_NGHOSTS)
        self.assertEqual(t.fdy_nghosts, FDY_NGHOSTS)
        self.assertEqual(t.fdz_nghosts, FDZ_NGHOSTS)
        self.assertEqual(t.fdx_max_len, 5)
        self.assertEqual(t.fdy_max_len, 5)
        self.assertEqual(t.fdz_max_len, 5)
        self.assertEqual(t.fdx_max_half_len, 3)
        self.assertEqual(t.fdy_max_half_len, 3)
        self.assertEqual(t.fdz_max_half_len, 3)
        self.assertEqual(t.num_of_fdx_op, 4)
        self.assertEqual(t.num_of_fdy_op, 4)
        self.assertEqual(t.num_of_fdz_op, 4)
        d = t.to_dict()
        for key in (
            "rk_a", "rk_b", "rk_rhs_time",
            "pair_fdx_indx", "pair_fdx_coef", "pair_fdx_len",
            "pair_fdy_indx", "pair_fdy_coef", "pair_fdy_len",
            "pair_fdz_indx", "pair_fdz_coef", "pair_fdz_len",
            "center_indx", "center_coef", "center_len",
            "fdc_indx", "fdc_coef",
            "pair_fdx_shift", "pair_fdy_shift", "pair_fdz_shift",
        ):
            self.assertIn(key, d)
        self.assertIs(d["pair_fdz_indx"], t.pair_fdz_indx)

    def test_shifts_optional(self):
        t = build_fd_tables()
        self.assertIsNone(t.pair_fdx_shift)
        self.assertIsNone(t.pair_fdy_shift)
        self.assertIsNone(t.pair_fdz_shift)
        d = t.to_dict()
        self.assertNotIn("pair_fdx_shift", d)

    def test_reference_dumps_bitwise(self):
        ref = os.environ.get("CGFD3D_STEP4_REF_DIR", "")
        if not ref:
            self.skipTest("CGFD3D_STEP4_REF_DIR is not set")
        ref_fd = os.path.join(ref, "out_fd")
        if not os.path.isdir(ref_fd):
            self.skipTest(f"reference FD dump not found: {ref_fd}")
        t = build_fd_tables(siz_iy=16, siz_iz=224)

        def load(name, dtype):
            return np.fromfile(os.path.join(ref_fd, name), dtype=dtype)

        _assert_bits(self, t.rk_a.numpy(), load("rk_a.bin", np.float32))
        _assert_bits(self, t.rk_b.numpy(), load("rk_b.bin", np.float32))
        _assert_bits(
            self, t.rk_rhs_time.numpy(), load("rk_rhs_time.bin", np.float32)
        )
        _assert_bits(
            self, t.fdc_indx.numpy(), load("fdc_indx.bin", np.int32)
        )
        _assert_bits(
            self, t.fdc_coef.numpy(), load("fdc_coef.bin", np.float32)
        )
        tables = {
            "fdx": (t.pair_fdx_indx, t.pair_fdx_coef, t.pair_fdx_len),
            "fdy": (t.pair_fdy_indx, t.pair_fdy_coef, t.pair_fdy_len),
            "fdz": (t.pair_fdz_indx, t.pair_fdz_coef, t.pair_fdz_len),
        }
        for ipair in range(NUM_RK_PAIRS):
            for istage in range(NUM_RK_STAGES):
                for ilay in range(4):
                    for axis, (indx, coef, length) in tables.items():
                        n = int(length[ipair, istage, ilay])
                        ridx = load(
                            f"{axis}_indx_{ipair}_{istage}_{ilay}.bin",
                            np.int32,
                        )
                        rcoef = load(
                            f"{axis}_coef_{ipair}_{istage}_{ilay}.bin",
                            np.float32,
                        )
                        _assert_bits(
                            self,
                            indx[ipair, istage, ilay, :n].numpy(),
                            ridx,
                        )
                        _assert_bits(
                            self,
                            coef[ipair, istage, ilay, :n].numpy(),
                            rcoef,
                        )
        ops_path = os.path.join(ref_fd, "fd_ops.txt")
        if os.path.exists(ops_path):
            axis_meta = (
                (t.pair_fdx_len, t.pair_fdx_half_len,
                 t.pair_fdx_left_len, t.pair_fdx_right_len),
                (t.pair_fdy_len, t.pair_fdy_half_len,
                 t.pair_fdy_left_len, t.pair_fdy_right_len),
                (t.pair_fdz_len, t.pair_fdz_half_len,
                 t.pair_fdz_left_len, t.pair_fdz_right_len),
            )
            with open(ops_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.replace("|", " ").split()
                    ipair, istage, ilay = map(int, parts[:3])
                    vals = list(map(int, parts[3:]))
                    for axis, group in enumerate(axis_meta):
                        base = axis * 5
                        for off, tensor in enumerate(group):
                            self.assertEqual(
                                int(tensor[ipair, istage, ilay]),
                                vals[base + off],
                            )


if __name__ == "__main__":
    unittest.main()
