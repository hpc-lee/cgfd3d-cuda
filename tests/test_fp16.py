"""Tests for FP16 low-memory scaling, allocation, and finiteness checks."""

import math
import unittest

import torch

from cgfd3d import _cuda
from cgfd3d.boundary import prepare_boundary
from cgfd3d.fd import build_fd_tables
from cgfd3d.grid import calc_metric, generate_cartesian
from cgfd3d.medium import build_medium
from cgfd3d.solver.allocation import allocate_device_buffers
from cgfd3d.solver.inputs import SolverInputs
from cgfd3d.solver.runner import _check_lowmem_finite
from cgfd3d.solver.scaling import (
    MEDIUM_SCALE_BASE,
    MEDIUM_SCALE_ORDER,
    METRIC_SCALE_BASE,
    METRIC_SCALE_ORDER,
    SCALE_VECTOR_LEN,
    quantize_half_cpu,
    scale_from_estimate,
    scale_from_max,
    tensor_scale,
)

CUDA = torch.cuda.is_available()


def _is_power_of_two(value: float) -> bool:
    mantissa, _ = math.frexp(value)
    return value > 0.0 and mantissa == 0.5


class TestScalingHelpers(unittest.TestCase):
    def test_scale_vector_layout(self):
        self.assertEqual(len(METRIC_SCALE_ORDER), 10)
        self.assertEqual(METRIC_SCALE_BASE, 69)
        self.assertEqual(MEDIUM_SCALE_BASE, 79)
        self.assertEqual(SCALE_VECTOR_LEN, MEDIUM_SCALE_BASE
                         + len(MEDIUM_SCALE_ORDER))
        for name in ("rho", "kappa", "lambda", "mu", "c11", "c33",
                     "c66", "Qp", "Qs"):
            self.assertIn(name, MEDIUM_SCALE_ORDER)

    def test_scale_from_max_and_estimate(self):
        self.assertEqual(scale_from_max(0.0), 1.0)
        self.assertEqual(scale_from_max(float("nan")), 1.0)
        self.assertEqual(scale_from_max(-1.0), 1.0)
        for value in (1e-8, 1.0, 1234.5, 1e12):
            sc = scale_from_max(value)
            self.assertTrue(_is_power_of_two(sc))
            ratio = value / sc
            self.assertLessEqual(ratio, 2.0 ** 14)
            self.assertGreater(ratio, 2.0 ** 13)
        self.assertEqual(scale_from_estimate(0.0), 1.0)
        sc = scale_from_estimate(1000.0, 8)
        self.assertTrue(_is_power_of_two(sc))
        stored = 1000.0 / sc
        self.assertGreater(stored, 2.0 ** 7)
        self.assertLessEqual(stored, 2.0 ** 8)

    def test_tensor_scale_and_quantize(self):
        x = torch.tensor([[-3.0, 1.0], [2.0, -0.5]], dtype=torch.float32)
        sc = tensor_scale(x)
        self.assertEqual(sc, scale_from_max(3.0))
        q = quantize_half_cpu(x, sc)
        self.assertEqual(q.dtype, torch.float16)
        self.assertEqual(tuple(q.shape), (2, 2))
        dequant = q.to(torch.float32) * sc
        self.assertTrue(torch.equal(dequant, torch.tensor(
            [[-3.0, 1.0], [2.0, -0.5]], dtype=torch.float32)))
        self.assertEqual(tensor_scale(torch.zeros(0)), 1.0)


@unittest.skipUnless(CUDA, "CUDA required")
class TestLowmemRuntime(unittest.TestCase):
    def _fixture(self):
        gd = generate_cartesian(
            7, 6, 5, 10.0, 10.0, 10.0, 0.0, 0.0, -50.0
        )
        calc_metric(gd)
        fd = build_fd_tables(siz_iy=gd.nx, siz_iz=gd.nx * gd.ny)
        inputs = SolverInputs.from_grid_and_fd(gd, fd)
        md = build_medium(inputs, {"kind": 2, "input": "code"})
        boundary = {
            "x_left": {"pml": 1, "ablexp": 0, "free_surf": 0,
                       "num_layers": 1, "alpha_max": 3.0,
                       "beta_max": 2.5, "ref_vel": 5000.0},
            "x_right": {"pml": 1, "ablexp": 0, "free_surf": 0,
                        "num_layers": 1, "alpha_max": 3.0,
                        "beta_max": 2.5, "ref_vel": 5000.0},
            "y_front": {"pml": 1, "ablexp": 0, "free_surf": 0,
                        "num_layers": 1, "alpha_max": 3.0,
                        "beta_max": 2.5, "ref_vel": 5000.0},
            "y_back": {"pml": 1, "ablexp": 0, "free_surf": 0,
                       "num_layers": 1, "alpha_max": 3.0,
                       "beta_max": 2.5, "ref_vel": 5000.0},
            "z_bottom": {"pml": 1, "ablexp": 0, "free_surf": 0,
                         "num_layers": 1, "alpha_max": 3.0,
                         "beta_max": 2.5, "ref_vel": 5000.0},
            "z_top": {"pml": 0, "ablexp": 0, "free_surf": 1,
                      "num_layers": 0, "alpha_max": 0.0,
                      "beta_max": 0.0, "ref_vel": 0.0},
        }
        bdata = prepare_boundary(boundary, inputs, md, 0.001)
        params = {
            "dt": 0.001, "steps": 2, "t0": 0.0,
            "boundary": boundary, "boundary_data": bdata,
            "stations": [], "lines": [], "snapshots": [],
            "chunk_steps": 10,
        }
        return inputs, md, params

    def test_lowmem_allocation_layout(self):
        inputs, md, params = self._fixture()
        md.rho_to_slow()
        wave_scales = [2.0 ** 2] * 3 + [2.0 ** 8] * 6
        params["lowmem_fp16"] = True
        bufs = allocate_device_buffers(
            inputs, md, params, wave_scales=wave_scales,
        )
        siz = int(inputs.nx) * int(inputs.ny) * int(inputs.nz)
        self.assertEqual(tuple(bufs["wave"].shape), (4, 9, siz))
        self.assertEqual(bufs["wave"].dtype, torch.float16)
        self.assertEqual(bufs["pml_aux"].dtype, torch.float32)
        self.assertEqual(bufs["scales"].dtype, torch.float32)
        self.assertEqual(int(bufs["scales"].numel()), SCALE_VECTOR_LEN)
        self.assertEqual(bufs["scales"][:9].tolist(), wave_scales)
        for name in ("jac", "xi_x", "xi_z", "zeta_x", "zeta_z"):
            self.assertEqual(bufs[f"metric_{name}"].dtype, torch.float16)
            expected = tensor_scale(getattr(inputs, name))
            slot = METRIC_SCALE_BASE + METRIC_SCALE_ORDER.index(name)
            self.assertEqual(float(bufs["scales"][slot]), expected)
        for name in ("rho", "lambda", "mu"):
            self.assertEqual(bufs[f"medium_{name}"].dtype, torch.float16)
            expected = tensor_scale(md.raw_component(name))
            slot = MEDIUM_SCALE_BASE + MEDIUM_SCALE_ORDER.index(name)
            self.assertEqual(float(bufs["scales"][slot]), expected)
        # Default path remains FP32.
        inputs2, md2, params2 = self._fixture()
        md2.rho_to_slow()
        bufs2 = allocate_device_buffers(inputs2, md2, params2)
        self.assertEqual(bufs2["wave"].dtype, torch.float32)
        self.assertEqual(bufs2["metric_jac"].dtype, torch.float32)
        self.assertNotIn("scales", bufs2)

    def test_all_finite_and_lowmem_check(self):
        good = torch.zeros(16, dtype=torch.float16, device="cuda")
        self.assertTrue(bool(_cuda.all_finite(good)))
        for bad_value in (float("nan"), float("inf"), float("-inf")):
            bad = good.clone()
            bad[3] = bad_value
            self.assertFalse(bool(_cuda.all_finite(bad)))

        class Levels:
            pass

        levels = Levels()
        levels.pre = torch.zeros(16, dtype=torch.float16, device="cuda")
        levels.aux_pre = torch.zeros(8, dtype=torch.float32, device="cuda")
        _check_lowmem_finite(levels, 1000)
        levels.pre[2] = float("nan")
        with self.assertRaisesRegex(
            RuntimeError,
            r"non-finite value in active wavefield layer.*completed steps=1000",
        ):
            _check_lowmem_finite(levels, 1000)
        levels.pre[2] = 0.0
        levels.aux_pre[1] = float("inf")
        with self.assertRaisesRegex(
            RuntimeError,
            r"non-finite value in active PML auxiliary layer.*completed steps=1000",
        ):
            _check_lowmem_finite(levels, 1000)


if __name__ == "__main__":
    unittest.main()
