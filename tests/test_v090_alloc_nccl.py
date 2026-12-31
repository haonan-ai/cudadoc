"""Unit tests for cudadoc v0.9.0 — CU029 PyTorch allocator conflicts & CU030 NCCL overrides."""

from __future__ import annotations

import unittest

from cudadoc.doctor import run_diagnostics
from cudadoc.models import CudaSnapshot, GpuDevice


class TestCudadocV090(unittest.TestCase):
    def test_cu029_alloc_conf_conflict_and_small_split(self) -> None:
        snap = CudaSnapshot(
            nvidia_smi_ok=True,
            driver_version="580.95",
            driver_max_cuda="13.0",
            gpus=[GpuDevice(name="RTX 5060 Ti", compute_cap="12.0")],
            pytorch_cuda_alloc_conf="max_split_size_mb:16",
            pytorch_alloc_conf="expandable_segments:True",
        )
        codes = {f.code for f in run_diagnostics(snap)}
        self.assertIn("CU029", codes)

        snap_ok = CudaSnapshot(
            nvidia_smi_ok=True,
            driver_version="580.95",
            driver_max_cuda="13.0",
            gpus=[GpuDevice(name="RTX 5060 Ti", compute_cap="12.0")],
            pytorch_alloc_conf="expandable_segments:True",
        )
        self.assertNotIn("CU029", {f.code for f in run_diagnostics(snap_ok)})

    def test_cu030_nccl_overrides(self) -> None:
        snap = CudaSnapshot(
            nvidia_smi_ok=True,
            driver_version="580.95",
            driver_max_cuda="13.0",
            gpus=[GpuDevice(name="RTX 5060 Ti", compute_cap="12.0")],
            nccl_p2p_disable="1",
            nccl_debug="INFO",
        )
        findings = {f.code: f for f in run_diagnostics(snap)}
        self.assertIn("CU030", findings)
        self.assertEqual(findings["CU030"].severity, "WARN")


if __name__ == "__main__":
    unittest.main()
