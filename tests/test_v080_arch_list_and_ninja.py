"""Tests for cudadoc v0.8.0: CU027 TORCH_CUDA_ARCH_LIST mismatch & CU028 missing ninja."""

from __future__ import annotations

import unittest

from cudadoc.doctor import run_diagnostics
from cudadoc.models import CudaSnapshot, GpuDevice


class TestV080ArchListAndNinja(unittest.TestCase):
    def test_cu027_arch_list_mismatch_and_ptx_coverage(self) -> None:
        gpu = GpuDevice(name="NVIDIA GeForce RTX 5060 Ti", driver_version="575.51", compute_cap="12.0", memory_mib=16384)
        snap_bad = CudaSnapshot(
            nvidia_smi_ok=True,
            driver_version="575.51",
            driver_max_cuda="12.8",
            gpus=[gpu],
            torch_cuda_arch_list="8.0;8.6;8.9",
        )
        self.assertIn("CU027", {f.code for f in run_diagnostics(snap_bad)})

        snap_exact = CudaSnapshot(
            nvidia_smi_ok=True,
            driver_version="575.51",
            driver_max_cuda="12.8",
            gpus=[gpu],
            torch_cuda_arch_list="8.9;12.0",
        )
        self.assertNotIn("CU027", {f.code for f in run_diagnostics(snap_exact)})

        snap_ptx = CudaSnapshot(
            nvidia_smi_ok=True,
            driver_version="575.51",
            driver_max_cuda="12.8",
            gpus=[gpu],
            torch_cuda_arch_list="8.9+PTX",
        )
        self.assertNotIn("CU027", {f.code for f in run_diagnostics(snap_ptx)})

    def test_cu028_missing_ninja(self) -> None:
        snap = CudaSnapshot(
            os_id="ubuntu",
            nvidia_smi_ok=True,
            driver_version="575.51",
            driver_max_cuda="12.8",
            nvcc_version="12.8",
            torch_version="2.7.0+cu128",
            torch_cuda_tag="cu128",
            has_ninja=False,
        )
        self.assertIn("CU028", {f.code for f in run_diagnostics(snap)})

        snap.has_ninja = True
        self.assertNotIn("CU028", {f.code for f in run_diagnostics(snap)})


if __name__ == "__main__":
    unittest.main()
