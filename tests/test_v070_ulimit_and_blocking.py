"""Tests for cudadoc v0.7.0: CU025 (ulimit -n DataLoader FD limit) and CU026 (CUDA_LAUNCH_BLOCKING)."""

from __future__ import annotations

import unittest

from cudadoc.doctor import run_diagnostics
from cudadoc.models import CudaSnapshot, GpuDevice


class TestV070UlimitAndBlocking(unittest.TestCase):
    def test_cu025_low_nofile_soft_limit_triggers_and_high_passes(self) -> None:
        snap_low = CudaSnapshot(
            nvidia_smi_ok=True,
            driver_version="575.57.08",
            driver_max_cuda="12.9",
            gpus=[GpuDevice(name="NVIDIA RTX 5060 Ti", driver_version="575.57.08", compute_cap="12.0", memory_mib=16384, memory_free_mib=15000)],
            nofile_soft=1024,
            nofile_hard=1048576,
        )
        by_code = {f.code: f for f in run_diagnostics(snap_low)}
        self.assertIn("CU025", by_code)
        self.assertIn("ulimit -n 65536", by_code["CU025"].suggestion_en)

        snap_ok = CudaSnapshot(
            nvidia_smi_ok=True,
            driver_version="575.57.08",
            driver_max_cuda="12.9",
            gpus=[GpuDevice(name="NVIDIA RTX 5060 Ti", driver_version="575.57.08", compute_cap="12.0", memory_mib=16384, memory_free_mib=15000)],
            nofile_soft=65536,
            nofile_hard=1048576,
        )
        self.assertNotIn("CU025", {f.code for f in run_diagnostics(snap_ok)})

    def test_cu026_cuda_launch_blocking_and_dsa_flagged(self) -> None:
        snap = CudaSnapshot(
            nvidia_smi_ok=True,
            driver_version="575.57.08",
            driver_max_cuda="12.9",
            gpus=[GpuDevice(name="NVIDIA RTX 5060 Ti", driver_version="575.57.08", compute_cap="12.0", memory_mib=16384, memory_free_mib=15000)],
            cuda_launch_blocking="1",
            torch_use_cuda_dsa="1",
        )
        by_code = {f.code: f for f in run_diagnostics(snap)}
        self.assertIn("CU026", by_code)
        self.assertIn("CUDA_LAUNCH_BLOCKING=1", by_code["CU026"].title_en)
        self.assertIn("TORCH_USE_CUDA_DSA=1", by_code["CU026"].title_en)


if __name__ == "__main__":
    unittest.main()
