"""Comprehensive unit, adversarial, XSS, and CLI E2E tests for cudadoc."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from cudadoc import __version__
from cudadoc.cli import main
from cudadoc.doctor import (
    recommend_pytorch_install,
    render_doctor_html,
    render_doctor_markdown,
    render_doctor_report,
    run_diagnostics,
)
from cudadoc.models import CudaSnapshot, GpuDevice
from cudadoc.probe import (
    SystemProbe,
    parse_docker_daemon_nvidia,
    parse_kernel_lockdown,
    parse_nvcc_version,
    parse_nvidia_smi_header,
    parse_nvidia_smi_query,
    parse_proc_nvidia_version,
    parse_torch_cuda_tag,
)

SAMPLE_SMI_BANNER = """
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 590.48.01              Driver Version: 590.48.01      CUDA Version: 13.1     |
+-----------------------------------------------------------------------------------------+
"""

SAMPLE_SMI_QUERY = "NVIDIA GeForce RTX 5060 Ti, 590.48.01, 12.0, 16311 MiB\n"


class CudaDocTests(unittest.TestCase):
    def test_parsers(self) -> None:
        self.assertEqual(parse_nvidia_smi_header(SAMPLE_SMI_BANNER), ("590.48.01", "13.1"))
        gpus = parse_nvidia_smi_query(SAMPLE_SMI_QUERY)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].sm_tag, "sm_120")
        self.assertEqual(gpus[0].memory_mib, 16311)
        self.assertEqual(
            parse_proc_nvidia_version("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  590.48.01  Release"),
            "590.48.01",
        )
        self.assertEqual(parse_nvcc_version("Cuda compilation tools, release 12.8, V12.8.93"), "12.8")
        self.assertEqual(parse_torch_cuda_tag("2.7.0+cu128"), "cu128")
        self.assertEqual(parse_torch_cuda_tag("2.6.0+cpu"), "cpu")
        self.assertEqual(parse_kernel_lockdown("none [integrity] confidentiality"), "integrity")
        self.assertTrue(parse_docker_daemon_nvidia('{"runtimes": {"nvidia": {"path": "nvidia-container-runtime"}}}'))
        self.assertFalse(parse_docker_daemon_nvidia("{bad json"))

    def test_cu001_to_cu018_diagnostic_rules(self) -> None:
        # 1. NVML mismatch + Secure Boot Lockdown + Nouveau
        s1 = CudaSnapshot(
            nvidia_smi_ok=False,
            nvidia_smi_error="Failed to initialize NVML: Driver/library version mismatch",
            loaded_modules=("nouveau",),
            kernel_lockdown_mode="integrity",
        )
        c1 = {f.code for f in run_diagnostics(s1)}
        self.assertTrue({"CU001", "CU003", "CU004"}.issubset(c1))

        # 2. Kernel != userspace, missing uvm, CUDA_VISIBLE_DEVICES="", CPU torch, Docker missing ctk, Wayland modeset=N, CUDA_CACHE_DISABLE, ldconfig missing, dev perm
        s2 = CudaSnapshot(
            nvidia_smi_ok=True,
            driver_version="570.86.10",
            driver_max_cuda="12.8",
            kernel_module_version="565.57.01",
            gpus=[GpuDevice("RTX 4090", "570.86.10", "8.9", 24564)],
            loaded_modules=("nvidia", "nvidia_drm"),
            session_type="wayland",
            nvidia_drm_modeset="N",
            cuda_visible_devices="",
            cuda_cache_disable="1",
            torch_version="2.6.0+cpu",
            torch_cuda_tag="cpu",
            docker_installed=True,
            nvidia_ctk_installed=False,
            dev_nvidia_paths=("/dev/nvidia0",),
            dev_nvidia_readable=False,
            ldconfig_has_libcuda=False,
        )
        c2 = {f.code for f in run_diagnostics(s2)}
        self.assertTrue({"CU002", "CU005", "CU006", "CU007", "CU013", "CU015", "CU016", "CU017", "CU018"}.issubset(c2))

        # 3. Blackwell sm_120 with cu124 PyTorch + nvcc > driver + multi-CUDA split-brain + stale CUDA_HOME + WSL2 libcuda shadow
        s3 = CudaSnapshot(
            is_wsl2=True,
            nvidia_smi_ok=True,
            driver_version="560.35.03",
            driver_max_cuda="12.6",
            gpus=[GpuDevice("RTX 5060 Ti", "560.35.03", "12.0", 16311)],
            nvcc_version="12.8",
            cuda_install_dirs=("/usr/local/cuda-12.4", "/usr/local/cuda-12.8"),
            cuda_home="/usr/local/cuda-12.2",
            ld_library_path="/usr/local/cuda-12.4/lib64",
            torch_version="2.6.0+cu124",
            torch_cuda_tag="cu124",
            wsl_shadow_libcuda_paths=("/usr/local/cuda/lib64/libcuda.so.1",),
        )
        c3 = {f.code for f in run_diagnostics(s3)}
        self.assertTrue({"CU009", "CU010", "CU011", "CU012", "CU014"}.issubset(c3))
        tag, uv_cmd, _ = recommend_pytorch_install(s3)
        self.assertEqual(tag, "cu128")
        self.assertIn("/whl/cu128", uv_cmd)

        # 4. PyTorch cu128 > driver max CUDA 12.4 -> CU008
        s4 = CudaSnapshot(
            nvidia_smi_ok=True,
            driver_version="550.54.14",
            driver_max_cuda="12.4",
            gpus=[GpuDevice("RTX 3090", "550.54.14", "8.6", 24576)],
            torch_version="2.7.0+cu128",
            torch_cuda_tag="cu128",
        )
        self.assertIn("CU008", {f.code for f in run_diagnostics(s4)})

    def test_healthy_host_reports_cu000_and_html_escapes_xss(self) -> None:
        snap = CudaSnapshot(
            os_name='Ubuntu <script>alert(1)</script>',
            nvidia_smi_ok=True,
            driver_version="590.48.01",
            driver_max_cuda="13.1",
            kernel_module_version="590.48.01",
            gpus=[GpuDevice("RTX 5060 Ti", "590.48.01", "12.0", 16311)],
            loaded_modules=("nvidia", "nvidia_uvm", "nvidia_drm"),
            nvidia_drm_modeset="Y",
            torch_version="2.7.0+cu128",
            torch_cuda_tag="cu128",
            docker_installed=True,
            nvidia_ctk_installed=True,
            docker_has_nvidia_runtime=True,
            dev_nvidia_paths=("/dev/nvidia0", "/dev/nvidia-uvm"),
            dev_nvidia_readable=True,
            ldconfig_has_libcuda=True,
        )
        findings = run_diagnostics(snap)
        self.assertEqual([f.code for f in findings], ["CU000"])
        html_out = render_doctor_html(snap, findings, lang="zh")
        self.assertIn("Content-Security-Policy", html_out)
        self.assertNotIn("<script>alert(1)</script>", html_out)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_out)
        self.assertIn("## cudadoc", render_doctor_markdown(snap, findings, lang="en"))
        self.assertIn("cudadoc", render_doctor_report(snap, findings, lang="zh"))

    def test_probe_with_mocked_fs_and_cli_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "etc").mkdir()
            (root / "proc/driver/nvidia").mkdir(parents=True)
            (root / "usr/local/cuda-12.6").mkdir(parents=True)
            (root / "usr/local/cuda-12.8").mkdir(parents=True)
            (root / "etc/os-release").write_text('ID="ubuntu"\nPRETTY_NAME="Ubuntu 24.04"\n', encoding="utf-8")
            (root / "proc/driver/nvidia/version").write_text("NVRM version: Kernel Module  590.48.01\n", encoding="utf-8")
            (root / "proc/modules").write_text("nvidia 123 0\nnvidia_uvm 45 0\n", encoding="utf-8")

            def fake_cmd(cmd: list[str]) -> tuple[int, str]:
                if cmd == ["nvidia-smi"]:
                    return 0, SAMPLE_SMI_BANNER
                if cmd[0] == "nvidia-smi" and "--query-gpu=" in cmd[1]:
                    return 0, SAMPLE_SMI_QUERY
                if cmd == ["nvcc", "--version"]:
                    return 0, "release 12.8, V12.8.93"
                if cmd == ["ldconfig", "-p"]:
                    return 0, "\tlibcuda.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libcuda.so.1\n"
                return 1, ""

            snap = SystemProbe(
                root_dir=root,
                env={"CUDA_VISIBLE_DEVICES": "9"},
                run_cmd=fake_cmd,
                torch_version_override="2.6.0+cpu",
                which_fn=lambda name: f"/usr/bin/{name}" if name in {"nvcc"} else None,
            ).collect()
            codes = {f.code for f in run_diagnostics(snap)}
            self.assertIn("CU006", codes)
            self.assertIn("CU007", codes)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["doctor", "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["version"], __version__)
            self.assertIn("recommended_pytorch", data)

    def test_v020_onnx_collision_triton_cc_vram_pressure_and_nvidia_caps_dir(self) -> None:
        # CU019: onnxruntime + onnxruntime-gpu collision
        s_onnx = CudaSnapshot(
            gpus=[GpuDevice("NVIDIA GeForce RTX 4090", "570.124", "8.9", 24564, 22000)],
            installed_ml_packages=("onnxruntime", "onnxruntime-gpu"),
        )
        self.assertIn("CU019", {f.code for f in run_diagnostics(s_onnx)})

        # CU019: triton installed without gcc/clang
        s_triton = CudaSnapshot(
            gpus=[GpuDevice("NVIDIA GeForce RTX 4090", "570.124", "8.9", 24564, 22000)],
            installed_ml_packages=("triton",),
            has_c_compiler=False,
        )
        self.assertIn("CU019", {f.code for f in run_diagnostics(s_triton)})

        # CU020: low free VRAM (< 512 MiB)
        s_vram = CudaSnapshot(
            gpus=[GpuDevice("NVIDIA GeForce RTX 5060 Ti", "595.99.02", "12.0", 16311, 128)],
        )
        self.assertIn("CU020", {f.code for f in run_diagnostics(s_vram)})

        # 5-column nvidia-smi query parses memory_free_mib cleanly
        parsed = parse_nvidia_smi_query("NVIDIA GeForce RTX 5060 Ti, 595.99.02, 12.0, 16311 MiB, 14200 MiB\n")
        self.assertEqual(parsed[0].memory_free_mib, 14200)

        # /dev/nvidia-caps directory must NOT be treated as an unreadable char device
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dev/nvidia-caps").mkdir(parents=True)
            (root / "dev/nvidia0").write_text("", encoding="utf-8")
            snap = SystemProbe(root_dir=root, env={}, run_cmd=lambda _c: (1, ""), which_fn=lambda _n: None).collect()
            self.assertEqual(snap.dev_nvidia_paths, ("/dev/nvidia0",))

    def test_v030_mixed_cu11_cu12_wheels_and_env_snippet(self) -> None:
        from cudadoc.doctor import render_cuda_env_snippet

        s_mix = CudaSnapshot(
            gpus=[GpuDevice("NVIDIA GeForce RTX 4090", "570.124", "8.9", 24564, 22000)],
            installed_ml_packages=("nvidia-cublas-cu11", "nvidia-cublas-cu12"),
        )
        self.assertIn("CU021", {f.code for f in run_diagnostics(s_mix)})

        sh_out = render_cuda_env_snippet("/usr/local/cuda-12.8/", shell="sh")
        self.assertIn("export CUDA_HOME=/usr/local/cuda-12.8", sh_out)
        self.assertIn("export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:", sh_out)
        fish_out = render_cuda_env_snippet("/usr/local/cuda-12.8", shell="fish")
        self.assertIn("set -gx CUDA_HOME /usr/local/cuda-12.8", fish_out)
        self.assertIn("fish_add_path -P /usr/local/cuda-12.8/bin", fish_out)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["env", "--cuda", "/usr/local/cuda-12.8"])
        self.assertEqual(rc, 0)
        self.assertIn("export CUDA_HOME=/usr/local/cuda-12.8", buf.getvalue())

    def test_v040_compat_offline_lookup(self) -> None:
        from cudadoc.doctor import lookup_gpu_compat

        all_rows = lookup_gpu_compat("all")
        self.assertGreaterEqual(len(all_rows), 5)
        bw = lookup_gpu_compat("rtx5060ti")
        self.assertEqual(len(bw), 1)
        self.assertEqual(bw[0]["sm"], "sm_120")
        self.assertIn("cu128", bw[0]["recommended_torch"])
        self.assertEqual(lookup_gpu_compat("nonexistent_gpu_xyz"), [])

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["compat", "sm_89", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["matches"][0]["sm"], "sm_89")

    def test_v050_nvcc_torch_abi_and_dev_shm(self) -> None:
        s_abi = CudaSnapshot(
            gpus=[GpuDevice("NVIDIA GeForce RTX 5060 Ti", "590.48", "12.0", 16311, 15000)],
            driver_version="590.48",
            driver_max_cuda="13.1",
            nvcc_version="12.4",
            torch_version="2.7.0+cu128",
            torch_cuda_tag="cu128",
            dev_shm_mib=64,
        )
        codes = {f.code for f in run_diagnostics(s_abi)}
        self.assertIn("CU022", codes)
        self.assertIn("CU023", codes)

        s_ok = CudaSnapshot(
            gpus=[GpuDevice("NVIDIA GeForce RTX 5060 Ti", "590.48", "12.0", 16311, 15000)],
            driver_version="590.48",
            driver_max_cuda="13.1",
            nvcc_version="12.8",
            torch_version="2.7.0+cu128",
            torch_cuda_tag="cu128",
            dev_shm_mib=8192,
        )
        codes_ok = {f.code for f in run_diagnostics(s_ok)}
        self.assertNotIn("CU022", codes_ok)
        self.assertNotIn("CU023", codes_ok)

    def test_v060_conda_venv_contamination(self) -> None:
        s_leak = CudaSnapshot(
            virtual_env="/tmp/proj/.venv",
            ld_library_path="/home/user/miniforge3/envs/ml/lib:/usr/local/cuda/lib64",
        )
        f_leak = [f for f in run_diagnostics(s_leak) if f.code == "CU024"]
        self.assertEqual(len(f_leak), 1)
        self.assertEqual(f_leak[0].severity, "ERROR")

        s_both = CudaSnapshot(
            conda_prefix="/home/user/miniforge3/envs/base",
            virtual_env="/tmp/proj/.venv",
        )
        f_both = [f for f in run_diagnostics(s_both) if f.code == "CU024"]
        self.assertEqual(len(f_both), 1)
        self.assertEqual(f_both[0].severity, "WARN")

        s_clean = CudaSnapshot(virtual_env="/tmp/proj/.venv", ld_library_path="/usr/local/cuda/lib64")
        self.assertNotIn("CU024", {f.code for f in run_diagnostics(s_clean)})


if __name__ == "__main__":
    unittest.main()
