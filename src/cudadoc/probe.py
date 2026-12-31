"""Read-only environment collector for NVIDIA driver, CUDA toolkits, PyTorch metadata, Docker, and WSL2."""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from cudadoc.models import CudaSnapshot, GpuDevice

CmdRunner = Callable[[list[str]], tuple[int, str]]


def default_run_cmd(cmd: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=4.0, check=False)
        out = proc.stdout if proc.stdout.strip() else proc.stderr
        return proc.returncode, out
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError):
        return 127, ""


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_read_text(path: Path) -> str:
    if not _safe_is_file(path):
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def parse_version_tuple(ver: str) -> tuple[int, int] | None:
    m = re.search(r"(\d+)\.(\d+)", ver or "")
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def parse_proc_nvidia_version(text: str) -> str:
    """Extract driver version string from `/proc/driver/nvidia/version`."""
    m = re.search(r"Kernel Module\s+(?:for\s+\S+\s+)?(\d+\.\d+(?:\.\d+)?)", text)
    if m:
        return m.group(1)
    m2 = re.search(r"NVRM version:.*?(\d{3}\.\d+(?:\.\d+)?)", text)
    return m2.group(1) if m2 else ""


def parse_nvidia_smi_header(text: str) -> tuple[str, str]:
    """Extract `(driver_version, max_cuda_version)` from `nvidia-smi` banner output."""
    drv = ""
    cuda = ""
    m_d = re.search(r"Driver Version:\s*([0-9.]+)", text)
    if m_d:
        drv = m_d.group(1)
    m_c = re.search(r"CUDA Version:\s*([0-9.]+)", text)
    if m_c:
        cuda = m_c.group(1)
    return drv, cuda


def parse_nvidia_smi_query(text: str) -> list[GpuDevice]:
    """Parse `nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader`."""
    gpus: list[GpuDevice] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or "," not in s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 3:
            continue
        mem_mib: int | None = None
        if len(parts) >= 4:
            m = re.search(r"(\d+)", parts[3])
            if m:
                mem_mib = int(m.group(1))
        mem_free: int | None = None
        if len(parts) >= 5:
            mf = re.search(r"(\d+)", parts[4])
            if mf:
                mem_free = int(mf.group(1))
        gpus.append(
            GpuDevice(
                name=parts[0],
                driver_version=parts[1],
                compute_cap=parts[2] if re.match(r"^\d+\.\d+$", parts[2]) else "",
                memory_mib=mem_mib,
                memory_free_mib=mem_free,
            )
        )
    return gpus


def parse_nvcc_version(text: str) -> str:
    """Parse `nvcc --version` output -> `'12.8'`."""
    m = re.search(r"release\s+(\d+\.\d+)", text, flags=re.IGNORECASE)
    return m.group(1) if m else ""


def parse_torch_cuda_tag(version_str: str) -> str:
    """Parse PyTorch PEP 440 version string (e.g. `2.7.0+cu128` -> `cu128`, `2.6.0+cpu` -> `cpu`)."""
    if not version_str:
        return ""
    if "+" in version_str:
        local = version_str.split("+", 1)[1].lower()
        for tok in local.split("."):
            if tok == "cpu" or tok.startswith(("cu", "rocm", "xpu")):
                return tok
    return ""


def parse_kernel_lockdown(text: str) -> str:
    for tok in text.strip().split():
        if tok.startswith("[") and tok.endswith("]"):
            return tok[1:-1].strip().lower()
    return ""


def parse_docker_daemon_nvidia(text: str) -> bool:
    """Return True if `/etc/docker/daemon.json` registers the `nvidia` container runtime."""
    if not text.strip():
        return False
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return False
    if not isinstance(data, dict):
        return False
    runtimes = data.get("runtimes")
    if isinstance(runtimes, dict) and "nvidia" in runtimes:
        return True
    if str(data.get("default-runtime", "")).lower() == "nvidia":
        return True
    return False


class SystemProbe:
    """100% read-only probe for NVIDIA/CUDA/PyTorch/Docker/WSL2 state (zero GPU init, zero network)."""

    def __init__(
        self,
        *,
        root_dir: Path | None = None,
        env: dict[str, str] | None = None,
        run_cmd: CmdRunner | None = None,
        torch_version_override: str | None = None,
        which_fn: Callable[[str], str | None] | None = None,
    ) -> None:
        self.root_dir = Path("/") if root_dir is None else root_dir
        self.env = dict(os.environ) if env is None else dict(env)
        self.run_cmd: CmdRunner = default_run_cmd if run_cmd is None else run_cmd
        self.torch_version_override = torch_version_override
        self.which_fn = shutil.which if which_fn is None else which_fn

    def _sys(self, abs_posix: str) -> Path:
        return self.root_dir / abs_posix.lstrip("/")

    def _read_os_release(self) -> tuple[str, str, str]:
        txt = _safe_read_text(self._sys("/etc/os-release"))
        data: dict[str, str] = {}
        for line in txt.splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                data[k.strip()] = v.strip().strip('"').strip("'")
        return (
            data.get("ID", "unknown").lower(),
            data.get("ID_LIKE", "").lower(),
            data.get("PRETTY_NAME", data.get("NAME", "Unknown Linux")),
        )

    def _detect_torch_version(self) -> str:
        if self.torch_version_override is not None:
            return self.torch_version_override
        if self.root_dir != Path("/"):
            return ""
        try:
            return importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            return ""

    def collect(self) -> CudaSnapshot:
        os_id, os_id_like, os_name = self._read_os_release()
        proc_ver = _safe_read_text(self._sys("/proc/version")).lower()
        is_wsl2 = ("microsoft" in proc_ver and "wsl2" in proc_ver) or bool(self.env.get("WSL_DISTRO_NAME"))
        session_type = self.env.get("XDG_SESSION_TYPE", "").strip().lower()
        if not session_type:
            if self.env.get("WAYLAND_DISPLAY"):
                session_type = "wayland"
            elif self.env.get("DISPLAY"):
                session_type = "x11"

        # 1. Kernel modules & /proc/driver/nvidia/version
        km_ver = parse_proc_nvidia_version(_safe_read_text(self._sys("/proc/driver/nvidia/version")))
        modules_txt = _safe_read_text(self._sys("/proc/modules"))
        loaded_mods: list[str] = []
        for ln in modules_txt.splitlines():
            mod = ln.split()[0] if ln.split() else ""
            if mod in {"nvidia", "nvidia_uvm", "nvidia_drm", "nvidia_modeset", "nouveau"}:
                loaded_mods.append(mod)
        modeset = _safe_read_text(self._sys("/sys/module/nvidia_drm/parameters/modeset")).strip()
        lockdown = parse_kernel_lockdown(_safe_read_text(self._sys("/sys/kernel/security/lockdown")))

        # 2. nvidia-smi banner + structured GPU query
        rc_smi, out_smi = self.run_cmd(["nvidia-smi"])
        smi_ok = rc_smi == 0
        smi_err = "" if smi_ok else (out_smi.strip().splitlines()[0] if out_smi.strip() else "")
        drv_ver, max_cuda = parse_nvidia_smi_header(out_smi) if smi_ok else ("", "")
        gpus: list[GpuDevice] = []
        if smi_ok:
            rc_q, out_q = self.run_cmd(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,compute_cap,memory.total,memory.free",
                    "--format=csv,noheader",
                ]
            )
            if rc_q != 0:
                rc_q, out_q = self.run_cmd(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,driver_version,compute_cap,memory.total",
                        "--format=csv,noheader",
                    ]
                )
            if rc_q == 0:
                gpus = parse_nvidia_smi_query(out_q)
                if not drv_ver and gpus:
                    drv_ver = gpus[0].driver_version

        # 3. CUDA toolkits & nvcc
        nvcc_path = self.which_fn("nvcc") or ""
        nvcc_ver = ""
        if nvcc_path or self.run_cmd is not default_run_cmd:
            rc_nv, out_nv = self.run_cmd(["nvcc", "--version"])
            if rc_nv == 0:
                nvcc_ver = parse_nvcc_version(out_nv)
                if not nvcc_path:
                    nvcc_path = "nvcc"

        usr_local = self._sys("/usr/local")
        cuda_dirs: list[str] = []
        if _safe_is_dir(usr_local):
            try:
                for p in sorted(usr_local.iterdir()):
                    if p.name.startswith("cuda-") and _safe_is_dir(p):
                        cuda_dirs.append(f"/usr/local/{p.name}")
            except OSError:
                pass
        cuda_link = self._sys("/usr/local/cuda")
        cuda_sym_target = ""
        try:
            if cuda_link.is_symlink():
                cuda_sym_target = str(cuda_link.readlink())
        except OSError:
            pass

        # 4. PyTorch & related GPU package metadata (instant, zero GPU init!)
        torch_ver = self._detect_torch_version()
        torch_tag = parse_torch_cuda_tag(torch_ver)
        ml_pkgs: list[str] = []
        if self.root_dir == Path("/"):
            for pkg_name in (
                "onnxruntime",
                "onnxruntime-gpu",
                "triton",
                "bitsandbytes",
                "flash-attn",
                "vllm",
                "nvidia-cublas-cu11",
                "nvidia-cublas-cu12",
                "nvidia-cudnn-cu11",
                "nvidia-cudnn-cu12",
                "nvidia-cuda-runtime-cu11",
                "nvidia-cuda-runtime-cu12",
            ):
                try:
                    importlib.metadata.version(pkg_name)
                    ml_pkgs.append(pkg_name)
                except importlib.metadata.PackageNotFoundError:
                    pass
        has_cc = bool(self.which_fn("gcc") or self.which_fn("clang") or self.which_fn("cc"))
        has_ninja = bool(self.which_fn("ninja"))

        # 5. Docker & nvidia-container-toolkit
        docker_inst = bool(self.which_fn("docker"))
        nctk_inst = bool(self.which_fn("nvidia-ctk") or self.which_fn("nvidia-container-runtime"))
        dj_path = self._sys("/etc/docker/daemon.json")
        dj_exists = _safe_is_file(dj_path)
        docker_nv_rt = parse_docker_daemon_nvidia(_safe_read_text(dj_path))

        # 6. /dev/nvidia* device access
        dev_dir = self._sys("/dev")
        dev_nv: list[str] = []
        dev_readable = True
        if _safe_is_dir(dev_dir):
            try:
                for p in sorted(dev_dir.iterdir()):
                    if not p.name.startswith("nvidia") or _safe_is_dir(p):
                        continue
                    dev_nv.append(f"/dev/{p.name}")
                    if self.root_dir == Path("/") and not os.access(p, os.R_OK | os.W_OK):
                        dev_readable = False
            except OSError:
                pass

        # 7. WSL2 libcuda.so shadowing check
        wsl_shadows: list[str] = []
        if is_wsl2:
            for cand in (
                "/usr/local/cuda/lib64/libcuda.so",
                "/usr/local/cuda/lib64/libcuda.so.1",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            ):
                if _safe_is_file(self._sys(cand)):
                    wsl_shadows.append(cand)

        # 8. ldconfig libcuda.so.1 presence
        ldconfig_libcuda: bool | None = None
        rc_ld, out_ld = self.run_cmd(["ldconfig", "-p"])
        if rc_ld == 0 and out_ld:
            ldconfig_libcuda = "libcuda.so.1" in out_ld

        # 9. /dev/shm capacity check (Docker default 64 MiB triggers PyTorch DataLoader Bus errors)
        dev_shm_mib: int | None = None
        shm_path = self._sys("/dev/shm")
        if self.root_dir == Path("/") and _safe_is_dir(shm_path):
            try:
                st = os.statvfs(shm_path)
                dev_shm_mib = int((st.f_frsize * st.f_blocks) // (1024 * 1024))
            except OSError:
                dev_shm_mib = None

        # 10. Open file descriptor soft/hard limit (ulimit -n 1024 crashes multi-worker DataLoader)
        nofile_soft: int | None = None
        nofile_hard: int | None = None
        if self.root_dir == Path("/"):
            try:
                import resource

                soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
                nofile_soft = int(soft)
                nofile_hard = int(hard)
            except (ImportError, OSError, ValueError):
                pass

        return CudaSnapshot(
            os_name=os_name,
            os_id=os_id,
            os_id_like=os_id_like,
            is_wsl2=is_wsl2,
            session_type=session_type,
            nvidia_smi_ok=smi_ok,
            nvidia_smi_error=smi_err,
            driver_version=drv_ver,
            driver_max_cuda=max_cuda,
            kernel_module_version=km_ver,
            gpus=gpus,
            loaded_modules=tuple(loaded_mods),
            nvidia_drm_modeset=modeset,
            kernel_lockdown_mode=lockdown,
            nvcc_path=nvcc_path,
            nvcc_version=nvcc_ver,
            cuda_install_dirs=tuple(cuda_dirs),
            cuda_symlink_target=cuda_sym_target,
            cuda_home=self.env.get("CUDA_HOME", "").strip() or self.env.get("CUDA_PATH", "").strip(),
            ld_library_path=self.env.get("LD_LIBRARY_PATH", "").strip(),
            cuda_visible_devices=self.env.get("CUDA_VISIBLE_DEVICES"),
            cuda_cache_disable=self.env.get("CUDA_CACHE_DISABLE", "").strip(),
            torch_version=torch_ver,
            torch_cuda_tag=torch_tag,
            installed_ml_packages=tuple(ml_pkgs),
            has_c_compiler=has_cc,
            docker_installed=docker_inst,
            nvidia_ctk_installed=nctk_inst,
            docker_has_nvidia_runtime=docker_nv_rt,
            docker_daemon_json_exists=dj_exists,
            dev_nvidia_paths=tuple(dev_nv),
            dev_nvidia_readable=dev_readable,
            wsl_shadow_libcuda_paths=tuple(wsl_shadows),
            ldconfig_has_libcuda=ldconfig_libcuda,
            dev_shm_mib=dev_shm_mib,
            conda_prefix=self.env.get("CONDA_PREFIX", "").strip(),
            virtual_env=self.env.get("VIRTUAL_ENV", "").strip(),
            pythonpath=self.env.get("PYTHONPATH", "").strip(),
            nofile_soft=nofile_soft,
            nofile_hard=nofile_hard,
            cuda_launch_blocking=self.env.get("CUDA_LAUNCH_BLOCKING", "").strip(),
            torch_use_cuda_dsa=self.env.get("TORCH_USE_CUDA_DSA", "").strip(),
            torch_cuda_arch_list=self.env.get("TORCH_CUDA_ARCH_LIST", "").strip(),
            has_ninja=has_ninja,
            pytorch_cuda_alloc_conf=self.env.get("PYTORCH_CUDA_ALLOC_CONF", "").strip(),
            pytorch_alloc_conf=self.env.get("PYTORCH_ALLOC_CONF", "").strip(),
            nccl_p2p_disable=self.env.get("NCCL_P2P_DISABLE", "").strip(),
            nccl_ib_disable=self.env.get("NCCL_IB_DISABLE", "").strip(),
            nccl_debug=self.env.get("NCCL_DEBUG", "").strip(),
        )
