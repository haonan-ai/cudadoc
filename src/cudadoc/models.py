"""Data models for cudadoc read-only NVIDIA/CUDA/PyTorch/Docker diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class GpuDevice:
    name: str
    driver_version: str = ""
    compute_cap: str = ""  # e.g. "12.0", "8.9", "8.6"
    memory_mib: int | None = None
    memory_free_mib: int | None = None

    @property
    def compute_cap_tuple(self) -> tuple[int, int] | None:
        if not self.compute_cap or "." not in self.compute_cap:
            return None
        a, b = self.compute_cap.split(".", 1)
        if a.isdigit() and b.isdigit():
            return int(a), int(b)
        return None

    @property
    def sm_tag(self) -> str:
        t = self.compute_cap_tuple
        return f"sm_{t[0]}{t[1]}" if t else ""


@dataclass
class CudaSnapshot:
    os_name: str = "Unknown Linux"
    os_id: str = "unknown"
    os_id_like: str = ""
    is_wsl2: bool = False
    session_type: str = ""  # wayland | x11 | ""
    nvidia_smi_ok: bool = False
    nvidia_smi_error: str = ""
    driver_version: str = ""
    driver_max_cuda: str = ""  # e.g. "13.2", "12.8"
    kernel_module_version: str = ""  # from /proc/driver/nvidia/version
    gpus: list[GpuDevice] = field(default_factory=list)
    loaded_modules: tuple[str, ...] = ()  # nvidia, nvidia_uvm, nvidia_drm, nouveau
    nvidia_drm_modeset: str = ""  # "Y" | "N" | ""
    kernel_lockdown_mode: str = ""  # none | integrity | confidentiality
    nvcc_path: str = ""
    nvcc_version: str = ""  # e.g. "12.8"
    cuda_install_dirs: tuple[str, ...] = ()  # e.g. ("/usr/local/cuda-12.4", "/usr/local/cuda-12.8")
    cuda_symlink_target: str = ""
    cuda_home: str = ""
    ld_library_path: str = ""
    cuda_visible_devices: str | None = None  # None means unset; "" means explicitly empty!
    cuda_cache_disable: str = ""
    torch_version: str = ""  # e.g. "2.7.0+cu128", "2.5.1+cpu", ""
    torch_cuda_tag: str = ""  # "cu128" | "cpu" | "rocm..." | ""
    installed_ml_packages: tuple[str, ...] = ()  # e.g. onnxruntime, onnxruntime-gpu, triton
    has_c_compiler: bool = True
    docker_installed: bool = False
    nvidia_ctk_installed: bool = False
    docker_has_nvidia_runtime: bool = False
    docker_daemon_json_exists: bool = False
    dev_nvidia_paths: tuple[str, ...] = ()
    dev_nvidia_readable: bool = True
    wsl_shadow_libcuda_paths: tuple[str, ...] = ()
    ldconfig_has_libcuda: bool | None = None
    dev_shm_mib: int | None = None
    conda_prefix: str = ""
    virtual_env: str = ""
    pythonpath: str = ""
    nofile_soft: int | None = None
    nofile_hard: int | None = None
    cuda_launch_blocking: str = ""
    torch_use_cuda_dsa: str = ""
    torch_cuda_arch_list: str = ""
    has_ninja: bool = True
    pytorch_cuda_alloc_conf: str = ""
    pytorch_alloc_conf: str = ""
    nccl_p2p_disable: str = ""
    nccl_ib_disable: str = ""
    nccl_debug: str = ""

    @property
    def pkg_manager(self) -> str:
        low = self.os_id.lower()
        like = set(self.os_id_like.lower().split())
        if low in {"arch", "cachyos", "endeavouros", "manjaro"} or (like & {"arch"}):
            return "pacman"
        if low in {"fedora", "rhel", "centos", "rocky", "almalinux"} or (like & {"fedora", "rhel"}):
            return "dnf"
        if low.startswith("opensuse") or "suse" in like:
            return "zypper"
        return "apt"

    @property
    def has_nvidia_hardware_or_driver(self) -> bool:
        return (
            bool(self.gpus)
            or bool(self.driver_version)
            or bool(self.kernel_module_version)
            or ("nvidia" in self.loaded_modules)
            or bool(self.dev_nvidia_paths)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "os_name": self.os_name,
            "pkg_manager": self.pkg_manager,
            "is_wsl2": self.is_wsl2,
            "session_type": self.session_type,
            "nvidia_smi_ok": self.nvidia_smi_ok,
            "nvidia_smi_error": self.nvidia_smi_error,
            "driver_version": self.driver_version,
            "driver_max_cuda": self.driver_max_cuda,
            "kernel_module_version": self.kernel_module_version,
            "gpus": [asdict(g) for g in self.gpus],
            "loaded_modules": list(self.loaded_modules),
            "nvidia_drm_modeset": self.nvidia_drm_modeset,
            "kernel_lockdown_mode": self.kernel_lockdown_mode,
            "nvcc_path": self.nvcc_path,
            "nvcc_version": self.nvcc_version,
            "cuda_install_dirs": list(self.cuda_install_dirs),
            "cuda_symlink_target": self.cuda_symlink_target,
            "cuda_home": self.cuda_home,
            "ld_library_path": self.ld_library_path,
            "cuda_visible_devices": self.cuda_visible_devices,
            "cuda_cache_disable": self.cuda_cache_disable,
            "torch_version": self.torch_version,
            "torch_cuda_tag": self.torch_cuda_tag,
            "installed_ml_packages": list(self.installed_ml_packages),
            "nofile_soft": self.nofile_soft,
            "nofile_hard": self.nofile_hard,
            "cuda_launch_blocking": self.cuda_launch_blocking,
            "torch_use_cuda_dsa": self.torch_use_cuda_dsa,
            "has_c_compiler": self.has_c_compiler,
            "docker_installed": self.docker_installed,
            "nvidia_ctk_installed": self.nvidia_ctk_installed,
            "docker_has_nvidia_runtime": self.docker_has_nvidia_runtime,
            "dev_nvidia_readable": self.dev_nvidia_readable,
            "wsl_shadow_libcuda_paths": list(self.wsl_shadow_libcuda_paths),
            "ldconfig_has_libcuda": self.ldconfig_has_libcuda,
            "dev_shm_mib": self.dev_shm_mib,
            "conda_prefix": self.conda_prefix,
            "virtual_env": self.virtual_env,
            "pythonpath": self.pythonpath,
        }


@dataclass(frozen=True)
class Finding:
    code: str  # CU000..CU020
    severity: str  # ERROR | WARN | INFO | OK
    title_en: str
    title_zh: str
    detail_en: str
    detail_zh: str
    suggestion_en: str = ""
    suggestion_zh: str = ""
    category: str = ""  # driver | toolkit | env | pytorch | docker | wsl2 | wayland | permissions

    def to_dict(self, lang: str = "en") -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "title": self.title_zh if lang == "zh" else self.title_en,
            "detail": self.detail_zh if lang == "zh" else self.detail_en,
            "suggestion": self.suggestion_zh if lang == "zh" else self.suggestion_en,
            "category": self.category,
        }
