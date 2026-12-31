"""23-rule zero-dependency NVIDIA/CUDA/PyTorch/Docker/WSL2 diagnostic engine + HTML/Markdown renderers."""

from __future__ import annotations

import html
import re
import shlex

from cudadoc import __version__
from cudadoc.i18n import pick
from cudadoc.models import CudaSnapshot, Finding
from cudadoc.probe import parse_version_tuple


def _cuda_tag_to_tuple(tag: str) -> tuple[int, int] | None:
    """Convert `cu128` -> `(12, 8)`, `cu118` -> `(11, 8)`, `cu130` -> `(13, 0)`."""
    m = re.match(r"^cu(\d{2})(\d)$", (tag or "").lower())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def recommend_pytorch_install(snapshot: CudaSnapshot) -> tuple[str, str, str]:
    """Return `(cuda_wheel_tag, uv_cmd, pip_cmd)` tailored to the host's driver & GPU compute capability."""
    max_cuda = parse_version_tuple(snapshot.driver_max_cuda)
    has_blackwell = any((g.compute_cap_tuple or (0, 0)) >= (12, 0) for g in snapshot.gpus)

    if has_blackwell:
        tag = "cu128"
    elif max_cuda is None:
        tag = "cu126"
    elif max_cuda >= (12, 8):
        tag = "cu128"
    elif max_cuda >= (12, 6):
        tag = "cu126"
    elif max_cuda >= (12, 4):
        tag = "cu124"
    elif max_cuda >= (12, 1):
        tag = "cu121"
    elif max_cuda >= (11, 8):
        tag = "cu118"
    else:
        tag = "cpu"

    if tag == "cpu":
        return (
            "cpu",
            "uv pip install torch torchvision torchaudio",
            "pip install torch torchvision torchaudio",
        )
    idx = f"https://download.pytorch.org/whl/{tag}"
    return (
        tag,
        f"uv pip install torch torchvision torchaudio --index-url {idx}",
        f"pip install torch torchvision torchaudio --index-url {idx}",
    )


def run_diagnostics(snapshot: CudaSnapshot) -> list[Finding]:
    """Evaluate all 23 read-only NVIDIA/CUDA/PyTorch/Docker/WSL2 rules."""
    findings: list[Finding] = []
    rec_tag, rec_uv, rec_pip = recommend_pytorch_install(snapshot)

    # CU001: NVML Driver/library version mismatch (apt/kernel updated NVIDIA without reboot)
    if (not snapshot.nvidia_smi_ok) and "version mismatch" in snapshot.nvidia_smi_error.lower():
        findings.append(
            Finding(
                code="CU001",
                severity="ERROR",
                title_en="NVIDIA Driver/library version mismatch (`nvidia-smi` failed after driver update without reboot)",
                title_zh="检测到 NVIDIA 驱动与用户态库版本不匹配（更新驱动后尚未重启）",
                detail_en=(
                    f"`nvidia-smi` reported: `{snapshot.nvidia_smi_error}`. The running kernel still holds the old "
                    "`nvidia.ko` module while userspace libraries were upgraded."
                ),
                detail_zh=(
                    f"`nvidia-smi` 报错：`{snapshot.nvidia_smi_error}`。内核中仍加载着旧版 `nvidia.ko`，而系统已升级新版用户态库，导致所有 CUDA/PyTorch 调用直接崩溃。"
                ),
                suggestion_en="Reboot the host cleanly (`sudo reboot`) so the new NVIDIA kernel module loads.",
                suggestion_zh="直接重启系统（`sudo reboot`）加载新版内核模块即可恢复。",
                category="driver",
            )
        )

    # CU002: Running kernel module version differs from userspace `nvidia-smi` driver version
    elif (
        snapshot.kernel_module_version
        and snapshot.driver_version
        and snapshot.kernel_module_version != snapshot.driver_version
    ):
        findings.append(
            Finding(
                code="CU002",
                severity="ERROR",
                title_en=(
                    f"Kernel module (`{snapshot.kernel_module_version}`) != userspace driver (`{snapshot.driver_version}`)"
                ),
                title_zh=(
                    f"内核驱动版本（`{snapshot.kernel_module_version}`）与 `nvidia-smi` 用户态版本（`{snapshot.driver_version}`）不一致"
                ),
                detail_en="Mismatched kernel and userspace NVIDIA versions break CUDA initialization (`cudaErrorInsufficientDriver` / NVML mismatch).",
                detail_zh="内核模块与用户态驱动版本不一致会导致 CUDA 初始化失败或随机报错。",
                suggestion_en="Reboot to load the updated kernel module, or reinstall matching NVIDIA driver packages.",
                suggestion_zh="重启系统加载对应内核模块，或重新对齐安装同一版本的 NVIDIA 驱动包。",
                category="driver",
            )
        )

    # CU003: `nouveau` open-source driver loaded instead of NVIDIA proprietary/open driver
    if "nouveau" in snapshot.loaded_modules and "nvidia" not in snapshot.loaded_modules:
        findings.append(
            Finding(
                code="CU003",
                severity="ERROR",
                title_en="Open-source `nouveau` kernel module is active instead of `nvidia` (CUDA unavailable)",
                title_zh="当前加载的是开源 `nouveau` 驱动而非 `nvidia` 驱动（CUDA 无法使用）",
                detail_en="CUDA requires the NVIDIA driver (`nvidia` / `nvidia-open`), not `nouveau`.",
                detail_zh="`nouveau` 不支持 CUDA；需要先屏蔽 `nouveau` 并安装 NVIDIA 官方驱动（或 `nvidia-open`）。",
                suggestion_en=(
                    "Install NVIDIA driver (`sudo ubuntu-drivers autoinstall` on Ubuntu, or `nvidia-open` on Arch/Fedora) "
                    "and ensure Secure Boot MOK is enrolled if enabled."
                ),
                suggestion_zh="请安装 NVIDIA 驱动（Ubuntu 可用 `sudo ubuntu-drivers autoinstall`），若开启了 Secure Boot 需同步注册 MOK 密钥。",
                category="driver",
            )
        )

    # CU004: Secure Boot Kernel Lockdown active while `nvidia-smi` failed
    if (
        (not snapshot.nvidia_smi_ok)
        and snapshot.kernel_lockdown_mode in {"integrity", "confidentiality"}
        and "nvidia" not in snapshot.loaded_modules
    ):
        findings.append(
            Finding(
                code="CU004",
                severity="WARN",
                title_en=f"Secure Boot Kernel Lockdown (`{snapshot.kernel_lockdown_mode}`) may be blocking unsigned `nvidia.ko`",
                title_zh=f"检测到 Secure Boot Kernel Lockdown（`{snapshot.kernel_lockdown_mode}`），可能拦截了未签名的 NVIDIA 内核模块",
                detail_en="Under Secure Boot Lockdown, unsigned DKMS `nvidia` modules fail to load silently (`modprobe: Key was rejected by service`).",
                detail_zh="Secure Boot 开启时，未签名或未完成 MOK 注册的 DKMS `nvidia` 驱动会被内核直接拒绝加载。",
                suggestion_en="Check `mokutil --sb-state` and enroll the DKMS MOK key, or install distro-signed `linux-modules-nvidia-*` packages.",
                suggestion_zh="运行 `mokutil --sb-state` 检查并注册 MOK 密钥，或安装发行版官方预签名驱动包。",
                category="driver",
            )
        )

    # CU005: `nvidia` loaded but `nvidia_uvm` missing (CUDA unified memory init fails)
    if (
        not snapshot.is_wsl2
        and "nvidia" in snapshot.loaded_modules
        and "nvidia_uvm" not in snapshot.loaded_modules
        and not any(p.endswith("/nvidia-uvm") for p in snapshot.dev_nvidia_paths)
    ):
        findings.append(
            Finding(
                code="CU005",
                severity="WARN",
                title_en="`nvidia_uvm` kernel module / `/dev/nvidia-uvm` is not loaded (CUDA unified memory may fail)",
                title_zh="未检测到 `nvidia_uvm` 内核模块或 `/dev/nvidia-uvm`（首次 CUDA/PyTorch 调用可能报初始化失败）",
                detail_en=(
                    "When `/dev/nvidia-uvm` is absent (common in headless servers or containers without `nvidia-modprobe`), "
                    "`torch.cuda.is_available()` fails with `Error 804` / `cudaErrorUnknown`."
                ),
                detail_zh=(
                    "无图形界面的服务器或容器环境中若未触发 `nvidia-modprobe`，缺少 `/dev/nvidia-uvm` 会导致 PyTorch 报 `cudaErrorUnknown`。"
                ),
                suggestion_en="Run `sudo nvidia-modprobe -u -c=0` (or `sudo modprobe nvidia_uvm`).",
                suggestion_zh="运行 `sudo nvidia-modprobe -u -c=0`（或 `sudo modprobe nvidia_uvm`）即可创建设备节点。",
                category="driver",
            )
        )

    # CU006: `CUDA_VISIBLE_DEVICES` explicitly set to empty string or `-1` (silently hides all GPUs!)
    if snapshot.cuda_visible_devices is not None:
        raw_cvd = snapshot.cuda_visible_devices.strip()
        if raw_cvd in {"", "-1", "none", "NoDevFiles"}:
            findings.append(
                Finding(
                    code="CU006",
                    severity="ERROR",
                    title_en=f"`CUDA_VISIBLE_DEVICES={snapshot.cuda_visible_devices!r}` is hiding all GPUs from CUDA/PyTorch!",
                    title_zh=f"环境变量 `CUDA_VISIBLE_DEVICES={snapshot.cuda_visible_devices!r}` 正在屏蔽所有 GPU！",
                    detail_en=(
                        "An empty or `-1` `CUDA_VISIBLE_DEVICES` forces `torch.cuda.is_available()` to return `False` even "
                        "when `nvidia-smi` looks completely healthy."
                    ),
                    detail_zh=(
                        "当 `CUDA_VISIBLE_DEVICES` 被设为空字符串或 `-1` 时，即使 `nvidia-smi` 完全正常，PyTorch/JAX 也会直接判定无可用 GPU。"
                    ),
                    suggestion_en="Run `unset CUDA_VISIBLE_DEVICES` in your shell and check `~/.bashrc` / `.env` / launch scripts.",
                    suggestion_zh="立即执行 `unset CUDA_VISIBLE_DEVICES`，并排查 `~/.bashrc`、`.env` 或启动脚本。",
                    category="env",
                )
            )
        elif snapshot.gpus and all(tok.strip().isdigit() for tok in raw_cvd.split(",") if tok.strip()):
            idxs = [int(tok.strip()) for tok in raw_cvd.split(",") if tok.strip()]
            oob = [i for i in idxs if i >= len(snapshot.gpus)]
            if oob:
                findings.append(
                    Finding(
                        code="CU006",
                        severity="ERROR",
                        title_en=f"`CUDA_VISIBLE_DEVICES={raw_cvd}` references out-of-range GPU index {oob} (host has {len(snapshot.gpus)})",
                        title_zh=f"`CUDA_VISIBLE_DEVICES={raw_cvd}` 指定了越界显卡编号 {oob}（本机仅 {len(snapshot.gpus)} 张卡）",
                        detail_en="Out-of-range GPU indices cause immediate `RuntimeError: CUDA error: invalid device ordinal`.",
                        detail_zh="越界显卡编号会直接触发 `CUDA error: invalid device ordinal`。",
                        suggestion_en=f"Use valid index(es) `0..{len(snapshot.gpus) - 1}` or `unset CUDA_VISIBLE_DEVICES`.",
                        suggestion_zh=f"请改为有效编号 `0..{len(snapshot.gpus) - 1}`，或直接 `unset CUDA_VISIBLE_DEVICES`。",
                        category="env",
                    )
                )

    # CU007: CPU-only PyTorch wheel installed on an NVIDIA GPU host!
    if snapshot.has_nvidia_hardware_or_driver and snapshot.torch_cuda_tag == "cpu":
        findings.append(
            Finding(
                code="CU007",
                severity="ERROR",
                title_en=f"CPU-only PyTorch wheel installed (`torch=={snapshot.torch_version}`) on an NVIDIA GPU host",
                title_zh=f"当前环境装的是纯 CPU 版 PyTorch（`torch=={snapshot.torch_version}`），因此 `torch.cuda.is_available()` 恒为 False",
                detail_en=(
                    "Default PyPI or `--index-url .../whl/cpu` installed a CPU-only build of PyTorch. "
                    "No driver tweak can enable CUDA on a `+cpu` wheel."
                ),
                detail_zh=(
                    "当前 Python 环境安装的是 `+cpu` 构建的 PyTorch，无论驱动多新都无法调用 CUDA。"
                ),
                suggestion_en=f"Reinstall CUDA wheel (`{rec_tag}`): `{rec_uv}` (or `{rec_pip}`).",
                suggestion_zh=f"重装匹配本机驱动的 CUDA 版 PyTorch（`{rec_tag}`）：`{rec_uv}`（或 `{rec_pip}`）。",
                category="pytorch",
            )
        )

    # CU008: PyTorch CUDA wheel version exceeds host driver max CUDA version!
    torch_cuda_ver = _cuda_tag_to_tuple(snapshot.torch_cuda_tag)
    drv_cuda_ver = parse_version_tuple(snapshot.driver_max_cuda)
    if torch_cuda_ver and drv_cuda_ver and torch_cuda_ver > drv_cuda_ver:
        findings.append(
            Finding(
                code="CU008",
                severity="ERROR",
                title_en=(
                    f"PyTorch CUDA runtime (`{snapshot.torch_cuda_tag}`) is NEWER than host driver max CUDA (`{snapshot.driver_max_cuda}`)"
                ),
                title_zh=(
                    f"PyTorch 编译所用的 CUDA（`{snapshot.torch_cuda_tag}`）高于本机驱动上限（CUDA `{snapshot.driver_max_cuda}`）"
                ),
                detail_en=(
                    "PyTorch wheels bundle their own CUDA runtime, but the host NVIDIA kernel driver must support at least that CUDA version "
                    "or `torch.cuda.is_available()` fails with `The NVIDIA driver on your system is too old`."
                ),
                detail_zh=(
                    "虽然 PyTorch wheel 自带 CUDA runtime，但宿主机驱动支持的最高 CUDA 版本必须不低于 PyTorch 的 `+cuXXX` 版本，否则直接报驱动过旧。"
                ),
                suggestion_en=f"Upgrade your NVIDIA driver, OR install compatible `{rec_tag}` wheels: `{rec_uv}`.",
                suggestion_zh=f"升级 NVIDIA 驱动，或改装兼容当前驱动的 `{rec_tag}` 版本：`{rec_uv}`。",
                category="pytorch",
            )
        )

    # CU009: Blackwell (`sm_120`, RTX 50-series) GPU running pre-cu128 PyTorch wheel (`no kernel image` trap!)
    blackwell_gpus = [g for g in snapshot.gpus if (g.compute_cap_tuple or (0, 0)) >= (12, 0)]
    if blackwell_gpus and torch_cuda_ver and torch_cuda_ver < (12, 8):
        names = ", ".join(f"{g.name} ({g.sm_tag})" for g in blackwell_gpus[:2])
        findings.append(
            Finding(
                code="CU009",
                severity="ERROR",
                title_en=(
                    f"Blackwell GPU ({names}) detected with older PyTorch `{snapshot.torch_cuda_tag}` (`no kernel image` risk)"
                ),
                title_zh=(
                    f"检测到 Blackwell 架构显卡（{names}），但 PyTorch 仍是旧版 `{snapshot.torch_cuda_tag}`（极易报 `no kernel image`）"
                ),
                detail_en=(
                    "NVIDIA Blackwell (`sm_120`, RTX 50-series) requires CUDA 12.8+ (`+cu128` / PyTorch 2.7+) kernels; "
                    "`cu121`/`cu124`/`cu126` wheels lack `sm_120` cubins and crash with `CUDA error: no kernel image is available for execution`."
                ),
                detail_zh=(
                    "Blackwell（`sm_120` / RTX 50 系）需要 CUDA 12.8+（`+cu128` / PyTorch 2.7+）算子支持；旧版 `cu124`/`cu126` wheel 会直接报 `no kernel image is available`。"
                ),
                suggestion_en=f"Upgrade PyTorch to CUDA 12.8+: `{rec_uv}`.",
                suggestion_zh=f"升级至 CUDA 12.8+ 版 PyTorch：`{rec_uv}`。",
                category="pytorch",
            )
        )

    # CU010: `nvcc` CUDA toolkit version is newer than host driver max CUDA version
    nvcc_ver_t = parse_version_tuple(snapshot.nvcc_version)
    if nvcc_ver_t and drv_cuda_ver and nvcc_ver_t > drv_cuda_ver:
        findings.append(
            Finding(
                code="CU010",
                severity="WARN",
                title_en=f"`nvcc` toolkit (`{snapshot.nvcc_version}`) is newer than host driver max CUDA (`{snapshot.driver_max_cuda}`)",
                title_zh=f"本机 `nvcc` 工具包（CUDA `{snapshot.nvcc_version}`）高于驱动上限（CUDA `{snapshot.driver_max_cuda}`）",
                detail_en="Custom CUDA extensions (`flash-attn`, `triton`, C++/CUDA builds) compiled with this `nvcc` may fail at runtime with `cudaErrorInsufficientDriver`.",
                detail_zh="用此 `nvcc` 编译的自定义 CUDA 扩展（如 `flash-attn`/自定义算子）在运行时会因驱动版本不足而报错。",
                suggestion_en="Upgrade your NVIDIA driver or point `CUDA_HOME` / `PATH` to an older toolkit in `/usr/local/cuda-*`.",
                suggestion_zh="请升级 NVIDIA 驱动，或将 `CUDA_HOME` 与 `PATH` 切换到 `/usr/local/cuda-*` 中不高于驱动上限的版本。",
                category="toolkit",
            )
        )

    # CU011: Multiple `/usr/local/cuda-*` installations + `CUDA_HOME` / `nvcc` / `LD_LIBRARY_PATH` split-brain
    if len(snapshot.cuda_install_dirs) >= 2:
        ld_cuda_vers = set(re.findall(r"cuda-(\d+\.\d+)", snapshot.ld_library_path))
        home_cuda_vers = set(re.findall(r"cuda-(\d+\.\d+)", snapshot.cuda_home))
        nvcc_set = {snapshot.nvcc_version} if snapshot.nvcc_version else set()
        all_active = ld_cuda_vers | home_cuda_vers | nvcc_set
        if len(all_active) >= 2:
            findings.append(
                Finding(
                    code="CU011",
                    severity="WARN",
                    title_en=f"Multi-CUDA toolkit version split-brain detected across `nvcc`/`CUDA_HOME`/`LD_LIBRARY_PATH`: {sorted(all_active)}",
                    title_zh=f"检测到多版本 CUDA 环境变量打架（`nvcc`/`CUDA_HOME`/`LD_LIBRARY_PATH` 指向不同版本：{sorted(all_active)}）",
                    detail_en=(
                        f"Installed toolkits: {', '.join(snapshot.cuda_install_dirs)}. Mixing headers from one CUDA version "
                        "with shared libraries (`libcudart.so`/`libcublas.so`) from another causes cryptic `undefined symbol` crashes."
                    ),
                    detail_zh=(
                        f"系统安装了多个 CUDA：{', '.join(snapshot.cuda_install_dirs)}。头文件与 `LD_LIBRARY_PATH` 混用不同版本极易触发 `undefined symbol` 崩溃。"
                    ),
                    suggestion_en="Align `CUDA_HOME`, `PATH`, and `LD_LIBRARY_PATH` to a single `/usr/local/cuda-X.Y` version (or `/usr/local/cuda`).",
                    suggestion_zh="请将 `CUDA_HOME`、`PATH`、`LD_LIBRARY_PATH` 统一指向同一个 `/usr/local/cuda-X.Y`（或 `/usr/local/cuda`）。",
                    category="toolkit",
                )
            )

    # CU012: `CUDA_HOME` points to a nonexistent directory
    if snapshot.cuda_home and not snapshot.cuda_home.startswith("$") and snapshot.cuda_install_dirs:
        if (
            snapshot.cuda_home != "/usr/local/cuda"
            and snapshot.cuda_home not in snapshot.cuda_install_dirs
            and snapshot.cuda_home.startswith("/usr/local/cuda-")
        ):
            findings.append(
                Finding(
                    code="CU012",
                    severity="WARN",
                    title_en=f"`CUDA_HOME={snapshot.cuda_home}` does not match any installed `/usr/local/cuda-*` directory",
                    title_zh=f"`CUDA_HOME={snapshot.cuda_home}` 指向的目录不存在（与已安装的 `/usr/local/cuda-*` 不匹配）",
                    detail_en=f"Available toolkits: {', '.join(snapshot.cuda_install_dirs)}. Build scripts (`pip install --no-build-isolation`) will fail looking for `nvcc`.",
                    detail_zh=f"当前已安装目录：{', '.join(snapshot.cuda_install_dirs)}。失效的 `CUDA_HOME` 会导致源码编译扩展直接失败。",
                    suggestion_en=f"Update `CUDA_HOME` to `{snapshot.cuda_install_dirs[-1]}`.",
                    suggestion_zh=f"请将 `CUDA_HOME` 更新为 `{snapshot.cuda_install_dirs[-1]}`。",
                    category="env",
                )
            )

    # CU013: Docker installed on NVIDIA host without `nvidia-container-toolkit` or `nvidia` runtime registered
    if snapshot.docker_installed and snapshot.has_nvidia_hardware_or_driver and (
        not snapshot.nvidia_ctk_installed or not snapshot.docker_has_nvidia_runtime
    ):
        missing = (
            "`nvidia-container-toolkit` is not installed"
            if not snapshot.nvidia_ctk_installed
            else "`/etc/docker/daemon.json` has no `nvidia` runtime configured"
        )
        missing_zh = (
            "未安装 `nvidia-container-toolkit`"
            if not snapshot.nvidia_ctk_installed
            else "`/etc/docker/daemon.json` 尚未注册 `nvidia` 运行时"
        )
        findings.append(
            Finding(
                code="CU013",
                severity="INFO",
                title_en=f"Docker GPU passthrough (`--gpus all`) not ready: {missing}",
                title_zh=f"Docker GPU 透传（`--gpus all`）未就绪：{missing_zh}",
                detail_en="Running `docker run --gpus all ...` fails with `could not select device driver \"nvidia\"` until `nvidia-container-toolkit` configures Docker.",
                detail_zh="未配置前运行 `docker run --gpus all` 会直接报错 `could not select device driver \"nvidia\"`。",
                suggestion_en="Install `nvidia-container-toolkit`, then run `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.",
                suggestion_zh="安装 `nvidia-container-toolkit` 后运行 `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`。",
                category="docker",
            )
        )

    # CU014: WSL2 `libcuda.so` shadowing trap!
    if snapshot.is_wsl2 and snapshot.wsl_shadow_libcuda_paths:
        paths = ", ".join(snapshot.wsl_shadow_libcuda_paths)
        findings.append(
            Finding(
                code="CU014",
                severity="ERROR",
                title_en=f"WSL2 Linux-native `libcuda.so` shadowing detected ({paths})",
                title_zh=f"WSL2 检测到 Linux 原生 `libcuda.so` 覆盖污染（{paths}）",
                detail_en=(
                    "Inside WSL2, `libcuda.so` MUST come strictly from Windows via `/usr/lib/wsl/lib`. Installing a Linux "
                    "`nvidia-driver` or `cuda` meta-package inside WSL2 overwrites/shadows `libcuda.so` and breaks GPU access!"
                ),
                detail_zh=(
                    "WSL2 绝不能安装 Linux 版 NVIDIA 驱动；CUDA 驱动库必须由 Windows 透传自 `/usr/lib/wsl/lib`。本地残留的 `libcuda.so` 会导致所有 GPU 调用失败。"
                ),
                suggestion_en="Purge Linux `nvidia-driver-*` packages inside WSL2 and install ONLY `cuda-toolkit-*` (never the `cuda` metapackage).",
                suggestion_zh="在 WSL2 内卸载所有 Linux `nvidia-driver-*` 包，仅安装 `cuda-toolkit-*`（切勿装带驱动的 `cuda` 元包）。",
                category="wsl2",
            )
        )

    # CU015: `/dev/nvidia*` permission denied for current user
    if snapshot.dev_nvidia_paths and not snapshot.dev_nvidia_readable:
        findings.append(
            Finding(
                code="CU015",
                severity="ERROR",
                title_en="Current user lacks read/write permission on `/dev/nvidia*` device nodes",
                title_zh="当前用户对 `/dev/nvidia*` 显卡设备节点缺少读写权限",
                detail_en="Without rw access to `/dev/nvidia0` and `/dev/nvidiactl`, non-root CUDA processes fail immediately.",
                detail_zh="无权访问 `/dev/nvidia0` / `/dev/nvidiactl` 会导致普通用户无法调用 GPU。",
                suggestion_en="Add your user to the `video` and `render` groups (`sudo usermod -aG video,render $USER`) and re-login.",
                suggestion_zh="将当前用户加入 `video` 和 `render` 组（`sudo usermod -aG video,render $USER`）并重新登录。",
                category="permissions",
            )
        )

    # CU016: Wayland desktop with NVIDIA driver but `nvidia-drm.modeset=0` (`N`)
    if (
        snapshot.session_type == "wayland"
        and "nvidia_drm" in snapshot.loaded_modules
        and snapshot.nvidia_drm_modeset.upper() == "N"
    ):
        findings.append(
            Finding(
                code="CU016",
                severity="WARN",
                title_en="Wayland session running NVIDIA with `nvidia-drm.modeset=N` (causes flickering, XWayland stalls & broken DMA-BUF)",
                title_zh="Wayland 会话下 NVIDIA 未开启 `nvidia-drm.modeset=1`（易引发画面撕裂、闪烁或黑屏）",
                detail_en="Modern GNOME/KDE/Hyprland Wayland compositors require DRM KMS (`modeset=1`) for explicit sync and smooth rendering.",
                detail_zh="现代 Wayland 合成器依赖 `nvidia_drm.modeset=1` 开启显式同步与正常硬件加速。",
                suggestion_en="Add `nvidia-drm.modeset=1` to `GRUB_CMDLINE_LINUX_DEFAULT` (or `/etc/modprobe.d/nvidia.conf`) and regenerate initramfs.",
                suggestion_zh="在内核启动参数或 `/etc/modprobe.d/nvidia.conf` 中开启 `nvidia-drm.modeset=1` 并更新 initramfs。",
                category="wayland",
            )
        )

    # CU017: `CUDA_CACHE_DISABLE=1` active (severely slows PTX JIT compilation on every launch)
    if snapshot.cuda_cache_disable == "1":
        findings.append(
            Finding(
                code="CU017",
                severity="INFO",
                title_en="`CUDA_CACHE_DISABLE=1` is set in environment (PTX JIT compilation repeats on every launch)",
                title_zh="检测到环境变量 `CUDA_CACHE_DISABLE=1`（每次启动都将重复执行耗时的 PTX JIT 编译）",
                detail_en="Disabling the NVIDIA ComputeCache can add 10–60 seconds of cold startup latency to PyTorch/CUDA apps.",
                detail_zh="关闭 ComputeCache 会导致每次运行 CUDA/PyTorch 程序都重新编译 PTX，冷启动极慢。",
                suggestion_en="Unset `CUDA_CACHE_DISABLE` unless specifically debugging driver JIT cache corruption.",
                suggestion_zh="除非正在排查缓存损坏，否则建议取消 `CUDA_CACHE_DISABLE`。",
                category="env",
            )
        )

    # CU018: `libcuda.so.1` missing from `ldconfig -p` on a host with NVIDIA driver
    if snapshot.has_nvidia_hardware_or_driver and snapshot.ldconfig_has_libcuda is False:
        findings.append(
            Finding(
                code="CU018",
                severity="WARN",
                title_en="`libcuda.so.1` not found in `ldconfig -p` dynamic linker cache",
                title_zh="系统动态链接缓存 `ldconfig -p` 中未找到 `libcuda.so.1`",
                detail_en="Apps linking or `dlopen`-ing `libcuda.so.1` (PyTorch, Triton, llama.cpp, vLLM) fail with `libcuda.so.1: cannot open shared object file`.",
                detail_zh="依赖 `libcuda.so.1` 的程序（PyTorch/Triton/llama.cpp/vLLM）将报找不到动态库。",
                suggestion_en="Run `sudo ldconfig` (on WSL2, ensure `/usr/lib/wsl/lib` is in `/etc/ld.so.conf.d/`).",
                suggestion_zh="运行 `sudo ldconfig` 刷新链接缓存（WSL2 请确认 `/usr/lib/wsl/lib` 已加入 `/etc/ld.so.conf.d/`）。",
                category="driver",
            )
        )

    # CU019: `onnxruntime` (CPU) + `onnxruntime-gpu` collision OR `triton` missing C compiler
    pkgs = set(snapshot.installed_ml_packages)
    if "onnxruntime" in pkgs and "onnxruntime-gpu" in pkgs:
        findings.append(
            Finding(
                code="CU019",
                severity="ERROR",
                title_en="Both `onnxruntime` (CPU) and `onnxruntime-gpu` are installed in the same Python environment",
                title_zh="同一 Python 环境同时安装了 `onnxruntime`（CPU 版）和 `onnxruntime-gpu`（静默退回 CPU 陷阱）",
                detail_en=(
                    "Both packages share the `onnxruntime` module namespace; installing CPU `onnxruntime` overwrites "
                    "`onnxruntime-gpu` binaries and silently disables `CUDAExecutionProvider`."
                ),
                detail_zh=(
                    "两个包共用 `onnxruntime` 命名空间，混装会互相覆盖二进制导致 `CUDAExecutionProvider` 静默失效退回纯 CPU。"
                ),
                suggestion_en="Uninstall both and reinstall GPU only: `pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu`.",
                suggestion_zh="先同时卸载再仅装 GPU 版：`pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu`。",
                category="pytorch",
            )
        )
    elif "triton" in pkgs and not snapshot.has_c_compiler:
        findings.append(
            Finding(
                code="CU019",
                severity="WARN",
                title_en="`triton` is installed, but no C compiler (`gcc`/`clang`) was found on `PATH`",
                title_zh="已安装 `triton`，但系统未检测到 C 编译器（`gcc`/`clang`），`torch.compile` 将在 JIT 阶段崩溃",
                detail_en="Triton / `torch.compile` compiles C driver shims at runtime and fails with `RuntimeError: Failed to find C compiler` when `gcc`/`clang` is missing.",
                detail_zh="Triton 与 `torch.compile` 需要在运行时编译 C 桥接代码，缺少 `gcc`/`clang` 会直接报错中断。",
                suggestion_en="Install `build-essential` (`sudo apt install build-essential` on Ubuntu/Debian).",
                suggestion_zh="请安装基础编译工具链（Ubuntu/Debian 运行 `sudo apt install build-essential`）。",
                category="toolkit",
            )
        )

    # CU020: Critically low free VRAM (< 512 MiB) on an active GPU
    tight_gpus = [
        g
        for g in snapshot.gpus
        if g.memory_free_mib is not None and g.memory_mib is not None and g.memory_mib >= 2048 and g.memory_free_mib < 512
    ]
    if tight_gpus:
        desc = ", ".join(f"{g.name} ({g.memory_free_mib}/{g.memory_mib} MiB free)" for g in tight_gpus[:2])
        findings.append(
            Finding(
                code="CU020",
                severity="WARN",
                title_en=f"Critically low free GPU VRAM (< 512 MiB): {desc}",
                title_zh=f"检测到显卡可用显存严重不足（< 512 MiB）：{desc}",
                detail_en="Another process or zombie CUDA context is occupying nearly all VRAM, which will cause immediate `torch.OutOfMemoryError`.",
                detail_zh="当前有其他进程或残留僵尸 CUDA 上下文占满了显存，新启动模型会立刻触发 `OutOfMemoryError`。",
                suggestion_en="Run `nvidia-smi` to inspect active compute processes before launching new workloads.",
                suggestion_zh="请先运行 `nvidia-smi` 检查占用显存的进程并清理残留任务。",
                category="driver",
            )
        )

    # CU021: Mixed NVIDIA CUDA 11 & CUDA 12 pip wheel libraries in the same Python environment
    cu11_pkgs = sorted(p for p in pkgs if p.startswith("nvidia-") and p.endswith("-cu11"))
    cu12_pkgs = sorted(p for p in pkgs if p.startswith("nvidia-") and p.endswith("-cu12"))
    if cu11_pkgs and cu12_pkgs:
        findings.append(
            Finding(
                code="CU021",
                severity="ERROR",
                title_en=f"Mixed CUDA 11 & CUDA 12 NVIDIA wheels in the same venv ({cu11_pkgs[0]} vs {cu12_pkgs[0]})",
                title_zh=f"同一 Python 环境混装了 CUDA 11 与 CUDA 12 的 `nvidia-*` 轮子（{cu11_pkgs[0]} 与 {cu12_pkgs[0]}）",
                detail_en=(
                    f"Detected both cu11 ({', '.join(cu11_pkgs)}) and cu12 ({', '.join(cu12_pkgs)}) packages. "
                    "Mixed cuBLAS/cuDNN wheels cause segfaults and `libcudnn_ops_infer.so` ABI crashes."
                ),
                detail_zh=(
                    f"同时存在 cu11（{', '.join(cu11_pkgs)}）与 cu12（{', '.join(cu12_pkgs)}）轮子，极易引发 cuBLAS/cuDNN ABI 段错误崩溃。"
                ),
                suggestion_en="Recreate a clean venv/uv env and install packages from a single PyTorch/CUDA index.",
                suggestion_zh="建议重建洁净虚拟环境，仅从同一 CUDA 版本的索引源安装依赖。",
                category="pytorch",
            )
        )

    # CU022: `nvcc` toolkit major.minor differs from installed PyTorch CUDA wheel (breaks CUDA C++ extension builds)
    torch_cu_ver = _cuda_tag_to_tuple(snapshot.torch_cuda_tag)
    nvcc_cu_ver = parse_version_tuple(snapshot.nvcc_version)
    if torch_cu_ver and nvcc_cu_ver and torch_cu_ver != nvcc_cu_ver:
        sev = "WARN" if torch_cu_ver[0] == nvcc_cu_ver[0] else "ERROR"
        findings.append(
            Finding(
                code="CU022",
                severity=sev,
                title_en=(
                    f"`nvcc` ({snapshot.nvcc_version}) != PyTorch wheel CUDA ({torch_cu_ver[0]}.{torch_cu_ver[1]}) "
                    "— compiling CUDA extensions (`flash-attn`/`vllm`) will fail"
                ),
                title_zh=(
                    f"`nvcc`（CUDA {snapshot.nvcc_version}）与 PyTorch 编译版本（CUDA {torch_cu_ver[0]}.{torch_cu_ver[1]}）不一致"
                    "——编译 CUDA 扩展（如 `flash-attn`/`vllm`）会报版本不匹配"
                ),
                detail_en=(
                    "PyTorch's `cpp_extension` enforces matching CUDA major (and often minor) versions between `nvcc` and `torch.version.cuda`. "
                    "Runtime inference usually works, but `pip install --no-build-isolation` for CUDA extensions aborts immediately."
                ),
                detail_zh=(
                    "纯推理通常不受影响，但安装或编译自定义 CUDA C++ 扩展时 PyTorch `cpp_extension` 会直接因 CUDA 版本不一致而报错退出。"
                ),
                suggestion_en="Point `CUDA_HOME` via `eval \"$(cudadoc env --cuda /usr/local/cuda-X.Y)\"` or reinstall PyTorch matching your `nvcc`.",
                suggestion_zh="用 `eval \"$(cudadoc env --cuda /usr/local/cuda-X.Y)\"` 对齐 `nvcc`，或重装与本机 `nvcc` 一致的 PyTorch 轮子。",
                category="toolkit",
            )
        )

    # CU023: Tiny `/dev/shm` (< 256 MiB, classic Docker default 64 MiB) causes PyTorch DataLoader Bus errors
    if snapshot.dev_shm_mib is not None and snapshot.dev_shm_mib < 256:
        findings.append(
            Finding(
                code="CU023",
                severity="WARN",
                title_en=f"Critically small `/dev/shm` ({snapshot.dev_shm_mib} MiB < 256 MiB) — multi-worker PyTorch DataLoader / NCCL will crash with Bus error",
                title_zh=f"`/dev/shm` 共享内存过小（仅 {snapshot.dev_shm_mib} MiB < 256 MiB）——PyTorch DataLoader 多进程或 NCCL 易触发 `SIGBUS` 崩溃",
                detail_en=(
                    "Docker containers default to a 64 MiB `/dev/shm` tmpfs. Multi-worker PyTorch `DataLoader(num_workers>0)` "
                    "and shared-memory IPC exhaust 64 MiB immediately with `ERROR: Unexpected bus error encountered in worker`."
                ),
                detail_zh=(
                    "Docker 容器默认仅分配 64 MiB `/dev/shm`，开启多进程 DataLoader 或跨进程张量共享时会瞬间触发 `Bus error (SIGBUS)`。"
                ),
                suggestion_en="Restart the container with `--shm-size=8g` (or `--ipc=host`), or set `DataLoader(num_workers=0)` as a temporary workaround.",
                suggestion_zh="启动容器时增加 `--shm-size=8g`（或 `--ipc=host`），或临时将 `DataLoader` 的 `num_workers` 设为 `0`。",
                category="docker",
            )
        )

    # CU024: Hybrid Conda + `.venv` environment leak (inherited PYTHONPATH / LD_LIBRARY_PATH / CONDA_PREFIX)
    conda_tokens = ("conda", "miniforge", "miniconda", "anaconda", "mambaforge")
    leaked_vars: list[str] = []
    if snapshot.virtual_env:
        venv_norm = snapshot.virtual_env.rstrip("/")
        for var_name, raw_val in (("PYTHONPATH", snapshot.pythonpath), ("LD_LIBRARY_PATH", snapshot.ld_library_path)):
            if not raw_val:
                continue
            for seg in raw_val.split(":"):
                s = seg.strip()
                if not s:
                    continue
                low = s.lower()
                if any(tok in low for tok in conda_tokens) and not s.startswith(venv_norm):
                    leaked_vars.append(f"{var_name}={s}")
                    break
    if leaked_vars or (snapshot.conda_prefix and snapshot.virtual_env):
        sev = "ERROR" if leaked_vars else "WARN"
        detail_bits = (
            f"Leaked Conda path(s) while `VIRTUAL_ENV={snapshot.virtual_env}`: {', '.join(leaked_vars)}."
            if leaked_vars
            else f"Both `CONDA_PREFIX={snapshot.conda_prefix}` and `VIRTUAL_ENV={snapshot.virtual_env}` are active simultaneously."
        )
        detail_bits_zh = (
            f"在 `VIRTUAL_ENV={snapshot.virtual_env}` 中检测到泄漏的 Conda 路径：{', '.join(leaked_vars)}。"
            if leaked_vars
            else f"当前环境同时激活了 `CONDA_PREFIX={snapshot.conda_prefix}` 与 `VIRTUAL_ENV={snapshot.virtual_env}`。"
        )
        findings.append(
            Finding(
                code="CU024",
                severity=sev,
                title_en="Conda + `.venv` hybrid environment contamination detected (risk of loading mismatched PyTorch/CUDA `.so`)",
                title_zh="检测到 Conda 与 `.venv` 混用/环境变量泄漏（易导致误载另一环境的旧 PyTorch 或 CUDA `.so` 库）",
                detail_en=(
                    f"{detail_bits} Subprocesses launched from Conda into an isolated `.venv` often inherit "
                    "`PYTHONPATH` or `LD_LIBRARY_PATH` and crash with `no kernel image` or `undefined symbol`."
                ),
                detail_zh=(
                    f"{detail_bits_zh} 在 Conda 环境下嵌套激活或拉起独立 `.venv` 子进程时，继承的 `PYTHONPATH`/`LD_LIBRARY_PATH` "
                    "常导致 `.venv` 误载 Conda 内不同版本的 PyTorch/CUDA 动态库并报 `no kernel image` 或符号未定义。"
                ),
                suggestion_en="Run `conda deactivate` before activating `.venv`, or strip `PYTHONPATH`, `PYTHONHOME`, `LD_LIBRARY_PATH`, and `CONDA_*` when spawning `.venv` workers.",
                suggestion_zh="激活 `.venv` 前先执行 `conda deactivate`；若从 Conda 程序拉起 `.venv` 子进程，请显式剥离 `PYTHONPATH`/`PYTHONHOME`/`LD_LIBRARY_PATH`/`CONDA_*`。",
                category="env",
            )
        )

    # CU025: Low `ulimit -n` soft FD limit (<= 1024) causes PyTorch multi-worker DataLoader crashes
    if (
        snapshot.has_nvidia_hardware_or_driver
        and snapshot.nofile_soft is not None
        and 0 < snapshot.nofile_soft <= 1024
        and (snapshot.nofile_hard is None or snapshot.nofile_hard >= 4096)
    ):
        target_lim = min(65536, snapshot.nofile_hard) if snapshot.nofile_hard else 65536
        findings.append(
            Finding(
                code="CU025",
                severity="WARN",
                title_en=f"Low open-file limit (`ulimit -n` soft={snapshot.nofile_soft}) — multi-worker PyTorch DataLoader risks `Too many open files`",
                title_zh=f"文件描述符软上限过低（`ulimit -n` 仅 {snapshot.nofile_soft}）——多进程 PyTorch DataLoader 易报 `Too many open files` 崩溃",
                detail_en=(
                    f"Soft RLIMIT_NOFILE is {snapshot.nofile_soft} (hard={snapshot.nofile_hard or '?'}). "
                    "PyTorch's default `file_descriptor` tensor sharing strategy opens multiple FDs per worker/batch and crashes high-worker training."
                ),
                detail_zh=(
                    f"当前 RLIMIT_NOFILE 软上限为 {snapshot.nofile_soft}（硬上限 {snapshot.nofile_hard or '?'}）。"
                    "PyTorch 默认的 `file_descriptor` 共享内存策略在高 `num_workers` 训练时会耗尽 FD 并抛出 `received 0 items of ancdata` / `Too many open files`。"
                ),
                suggestion_en=f"Raise the soft limit in your training shell before launching: `ulimit -n {target_lim}`.",
                suggestion_zh=f"启动训练前在终端提高软上限：`ulimit -n {target_lim}`。",
                category="env",
            )
        )

    # CU026: Forgotten CUDA debug serialization env vars (`CUDA_LAUNCH_BLOCKING=1` / `TORCH_USE_CUDA_DSA=1`)
    debug_flags: list[str] = []
    if snapshot.cuda_launch_blocking not in {"", "0", "false", "False"}:
        debug_flags.append(f"CUDA_LAUNCH_BLOCKING={snapshot.cuda_launch_blocking}")
    if snapshot.torch_use_cuda_dsa not in {"", "0", "false", "False"}:
        debug_flags.append(f"TORCH_USE_CUDA_DSA={snapshot.torch_use_cuda_dsa}")
    if debug_flags:
        joined = ", ".join(debug_flags)
        findings.append(
            Finding(
                code="CU026",
                severity="WARN",
                title_en=f"CUDA synchronous debug flag(s) left enabled ({joined}) — silently slows GPU throughput",
                title_zh=f"检测到残留的 CUDA 同步调试环境变量（{joined}）——会令 GPU 训练/推理吞吐暴跌",
                detail_en=(
                    "Forcing synchronous CUDA kernel launches or device-side assertions prevents CPU/GPU overlap "
                    "and often degrades PyTorch/JAX training speed by 3x–10x when left exported after debugging."
                ),
                detail_zh=(
                    "开启同步 CUDA 核启动或设备端断言会彻底阻断 CPU/GPU 流水线重叠，调试完忘记取消导出常导致训练速度莫名变慢 3–10 倍。"
                ),
                suggestion_en="Unset debug vars for normal runs: `unset CUDA_LAUNCH_BLOCKING TORCH_USE_CUDA_DSA`.",
                suggestion_zh="非排错场景请立即取消：`unset CUDA_LAUNCH_BLOCKING TORCH_USE_CUDA_DSA`。",
                category="env",
            )
        )

    # CU027: TORCH_CUDA_ARCH_LIST excludes detected local GPU compute capability
    if snapshot.torch_cuda_arch_list and snapshot.gpus:
        tokens = [tok.strip() for tok in re.split(r"[;,\s]+", snapshot.torch_cuda_arch_list) if tok.strip()]
        exact_caps: set[tuple[int, int]] = set()
        ptx_caps: list[tuple[int, int]] = []
        for tok in tokens:
            has_ptx = tok.upper().endswith("+PTX")
            clean = tok[:-4] if has_ptx else tok
            m_cap = re.match(r"^(\d+)\.(\d+)$", clean)
            if m_cap:
                pair = (int(m_cap.group(1)), int(m_cap.group(2)))
                exact_caps.add(pair)
                if has_ptx:
                    ptx_caps.append(pair)
        if exact_caps:
            missing_gpus = [
                g
                for g in snapshot.gpus
                if g.compute_cap_tuple is not None
                and g.compute_cap_tuple not in exact_caps
                and not any(p <= g.compute_cap_tuple for p in ptx_caps)
            ]
            if missing_gpus:
                miss_desc = ", ".join(f"{g.name} ({g.compute_cap})" for g in missing_gpus)
                add_caps = ";".join(sorted({g.compute_cap for g in missing_gpus if g.compute_cap}))
                findings.append(
                    Finding(
                        code="CU027",
                        severity="WARN",
                        title_en=f"`TORCH_CUDA_ARCH_LIST={snapshot.torch_cuda_arch_list}` excludes local GPU ({miss_desc})",
                        title_zh=f"`TORCH_CUDA_ARCH_LIST={snapshot.torch_cuda_arch_list}` 未覆盖本机显卡算力（{miss_desc}）",
                        detail_en=(
                            "Custom CUDA C++ extensions (`flash-attn`, `vllm`, `xformers`, `torch.utils.cpp_extension`) built "
                            "with this `TORCH_CUDA_ARCH_LIST` will fail at runtime with `no kernel image is available for execution on the device`."
                        ),
                        detail_zh=(
                            "使用当前 `TORCH_CUDA_ARCH_LIST` 编译 `flash-attn`/`vllm`/自定义 CUDA 算子时不会生成本机架构代码，"
                            "运行时将触发 `no kernel image is available for execution on the device` 崩溃。"
                        ),
                        suggestion_en=f"Include `{add_caps}` (e.g. `export TORCH_CUDA_ARCH_LIST=\"{snapshot.torch_cuda_arch_list};{add_caps}+PTX\"`) or unset `TORCH_CUDA_ARCH_LIST`.",
                        suggestion_zh=f"请补充本机算力（如 `export TORCH_CUDA_ARCH_LIST=\"{snapshot.torch_cuda_arch_list};{add_caps}+PTX\"`）或直接 `unset TORCH_CUDA_ARCH_LIST`。",
                        category="toolchain",
                    )
                )

    # CU028: Missing `ninja` build tool when nvcc & PyTorch are installed
    if snapshot.nvcc_version and snapshot.torch_version and not snapshot.has_ninja:
        install_cmd = {
            "apt": "sudo apt install ninja-build",
            "pacman": "sudo pacman -S ninja",
            "dnf": "sudo dnf install ninja-build",
            "zypper": "sudo zypper install ninja",
        }.get(snapshot.pkg_manager, "pip install ninja")
        findings.append(
            Finding(
                code="CU028",
                severity="INFO",
                title_en="`ninja` build tool not found (CUDA C++ extension builds will be slow or fail)",
                title_zh="未检测到 `ninja` 构建工具（编译 PyTorch CUDA 扩展会极慢或报错）",
                detail_en=(
                    "Both `nvcc` and PyTorch are installed, but `ninja` is missing from PATH. "
                    "`torch.utils.cpp_extension`, `flash-attn`, and `vllm` JIT builds rely on `ninja` for parallel compilation."
                ),
                detail_zh=(
                    "已安装 `nvcc` 与 PyTorch，但缺少 `ninja`。编译 `flash-attn`、`vllm` 或 `torch.utils.cpp_extension` 算子时会退化为单核慢编甚至直接失败。"
                ),
                suggestion_en=f"Install Ninja: `{install_cmd}` (or `uv pip install ninja`).",
                suggestion_zh=f"建议安装 Ninja：`{install_cmd}`（或 `uv pip install ninja`）。",
                category="toolchain",
            )
        )

    # CU029: Conflicting PYTORCH_CUDA_ALLOC_CONF & PYTORCH_ALLOC_CONF or extreme max_split_size_mb
    alloc_old = snapshot.pytorch_cuda_alloc_conf
    alloc_new = snapshot.pytorch_alloc_conf
    alloc_issues_en: list[str] = []
    alloc_issues_zh: list[str] = []
    if alloc_old and alloc_new and alloc_old != alloc_new:
        alloc_issues_en.append("both `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_ALLOC_CONF` are set with different values")
        alloc_issues_zh.append("同时设置了值不同的 `PYTORCH_CUDA_ALLOC_CONF` 与 `PYTORCH_ALLOC_CONF`")
    for var_name, val in (("PYTORCH_CUDA_ALLOC_CONF", alloc_old), ("PYTORCH_ALLOC_CONF", alloc_new)):
        m_split = re.search(r"max_split_size_mb\s*:\s*(\d+)", val)
        if m_split and int(m_split.group(1)) < 32:
            alloc_issues_en.append(f"`{var_name}` sets `max_split_size_mb:{m_split.group(1)}` (< 32 MiB can worsen VRAM fragmentation)")
            alloc_issues_zh.append(f"`{var_name}` 中 `max_split_size_mb:{m_split.group(1)}` 过小（< 32 MiB 会加剧显存碎片）")
    if alloc_issues_en:
        findings.append(
            Finding(
                code="CU029",
                severity="WARN",
                title_en="PyTorch CUDA allocator environment conflict or risky `max_split_size_mb`",
                title_zh="PyTorch 显存分配器环境变量冲突或 `max_split_size_mb` 过小",
                detail_en="; ".join(alloc_issues_en) + ".",
                detail_zh="；".join(alloc_issues_zh) + "。",
                suggestion_en="Keep a single clean allocator variable (e.g. `export PYTORCH_ALLOC_CONF=expandable_segments:True` on PyTorch 2.8+ or `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).",
                suggestion_zh="请只保留一个分配器变量（如 `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`），避免冲突或将 `max_split_size_mb` 设得过小。",
                category="env",
            )
        )

    # CU030: Forgotten NCCL debug/disable env vars hurting multi-GPU throughput or flooding logs
    nccl_flags: list[str] = []
    if snapshot.nccl_p2p_disable in {"1", "true", "TRUE", "yes"}:
        nccl_flags.append(f"NCCL_P2P_DISABLE={snapshot.nccl_p2p_disable}")
    if snapshot.nccl_ib_disable in {"1", "true", "TRUE", "yes"}:
        nccl_flags.append(f"NCCL_IB_DISABLE={snapshot.nccl_ib_disable}")
    if snapshot.nccl_debug.upper() in {"INFO", "TRACE"}:
        nccl_flags.append(f"NCCL_DEBUG={snapshot.nccl_debug}")
    if nccl_flags:
        joined_nccl = ", ".join(nccl_flags)
        findings.append(
            Finding(
                code="CU030",
                severity="INFO" if len(nccl_flags) == 1 and nccl_flags[0].startswith("NCCL_DEBUG=") else "WARN",
                title_en=f"NCCL override/debug env var(s) active ({joined_nccl})",
                title_zh=f"检测到残留的 NCCL 禁用或高开销调试变量（{joined_nccl}）",
                detail_en=(
                    "`NCCL_P2P_DISABLE=1` / `NCCL_IB_DISABLE=1` force multi-GPU collectives onto slow host fallback paths, "
                    "and `NCCL_DEBUG=INFO/TRACE` floods stdout/stderr during distributed training."
                ),
                detail_zh=(
                    "`NCCL_P2P_DISABLE=1` / `NCCL_IB_DISABLE=1` 会迫使多卡通信退回慢速路径，"
                    "`NCCL_DEBUG=INFO/TRACE` 则会在分布式训练中刷出大量日志拖慢吞吐。"
                ),
                suggestion_en="Unset temporary NCCL overrides after debugging: `unset NCCL_P2P_DISABLE NCCL_IB_DISABLE NCCL_DEBUG`.",
                suggestion_zh="非排障场景请取消临时变量：`unset NCCL_P2P_DISABLE NCCL_IB_DISABLE NCCL_DEBUG`。",
                category="env",
            )
        )

    if not findings:
        findings.append(
            Finding(
                code="CU000",
                severity="OK",
                title_en="NVIDIA driver, CUDA environment, and PyTorch configuration look healthy!",
                title_zh="NVIDIA 驱动、CUDA 工具链与 PyTorch 环境完全健康！",
                detail_en="No driver/library mismatches, hidden GPU env vars, CPU-only wheels, Blackwell kernel traps, or multi-CUDA conflicts detected.",
                detail_zh="未检测到驱动版本错配、环境变量屏蔽显卡、CPU 版 PyTorch、Blackwell 算子不兼容或多版本 CUDA 冲突。",
            )
        )
    return findings


def render_cuda_env_snippet(cuda_dir: str, *, shell: str = "sh") -> str:
    """Render eval-safe shell exports aligning `CUDA_HOME`, `PATH`, and `LD_LIBRARY_PATH` to `cuda_dir`."""
    clean_dir = cuda_dir.rstrip("/")
    q_dir = shlex.quote(clean_dir)
    q_bin = shlex.quote(f"{clean_dir}/bin")
    q_lib = shlex.quote(f"{clean_dir}/lib64")
    if shell == "fish":
        return (
            f"set -gx CUDA_HOME {q_dir}\n"
            f"set -gx CUDA_PATH {q_dir}\n"
            f"fish_add_path -P {q_bin}\n"
            f"set -gx LD_LIBRARY_PATH {q_lib} $LD_LIBRARY_PATH\n"
        )
    return (
        f"export CUDA_HOME={q_dir}\n"
        f"export CUDA_PATH={q_dir}\n"
        f'export PATH={q_bin}:"$PATH"\n'
        f'export LD_LIBRARY_PATH={q_lib}:"${{LD_LIBRARY_PATH:-}}"\n'
    )


GPU_COMPAT_PROFILES: tuple[dict[str, str], ...] = (
    {
        "sm": "sm_120",
        "arch": "Blackwell (RTX 50-series)",
        "examples": "RTX 5090, RTX 5080, RTX 5070 Ti, RTX 5070, RTX 5060 Ti, RTX 5060",
        "min_cuda": "12.8",
        "min_driver": "570.x",
        "recommended_torch": "cu128 (PyTorch >= 2.7)",
        "precision": "FP32, TF32, FP16, BF16, FP8, NVFP4",
    },
    {
        "sm": "sm_89",
        "arch": "Ada Lovelace (RTX 40-series)",
        "examples": "RTX 4090, RTX 4080, RTX 4070 Ti, RTX 4070, RTX 4060 Ti, RTX 4060",
        "min_cuda": "11.8",
        "min_driver": "520.x",
        "recommended_torch": "cu126 / cu128",
        "precision": "FP32, TF32, FP16, BF16, FP8",
    },
    {
        "sm": "sm_86",
        "arch": "Ampere (RTX 30-series)",
        "examples": "RTX 3090, RTX 3080, RTX 3070, RTX 3060 Ti, RTX 3060, RTX 3050",
        "min_cuda": "11.1",
        "min_driver": "455.x",
        "recommended_torch": "cu124 / cu126 / cu128",
        "precision": "FP32, TF32, FP16, BF16",
    },
    {
        "sm": "sm_75",
        "arch": "Turing (RTX 20-series / GTX 16-series)",
        "examples": "RTX 2080 Ti, RTX 2070, RTX 2060, GTX 1660 Ti, GTX 1650",
        "min_cuda": "10.0",
        "min_driver": "410.x",
        "recommended_torch": "cu124 / cu126 (no native BF16)",
        "precision": "FP32, FP16, INT8",
    },
    {
        "sm": "sm_61",
        "arch": "Pascal (GTX 10-series, legacy)",
        "examples": "GTX 1080 Ti, GTX 1080, GTX 1070, GTX 1060, GTX 1050 Ti",
        "min_cuda": "8.0 (deprecated in CUDA 12.8+)",
        "min_driver": "367.x",
        "recommended_torch": "cu118 / cu124 (PyTorch <= 2.6)",
        "precision": "FP32 (no Tensor Cores / no BF16)",
    },
)


def lookup_gpu_compat(query: str) -> list[dict[str, str]]:
    """Offline lookup of NVIDIA consumer GPU architecture & CUDA/PyTorch compatibility."""
    q = re.sub(r"[\s_-]+", "", query.strip().lower())
    if not q or q == "all":
        return list(GPU_COMPAT_PROFILES)
    matched: list[dict[str, str]] = []
    for prof in GPU_COMPAT_PROFILES:
        hay = re.sub(r"[\s_-]+", "", " ".join(prof.values()).lower())
        if q in hay:
            matched.append(prof)
    return matched


def render_doctor_report(snapshot: CudaSnapshot, findings: list[Finding], *, lang: str = "en") -> str:
    rec_tag, rec_uv, _ = recommend_pytorch_install(snapshot)
    gpu_str = (
        ", ".join(
            f"{g.name} ({g.sm_tag or 'sm_?'}, {g.memory_mib} MiB)" if g.memory_mib else g.name
            for g in snapshot.gpus
        )
        if snapshot.gpus
        else "(none detected)"
    )
    lines = [
        "=" * 72,
        pick(lang, "  cudadoc — NVIDIA / CUDA / PyTorch / Docker Health Report", "  cudadoc — NVIDIA / CUDA / PyTorch / Docker 体检报告"),
        "=" * 72,
        "",
        pick(lang, "[GPU & CUDA Summary]", "[显卡与 CUDA 环境概览]"),
        f"  OS           : {snapshot.os_name} ({snapshot.pkg_manager}, WSL2={snapshot.is_wsl2})",
        f"  GPU(s)       : {gpu_str}",
        f"  Driver/CUDA  : driver={snapshot.driver_version or 'n/a'} | max_cuda={snapshot.driver_max_cuda or 'n/a'} | kernel_mod={snapshot.kernel_module_version or 'n/a'}",
        f"  Toolkit/nvcc : nvcc={snapshot.nvcc_version or 'not found'} | dirs={', '.join(snapshot.cuda_install_dirs) or 'none'}",
        f"  PyTorch      : {snapshot.torch_version or 'not installed in this Python'} (recommended wheel: {rec_tag})",
        f"  Docker GPU   : docker={snapshot.docker_installed} | nvidia-ctk={snapshot.nvidia_ctk_installed} | runtime_configured={snapshot.docker_has_nvidia_runtime}",
        "",
        pick(lang, f"[Diagnostic Findings ({len(findings)})]", f"[诊断结果（共 {len(findings)} 项）]"),
    ]
    for f in findings:
        title = f.title_zh if lang == "zh" else f.title_en
        detail = f.detail_zh if lang == "zh" else f.detail_en
        sug = f.suggestion_zh if lang == "zh" else f.suggestion_en
        lines.append(f"  [{f.severity:<5}] {f.code}: {title}")
        lines.append(f"          {detail}")
        if sug:
            lines.append(f"          -> {sug}")
    lines.append("")
    lines.append(pick(lang, f"Recommended PyTorch install: {rec_uv}", f"匹配本机的 PyTorch 安装命令：{rec_uv}"))
    return "\n".join(lines)


def render_doctor_markdown(snapshot: CudaSnapshot, findings: list[Finding], *, lang: str = "en") -> str:
    rec_tag, rec_uv, _ = recommend_pytorch_install(snapshot)
    gpu_str = ", ".join(f"`{g.name} ({g.sm_tag})`" for g in snapshot.gpus) or "`none`"
    lines = [
        pick(lang, "## cudadoc NVIDIA / CUDA / PyTorch Health Report", "## cudadoc NVIDIA / CUDA / PyTorch 体检报告"),
        "",
        f"- **OS**: `{snapshot.os_name}` (WSL2=`{snapshot.is_wsl2}`)",
        f"- **GPU(s)**: {gpu_str}",
        f"- **Driver / Max CUDA**: `{snapshot.driver_version or 'n/a'}` / `{snapshot.driver_max_cuda or 'n/a'}` | **nvcc**: `{snapshot.nvcc_version or 'n/a'}`",
        f"- **PyTorch**: `{snapshot.torch_version or 'not installed'}` (recommended `{rec_tag}`: `{rec_uv}`)",
        "",
        "| Code | Severity | Finding | Category |",
        "| :--- | :---: | :--- | :---: |",
    ]
    for f in findings:
        title = (f.title_zh if lang == "zh" else f.title_en).replace("|", "\\|")
        lines.append(f"| `{f.code}` | `{f.severity}` | {title} | `{f.category or 'ok'}` |")
    return "\n".join(lines)


def render_doctor_html(snapshot: CudaSnapshot, findings: list[Finding], *, lang: str = "en") -> str:
    """Render a self-contained, zero-CDN, strict-CSP offline HTML5 diagnostic report."""
    e = html.escape
    rec_tag, rec_uv, rec_pip = recommend_pytorch_install(snapshot)
    page_title = pick(lang, "cudadoc — NVIDIA / CUDA / PyTorch Report", "cudadoc — NVIDIA / CUDA / PyTorch 体检报告")
    gpu_str = ", ".join(f"{g.name} ({g.sm_tag})" for g in snapshot.gpus) or "none"
    cards: list[str] = []
    for f in findings:
        sev = f.severity.upper()
        cls = {"ERROR": "err", "WARN": "warn", "INFO": "info", "OK": "ok"}.get(sev, "info")
        title = f.title_zh if lang == "zh" else f.title_en
        detail = f.detail_zh if lang == "zh" else f.detail_en
        sug = f.suggestion_zh if lang == "zh" else f.suggestion_en
        sug_html = f'<p class="sug"><strong>Fix:</strong> {e(sug)}</p>' if sug else ""
        cards.append(
            f'<article class="card {cls}">'
            f'<div class="head"><span class="badge {cls}">{e(sev)}</span>'
            f'<code>{e(f.code)}</code><strong>{e(title)}</strong></div>'
            f'<p class="detail">{e(detail)}</p>{sug_html}</article>'
        )
    return f"""<!DOCTYPE html>
<html lang="{'zh-CN' if lang == 'zh' else 'en'}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; connect-src 'none';">
<title>{e(page_title)}</title>
<style>
  :root {{ --bg:#f8fafc; --fg:#0f172a; --muted:#475569; --card:#fff; --bd:#e2e8f0; --err:#dc2626; --warn:#d97706; --info:#2563eb; --ok:#16a34a; --code:#0f172a; --codefg:#e2e8f0; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --bg:#0b1120; --fg:#e2e8f0; --muted:#94a3b8; --card:#111a2e; --bd:#1e293b; --err:#f87171; --warn:#fbbf24; --info:#60a5fa; --ok:#4ade80; --code:#020617; --codefg:#e2e8f0; }} }}
  body {{ margin:0; font-family:system-ui,-apple-system,"Noto Sans CJK SC",sans-serif; background:var(--bg); color:var(--fg); line-height:1.6; }}
  .wrap {{ max-width:920px; margin:0 auto; padding:28px 18px 48px; }}
  h1 {{ margin:0 0 8px; font-size:1.5rem; }}
  .meta {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:12px 16px; margin-bottom:16px; font-size:.9rem; color:var(--muted); }}
  pre {{ background:var(--code); color:var(--codefg); padding:10px 14px; border-radius:8px; overflow-x:auto; font-size:.85rem; }}
  .card {{ background:var(--card); border:1px solid var(--bd); border-left:4px solid var(--info); border-radius:10px; padding:14px 16px; margin-bottom:12px; }}
  .card.err {{ border-left-color:var(--err); }} .card.warn {{ border-left-color:var(--warn); }} .card.ok {{ border-left-color:var(--ok); }}
  .head {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:6px; }}
  .badge {{ font-size:.75rem; font-weight:700; padding:2px 8px; border-radius:999px; color:#fff; background:var(--info); }}
  .badge.err {{ background:var(--err); }} .badge.warn {{ background:var(--warn); }} .badge.ok {{ background:var(--ok); }}
  .detail {{ margin:4px 0 6px; color:var(--muted); font-size:.92rem; }}
  .sug {{ margin:0; font-size:.9rem; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{e(page_title)}</h1>
  <div class="meta">
    <div><strong>OS:</strong> {e(snapshot.os_name)} (WSL2={e(str(snapshot.is_wsl2))}) · <strong>GPU:</strong> {e(gpu_str)}</div>
    <div><strong>Driver / Max CUDA:</strong> {e(snapshot.driver_version or 'n/a')} / {e(snapshot.driver_max_cuda or 'n/a')} · <strong>nvcc:</strong> {e(snapshot.nvcc_version or 'n/a')} · <strong>cudadoc</strong> v{e(__version__)}</div>
    <div><strong>Recommended PyTorch ({e(rec_tag)}):</strong></div>
    <pre>{e(rec_uv)}&#10;{e(rec_pip)}</pre>
  </div>
  {"".join(cards)}
</div>
</body>
</html>
"""
