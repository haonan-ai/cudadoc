# cudadoc

**Zero-dependency Linux & WSL2 NVIDIA / CUDA / PyTorch / Docker GPU conflict doctor.**

> 🇨🇳 [中文文档 (README_ZH.md)](README_ZH.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

`cudadoc` runs a **100% read-only, sub-100ms, 28-rule health check (`CU001`–`CU028`)** without importing `torch` (zero GPU context allocation, zero VRAM overhead, zero third-party packages) to pinpoint why `torch.cuda.is_available()` is `False`, why `nvidia-smi` fails after a kernel update, why Blackwell (`sm_120`) GPUs crash with `no kernel image`, or why Docker `--gpus all` / WSL2 / Conda+`.venv` fails.

## QuickStart

```bash
# Instant read-only 28-rule CUDA/PyTorch/Docker health check (touches nothing)
uvx cudadoc doctor

# Chinese output + self-contained offline HTML report
uvx cudadoc doctor --lang zh --html cuda-report.html

# Print the exact PyTorch uv / pip install command matched to your GPU & driver
uvx cudadoc torch-cmd

# Offline NVIDIA GPU architecture & minimum CUDA/PyTorch compatibility lookup
uvx cudadoc compat "RTX 5060 Ti"

# GitHub Issue / PR ready Markdown or JSON
uvx cudadoc doctor --markdown
uvx cudadoc doctor --json
```

## 30 Read-Only Diagnostic Rules (`CU001`–`CU030`)

| Code | Category | What It Catches |
| :--- | :--- | :--- |
| `CU001` | Driver | `NVML: Driver/library version mismatch` (driver updated without reboot) |
| `CU002` | Driver | Running `/proc/driver/nvidia/version` kernel module != userspace `nvidia-smi` |
| `CU003` | Driver | Open-source `nouveau` active instead of `nvidia` |
| `CU004` | Driver | Secure Boot Kernel Lockdown blocking unsigned DKMS `nvidia.ko` |
| `CU005` | Driver | Missing `nvidia_uvm` module / `/dev/nvidia-uvm` (`cudaErrorUnknown`) |
| `CU006` | Env | `CUDA_VISIBLE_DEVICES=""` / `-1` / out-of-range GPU index silently hiding GPUs |
| `CU007` | PyTorch | CPU-only PyTorch wheel (`+cpu`) installed on an NVIDIA GPU host |
| `CU008` | PyTorch | PyTorch `+cuXXX` wheel runtime newer than host driver max CUDA |
| `CU009` | PyTorch | Blackwell (`sm_120`, RTX 50-series) running pre-`cu128` PyTorch (`no kernel image`) |
| `CU010` | Toolkit | `nvcc` toolkit newer than host driver max CUDA |
| `CU011` | Toolkit | Multi-CUDA split-brain across `/usr/local/cuda-*`, `nvcc`, `CUDA_HOME`, `LD_LIBRARY_PATH` |
| `CU012` | Env | Stale `CUDA_HOME` pointing to a nonexistent toolkit directory |
| `CU013` | Docker | Docker installed without `nvidia-container-toolkit` or `nvidia` daemon runtime |
| `CU014` | WSL2 | Linux-native `libcuda.so` shadowing Windows `/usr/lib/wsl/lib` inside WSL2 |
| `CU015` | Perms | Missing read/write permissions on `/dev/nvidia*` (`video`/`render` groups) |
| `CU016` | Wayland | Wayland desktop running NVIDIA with `nvidia-drm.modeset=N` |
| `CU017` | Env | `CUDA_CACHE_DISABLE=1` causing repeated PTX JIT startup stalls |
| `CU018` | Driver | `libcuda.so.1` missing from `ldconfig -p` dynamic linker cache |
| `CU019` | PyTorch | Simultaneous `onnxruntime` (CPU) + `onnxruntime-gpu` collision, or `triton` missing `gcc`/`clang` |
| `CU020` | VRAM | Critically low free GPU VRAM (`< 512 MiB`) from another process or zombie CUDA context |
| `CU021` | PyTorch | Mixed CUDA 11 & CUDA 12 `nvidia-*` wheels in the same virtual environment |
| `CU022` | Toolkit | `nvcc` version != installed PyTorch `+cuXXX` wheel CUDA version (breaks CUDA C++ extensions) |
| `CU023` | Docker | Tiny `/dev/shm` (`< 256 MiB`, Docker default `64 MiB`) causing DataLoader `SIGBUS` crashes |
| `CU024` | Env | Conda + `.venv` hybrid activation or leaked `PYTHONPATH`/`LD_LIBRARY_PATH` loading wrong CUDA `.so` |
| `CU025` | Runtime | Low open-file limit (`ulimit -n`) risking multi-worker PyTorch DataLoader `Too many open files` |
| `CU026` | Perf | Leftover CUDA synchronous debug env flags (`CUDA_LAUNCH_BLOCKING=1`, etc.) throttling GPU throughput |
| `CU027` | Toolchain | `TORCH_CUDA_ARCH_LIST` excludes local GPU compute capability (e.g. missing Blackwell `12.0`) |
| `CU028` | Toolchain | `ninja` build tool missing when both `nvcc` and PyTorch are installed (slow/broken extension builds) |
| `CU029` | Env | Conflicting `PYTORCH_CUDA_ALLOC_CONF` & `PYTORCH_ALLOC_CONF` or risky `max_split_size_mb < 32` |
| `CU030` | Env | Forgotten `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`, or `NCCL_DEBUG=INFO/TRACE` overrides |

## Safety & Privacy

- **100% Read-Only**: `cudadoc` never modifies system files, packages, or driver configs.
- **Zero VRAM Allocation**: Reads PyTorch wheel metadata via `importlib.metadata` rather than importing `torch`.
- **Zero Telemetry / Zero Network**: Works completely offline.

## License

[MIT](LICENSE)
