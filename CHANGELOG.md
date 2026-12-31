# Changelog

All notable changes to `cudadoc` will be documented in this file.

## [0.9.0] - 2026-12-31

### Added
- **PyTorch CUDA allocator conflict & fragmentation check (`CU029`)**: Detects simultaneous conflicting `PYTORCH_CUDA_ALLOC_CONF` + `PYTORCH_ALLOC_CONF` exports and risky `max_split_size_mb < 32` settings.
- **Forgotten NCCL disable/debug override check (`CU030`)**: Flags `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`, and `NCCL_DEBUG=INFO/TRACE` left exported in the shell environment.

## [0.8.0] - 2026-12-31

### Added
- **`TORCH_CUDA_ARCH_LIST` GPU architecture mismatch check (`CU027`)**: Detects when an exported `TORCH_CUDA_ARCH_LIST` excludes the local GPU's compute capability (e.g. `8.0;8.6` on Blackwell `12.0` without `+PTX` forward coverage), catching `no kernel image` extension build traps before compiling `flash-attn`/`vllm`.
- **Missing `ninja` build tool check (`CU028`)**: Alerts when both `nvcc` and PyTorch are installed without `ninja` in `PATH`, with exact distro/`uv pip` install commands.

## [0.7.0] - 2026-12-30

### Added
- **Low `ulimit -n` open-file soft limit check (`CU025`)**: Detects default `RLIMIT_NOFILE <= 1024` (with higher hard limit available) on GPU hosts that triggers `Too many open files` / `received 0 items of ancdata` crashes in multi-worker PyTorch `DataLoader` training, suggesting exact `ulimit -n` adjustment.
- **Forgotten CUDA debug serialization check (`CU026`)**: Flags `CUDA_LAUNCH_BLOCKING=1` and `TORCH_USE_CUDA_DSA=1` left exported in the environment that silently slow GPU training/inference by 3x–10x.

## [0.6.0] - 2026-12-29

### Added
- **Conda + `.venv` hybrid environment contamination check (`CU024`)**: Detects simultaneous `CONDA_PREFIX` + `VIRTUAL_ENV` activation or Conda paths leaked via `PYTHONPATH`/`LD_LIBRARY_PATH` into an isolated `.venv` (which silently loads mismatched PyTorch/CUDA `.so` libraries and causes `no kernel image` or `undefined symbol` crashes).

## [0.5.0] - 2026-12-28

### Added
- **`nvcc` vs PyTorch CUDA wheel ABI mismatch check (`CU022`)**: Catches mismatches between system `nvcc` and installed PyTorch `cuXYZ` wheel versions that break CUDA C++ extension builds (`flash-attn`, `vllm`, custom ops).
- **Container `/dev/shm` `< 256 MiB` check (`CU023`)**: Flags Docker's 64 MiB default `/dev/shm` limit before multi-worker `DataLoader` / NCCL triggers `SIGBUS` crashes.

## [0.4.0] - 2026-12-28

### Added
- **Offline GPU architecture & CUDA/PyTorch compatibility lookup (`cudadoc compat <GPU|SM|all> [--json]`)**: Instant lookup table covering Blackwell (`sm_120`), Ada (`sm_89`), Ampere (`sm_86`), Turing (`sm_75`), and Pascal (`sm_61`) minimum driver/CUDA/PyTorch wheels and supported precisions (TF32/BF16/FP8/NVFP4).

## [0.3.0] - 2026-12-28

### Added
- **Mixed `nvidia-*-cu11` + `nvidia-*-cu12` wheel collision check (`CU021`)**: Catches mixed CUDA 11 & CUDA 12 pip wheel libraries (`nvidia-cublas-*`, `nvidia-cudnn-*`, `nvidia-cuda-runtime-*`) inside the same virtual environment before cuDNN ABI segfaults hit.
- **Eval-safe multi-CUDA aligner (`cudadoc env --cuda <DIR> --shell sh|fish`)**: Generates clean `CUDA_HOME`, `CUDA_PATH`, `PATH`, and `LD_LIBRARY_PATH` exports without mutating `.bashrc`.
- **Native Ubuntu/Debian `.deb` builder (`scripts/build_deb.py`)** and terminal demo SVG (`assets/demo.svg`).

## [0.2.0] - 2026-12-28

### Added
- **ONNX Runtime CPU/GPU collision & Triton missing C compiler check (`CU019`)**: Detects simultaneous `onnxruntime` + `onnxruntime-gpu` installation (silent `CUDAExecutionProvider` fallback) and `triton` installed without `gcc`/`clang` on `PATH` using zero-import `importlib.metadata`.
- **Critically low free VRAM / zombie GPU process check (`CU020`)**: Queries `memory.free` alongside `memory.total` in the same `nvidia-smi` call (zero extra latency) to flag GPUs with `< 512 MiB` free VRAM before `torch.OutOfMemoryError` hits.

### Fixed
- **Skipped `/dev/nvidia-caps` directory in `CU015` permission probe**: Only character device nodes (`/dev/nvidia0`, `/dev/nvidiactl`, `/dev/nvidia-uvm`) are checked for user `rw` access, preventing false positives on Ubuntu 24.04 hosts.

## [0.1.0] - 2026-12-28

### Added
- **18-rule read-only NVIDIA / CUDA / PyTorch / Docker / WSL2 diagnostic engine (`cudadoc doctor`)**:
  - Catches NVML driver/library mismatch (`CU001`), kernel vs userspace version drift (`CU002`), `nouveau` (`CU003`), Secure Boot Lockdown (`CU004`), missing `nvidia_uvm` (`CU005`), `CUDA_VISIBLE_DEVICES` traps (`CU006`), CPU-only PyTorch (`CU007`), PyTorch vs driver CUDA ceiling (`CU008`), Blackwell `sm_120` pre-`cu128` trap (`CU009`), `nvcc` > driver (`CU010`), multi-CUDA split-brain (`CU011`), stale `CUDA_HOME` (`CU012`), Docker `nvidia-container-toolkit` gap (`CU013`), WSL2 `libcuda.so` shadowing (`CU014`), `/dev/nvidia*` permissions (`CU015`), Wayland `nvidia-drm.modeset=N` (`CU016`), `CUDA_CACHE_DISABLE=1` (`CU017`), and `ldconfig` missing `libcuda.so.1` (`CU018`).
  - Zero-VRAM PyTorch wheel version inspection via `importlib.metadata` (never imports `torch`).
  - Bilingual English/Chinese text, `--json`, `--markdown`, and strict-CSP offline `--html` reports.
- **Driver & compute-capability aware PyTorch installer command (`cudadoc torch-cmd`)**.
