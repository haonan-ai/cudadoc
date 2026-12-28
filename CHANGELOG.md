# Changelog

All notable changes to `cudadoc` will be documented in this file.

## [0.1.0] - 2026-12-28

### Added
- **18-rule read-only NVIDIA / CUDA / PyTorch / Docker / WSL2 diagnostic engine (`cudadoc doctor`)**:
  - Catches NVML driver/library mismatch (`CU001`), kernel vs userspace version drift (`CU002`), `nouveau` (`CU003`), Secure Boot Lockdown (`CU004`), missing `nvidia_uvm` (`CU005`), `CUDA_VISIBLE_DEVICES` traps (`CU006`), CPU-only PyTorch (`CU007`), PyTorch vs driver CUDA ceiling (`CU008`), Blackwell `sm_120` pre-`cu128` trap (`CU009`), `nvcc` > driver (`CU010`), multi-CUDA split-brain (`CU011`), stale `CUDA_HOME` (`CU012`), Docker `nvidia-container-toolkit` gap (`CU013`), WSL2 `libcuda.so` shadowing (`CU014`), `/dev/nvidia*` permissions (`CU015`), Wayland `nvidia-drm.modeset=N` (`CU016`), `CUDA_CACHE_DISABLE=1` (`CU017`), and `ldconfig` missing `libcuda.so.1` (`CU018`).
  - Zero-VRAM PyTorch wheel version inspection via `importlib.metadata` (never imports `torch`).
  - Bilingual English/Chinese text, `--json`, `--markdown`, and strict-CSP offline `--html` reports.
- **Driver & compute-capability aware PyTorch installer command (`cudadoc torch-cmd`)**.
