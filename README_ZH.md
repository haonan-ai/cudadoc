# cudadoc

**零第三方依赖的 Linux / WSL2 NVIDIA、CUDA、PyTorch 与 Docker GPU 冲突体检命令行工具。**

> 🇬🇧 [English Documentation (README.md)](README.md)

`cudadoc` **100% 只读、零外网请求、不 `import torch`（零显存占用）**，100 毫秒内完成 **26 项高频排错（`CU001`–`CU026`）**，直接定位为什么 `torch.cuda.is_available()` 返回 `False`、为什么更新系统后 `nvidia-smi` 报 `Driver/library version mismatch`、为什么 RTX 50 系（Blackwell `sm_120`）报 `no kernel image`、为什么 `onnxruntime` 静默退回 CPU、为什么 DataLoader 报 `SIGBUS`/`Too many open files` 或残留 `CUDA_LAUNCH_BLOCKING=1` 拖慢吞吐，以及 WSL2 / Docker `--gpus all` 找不到显卡，并给出匹配本机驱动的精准 PyTorch `uv`/`pip` 安装命令与离线 GPU 架构兼容查询。

## 快速开始

```bash
# 1. 只读 26 项 CUDA / PyTorch / Docker 体检（不修改任何文件）
uvx cudadoc doctor --lang zh

# 2. 生成离线 HTML 诊断报告（零外链、严格 CSP）
uvx cudadoc doctor --lang zh --html cuda-report.html

# 3. 直接输出匹配本机显卡架构与驱动上限的 PyTorch 安装命令
uvx cudadoc torch-cmd --lang zh

# 4. 离线查询显卡计算能力（sm_xx）与最低驱动/PyTorch 兼容要求
uvx cudadoc compat "RTX 5060 Ti" --lang zh
```

## 开源协议

[MIT](LICENSE)
