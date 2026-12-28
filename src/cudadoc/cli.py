"""Command-line interface for cudadoc."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cudadoc import __version__
from cudadoc.doctor import (
    lookup_gpu_compat,
    recommend_pytorch_install,
    render_cuda_env_snippet,
    render_doctor_html,
    render_doctor_markdown,
    render_doctor_report,
    run_diagnostics,
)
from cudadoc.i18n import detect_default_lang, pick
from cudadoc.probe import SystemProbe


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cudadoc",
        description="Zero-dependency Linux/WSL2 NVIDIA, CUDA, PyTorch & Docker GPU conflict doctor.",
    )
    p.add_argument("--version", action="version", version=f"cudadoc {__version__}")
    p.add_argument("--lang", choices=("en", "zh"), default=None, help="Output language (en|zh)")

    sub = p.add_subparsers(dest="cmd")

    p_doc = sub.add_parser("doctor", help="Run read-only 21-rule NVIDIA/CUDA/PyTorch/Docker health check.")
    p_doc.add_argument("--lang", choices=("en", "zh"), default=None, help="Output language (en|zh)")
    p_doc.add_argument("--json", action="store_true", help="Output structured JSON report")
    p_doc.add_argument("--markdown", "--md", action="store_true", help="Output GitHub-Flavored Markdown table")
    p_doc.add_argument("--html", default="", help="Write self-contained strict-CSP offline HTML report to PATH")

    p_rec = sub.add_parser("torch-cmd", help="Print the exact PyTorch uv/pip install command matched to your GPU & driver.")
    p_rec.add_argument("--lang", choices=("en", "zh"), default=None, help="Output language (en|zh)")
    p_rec.add_argument("--json", action="store_true", help="Output JSON")

    p_env = sub.add_parser("env", help="Print eval-safe shell exports aligning CUDA_HOME/PATH/LD_LIBRARY_PATH to one toolkit.")
    p_env.add_argument("--cuda", default="", help="CUDA toolkit directory (default: newest installed /usr/local/cuda-*)")
    p_env.add_argument("--shell", choices=("sh", "fish"), default="sh", help="Shell syntax (sh|fish)")
    p_env.add_argument("--lang", choices=("en", "zh"), default=None, help="Output language (en|zh)")

    p_cmp = sub.add_parser("compat", help="Offline NVIDIA consumer GPU architecture / SM / CUDA / PyTorch compatibility table.")
    p_cmp.add_argument("query", nargs="?", default="all", help="GPU model, architecture, or SM tag (e.g. rtx5060ti, sm_120, rtx4090, all)")
    p_cmp.add_argument("--json", action="store_true", help="Output JSON")
    p_cmp.add_argument("--lang", choices=("en", "zh"), default=None, help="Output language (en|zh)")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.cmd:
        parser.print_help()
        return 0

    lang = detect_default_lang(args.lang)
    snap = SystemProbe().collect()

    if args.cmd == "compat":
        rows = lookup_gpu_compat(args.query)
        if args.json:
            print(json.dumps({"query": args.query, "matches": rows}, indent=2, ensure_ascii=False))
            return 0 if rows else 1
        if not rows:
            print(pick(lang, f"No matching GPU profile for {args.query!r}. Try `cudadoc compat all`.", f"未匹配到 {args.query!r}，请尝试 `cudadoc compat all`。"))
            return 1
        for r in rows:
            print(f"[{r['sm']}] {r['arch']}")
            print(f"  GPUs      : {r['examples']}")
            print(f"  Min CUDA  : {r['min_cuda']} (driver >= {r['min_driver']})")
            print(f"  PyTorch   : {r['recommended_torch']}")
            print(f"  Precision : {r['precision']}")
        return 0

    if args.cmd == "torch-cmd":
        tag, uv_cmd, pip_cmd = recommend_pytorch_install(snap)
        if args.json:
            print(json.dumps({"cuda_tag": tag, "uv": uv_cmd, "pip": pip_cmd, "driver_max_cuda": snap.driver_max_cuda}, indent=2))
            return 0
        print(pick(lang, f"Recommended PyTorch wheel tag: {tag}", f"推荐匹配的 PyTorch CUDA 版本：{tag}"))
        print(f"  uv : {uv_cmd}")
        print(f"  pip: {pip_cmd}")
        return 0

    if args.cmd == "env":
        target_dir = args.cuda.strip() or (snap.cuda_install_dirs[-1] if snap.cuda_install_dirs else "")
        if not target_dir:
            print(pick(lang, "# No /usr/local/cuda-* toolkit detected; pass --cuda /path/to/cuda", "# 未检测到 /usr/local/cuda-* 目录，请通过 --cuda 指定路径"))
            return 1
        print(render_cuda_env_snippet(target_dir, shell=args.shell), end="")
        return 0

    if args.cmd == "doctor":
        findings = run_diagnostics(snap)
        if args.html:
            hp = Path(args.html)
            hp.parent.mkdir(parents=True, exist_ok=True)
            hp.write_text(render_doctor_html(snap, findings, lang=lang), encoding="utf-8")
            print(pick(lang, f"Wrote offline HTML report: {hp}", f"已生成离线 HTML 报告：{hp}"))
            return 0
        if args.json:
            tag, uv_cmd, pip_cmd = recommend_pytorch_install(snap)
            print(
                json.dumps(
                    {
                        "version": __version__,
                        "system": snap.to_dict(),
                        "recommended_pytorch": {"cuda_tag": tag, "uv": uv_cmd, "pip": pip_cmd},
                        "findings": [f.to_dict(lang=lang) for f in findings],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        if args.markdown:
            print(render_doctor_markdown(snap, findings, lang=lang))
            return 0
        print(render_doctor_report(snap, findings, lang=lang))
        return 0

    return 0
