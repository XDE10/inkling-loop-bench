"""Unified one-click CLI for LoopBench (`loopbench <command>`).

Provides zero-hardcoding entry points for both CPU verification and GPU reproduction:
  - `loopbench doctor`        : inspect Python/PyTorch/Transformers/CUDA/VRAM readiness
  - `loopbench quickstart`    : ~3s zero-GPU end-to-end smoke run into `runs/quickstart`
  - `loopbench prepare-data`  : deterministically materialize MathVista-Hard-83 & ChartQA-80
  - `loopbench run <suite>`   : one-command GPU reproduction with automatic dataset setup
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


def find_repo_root() -> Path:
    """Resolve repository root relative to package location or current working directory."""
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "configs").is_dir() and (pkg_root / "scripts").is_dir():
        return pkg_root
    cwd = Path.cwd().resolve()
    if (cwd / "configs").is_dir() and (cwd / "scripts").is_dir():
        return cwd
    return pkg_root


def ensure_dataset(suite: str, data_dir: Path) -> Path:
    """Deterministically materialize `mathvista` or `chartqa` if not already present."""
    if suite == "mathvista":
        target = data_dir / "mathvista_hard83"
        if not (target / "questions.json").is_file():
            from .data.mathvista import build_mathvista_hard_holdout

            print(f"[loopbench] Materializing MathVista-Hard-83 -> {target}", flush=True)
            build_mathvista_hard_holdout(target)
        return target
    if suite == "chartqa":
        target = data_dir / "chartqa80"
        if not (target / "questions.json").is_file():
            from .data.holdout import build_chartqa_holdout

            print(f"[loopbench] Materializing ChartQA-80 -> {target}", flush=True)
            build_chartqa_holdout(target, seed=20261125, n_images=40)
        return target
    raise ValueError(f"Unknown dataset suite: {suite!r}")


def cmd_doctor(_args: argparse.Namespace) -> int:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "repo_root": str(find_repo_root()),
        "packages": {},
        "cuda_available": False,
        "gpu": None,
        "recommended_mode": "cpu_quickstart",
    }
    for pkg in ("numpy", "PIL", "matplotlib", "yaml", "pytest", "torch", "transformers", "accelerate", "safetensors", "pyarrow"):
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            info["packages"][pkg] = None
        else:
            try:
                mod = __import__(pkg)
                info["packages"][pkg] = getattr(mod, "__version__", "installed")
            except Exception as e:
                info["packages"][pkg] = f"error:{type(e).__name__}"

    if info["packages"].get("torch"):
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024 ** 3), 2)
            info["cuda_available"] = True
            info["gpu"] = {"name": props.name, "vram_gb": vram_gb, "cuda": torch.version.cuda}
            info["recommended_mode"] = "full_gpu_bf16" if vram_gb >= 64.0 else "gpu_vram_limited"

    print(json.dumps(info, indent=2))
    if info["recommended_mode"] == "full_gpu_bf16":
        print("\n[OK] >=64 GB GPU detected. Ready for one-click GPU runs:")
        print("     loopbench run b1 --include-mini")
        print("     loopbench run b2")
    elif info["recommended_mode"] == "gpu_vram_limited":
        print("\n[NOTE] <64 GB GPU detected. Stock HF BF16 fallback needs ~51-57 GB VRAM.")
        print("       Run CPU verification anytime: loopbench quickstart && pytest")
    else:
        print("\n[OK] CPU environment ready. Run zero-GPU end-to-end verification:")
        print("     loopbench quickstart && pytest")
    return 0


def cmd_quickstart(args: argparse.Namespace) -> int:
    from .config import load_config
    from .data.generate import generate_dataset
    from .data.validate import validate_dataset
    from .report import build_report
    from .runner import run

    root = find_repo_root()
    out = Path(args.out).resolve()
    ds = out / "dataset"
    ds.mkdir(parents=True, exist_ok=True)

    n_per_type = int(args.n_per_type)
    generate_dataset(ds, seed=int(args.seed), n_per_type=n_per_type)
    val = validate_dataset(ds, expected_images=n_per_type * 2, expected_questions=n_per_type * 4)
    cfg = load_config(root / "configs/mock.yaml")
    res = run(cfg, ds, out / "results.jsonl")
    rep = build_report(out / "results.jsonl", out / "report")
    print(json.dumps({"output_dir": str(out), "dataset_valid": val, "run": res, "report": rep}, indent=2))
    print(f"\n[OK] Quickstart complete! Artifacts written to {out}")
    return 0


def cmd_prepare_data(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).resolve()
    suites = ["mathvista", "chartqa"] if args.suite == "all" else [args.suite]
    paths = {s: str(ensure_dataset(s, data_dir)) for s in suites}
    print(json.dumps({"prepared": paths}, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    root = find_repo_root()
    scripts = {
        "b1": "scripts/run_phase9_b1_mtp_profiler.py",
        "b2": "scripts/run_phase9_b2_shared_cache.py",
        "mini": "scripts/run_phase8_mini_eval.py",
        "spec": "scripts/run_phase8_speculative.py",
        "probes": "scripts/run_phase8_probes.py",
        "systems": "scripts/run_phase7_gpu_systems.py",
        "mathvista": "scripts/run_phase7_mathvista.py",
        "smoke48": "scripts/run_phase3_smoke48.py",
        "synth240": "scripts/run_phase4_synth240.py",
        "phase5": "scripts/run_phase5_suite.py",
        "phase2": "scripts/run_phase2_colab_suite.py",
    }
    script_path = root / scripts[args.suite]
    if not script_path.is_file():
        raise FileNotFoundError(f"Runner script not found: {script_path}")

    cmd = [sys.executable, str(script_path), *args.extra]
    print(f"[loopbench] Running: {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, cwd=str(root))


def cmd_route_prefill(args: argparse.Namespace) -> int:
    from .prefill_router import load_guarded_router, run_guarded_request

    config, policy = load_guarded_router(args.policy)
    result = run_guarded_request(args.image, args.prompt, args.source, config, policy,
                                 classify_only=args.classify_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="loopbench",
        description="LoopBench: Causal multimodal & speculative-decoding benchmark for looped MoE models.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect Python/PyTorch/CUDA/VRAM environment readiness")
    p_doc.set_defaults(func=cmd_doctor)

    p_qs = sub.add_parser("quickstart", help="Run zero-GPU end-to-end mock pipeline (~3s)")
    p_qs.add_argument("--out", default="runs/quickstart", help="Output directory (default: runs/quickstart)")
    p_qs.add_argument("--n-per-type", type=int, default=4, help="Synthetic images per category (default: 4)")
    p_qs.add_argument("--seed", type=int, default=20261123)
    p_qs.set_defaults(func=cmd_quickstart)

    p_pd = sub.add_parser("prepare-data", help="Deterministically materialize MathVista-Hard-83 & ChartQA-80")
    p_pd.add_argument("--suite", choices=["all", "mathvista", "chartqa"], default="all")
    p_pd.add_argument("--data-dir", default="data", help="Target data directory (default: data)")
    p_pd.set_defaults(func=cmd_prepare_data)

    p_router = sub.add_parser("route-prefill", help="Choose Inkling depth from a validated router policy")
    p_router.add_argument("--policy", type=Path, required=True, help="Frozen Inkling prefill v2 policy artifact")
    p_router.add_argument("--image", type=Path, required=True)
    p_router.add_argument("--prompt", required=True)
    p_router.add_argument("--source", default="unknown",
                          help="Calibrated source: mathvision or chartqa (unknown uses 3 passes)")
    p_router.add_argument("--classify-only", action="store_true", help="Return depth without generating an answer")
    p_router.set_defaults(func=cmd_route_prefill)

    p_run = sub.add_parser("run", help="Run a LoopBench GPU suite (passes extra flags through)")
    p_run.add_argument(
        "suite",
        choices=["b1", "b2", "mini", "spec", "probes", "systems", "mathvista", "smoke48", "synth240", "phase5", "phase2"],
    )
    p_run.add_argument("extra", nargs=argparse.REMAINDER, help="Extra arguments forwarded to the runner script")
    p_run.set_defaults(func=cmd_run)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
