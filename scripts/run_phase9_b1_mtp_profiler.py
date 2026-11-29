"""Phase 9 B1: Official `mtp.safetensors` (DSpark) Speculative Baseline + `torch.profiler` Eager MoE Breakdown.

Runs under the exact locked Phase 8B 10-item protocol (`max_new_tokens=256`, `reasoning_effort="low"`,
`temperature=0.0`, BF16 eager PyTorch on Blackwell G4):
  1. `torch.profiler` + CUDA-event module breakdown for `loop=3` (`seq=1, 5, 8`), `loop=1` (`seq=1`),
     and official `mtp.safetensors` (DSpark `K=7`).
  2. Fresh same-GPU `loop=3` autoregressive baseline + official DSpark MTP sweep (`K in {3, 5, 7}`)
     on `thinkingmachines/TML-d24-varloop-research` (`c90921bd...`), with first-mismatch logit margins.
  3. Optional `--include-mini`: same-protocol official DSpark MTP (`K=7`) vs `loop=3` baseline on
     deployed `thinkingmachines/Inkling-2-Mini` (`c9d02830...`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loopbench.backends.transformers_backend import TransformersBackend, apply_loop_num_passes, clear_model_cache
from loopbench.config import load_config
from loopbench.speculative import compute_first_mismatch_logit_margin, verify_exact_equivalence
from loopbench.storage import atomic_write_text

LOCKED_10_ITEMS = [
    ("mathvista-0037-q1", "mathvista"),
    ("mathvista-0044-q1", "mathvista"),
    ("mathvista-0088-q1", "mathvista"),
    ("mathvista-0098-q1", "mathvista"),
    ("mathvista-0241-q1", "mathvista"),
    ("mathvista-0252-q1", "mathvista"),
    ("chartqa-000-q1", "chartqa"),
    ("chartqa-000-q2", "chartqa"),
    ("chartqa-001-q1", "chartqa"),
    ("chartqa-001-q2", "chartqa"),
]


def load_locked_10_items(mathvista_dir: Path, chartqa_dir: Path) -> list[dict[str, Any]]:
    mv = json.loads((mathvista_dir / "questions.json").read_text(encoding="utf-8"))
    cq = json.loads((chartqa_dir / "questions.json").read_text(encoding="utf-8"))
    mv_map = {q["question_id"]: (q, mathvista_dir) for q in mv["questions"]}
    cq_map = {q["question_id"]: (q, chartqa_dir) for q in cq["questions"]}
    items: list[dict[str, Any]] = []
    for qid, src in LOCKED_10_ITEMS:
        q, base_dir = mv_map[qid] if src == "mathvista" else cq_map[qid]
        items.append({
            "question_id": qid,
            "suite": q.get("metadata", {}).get("source", src),
            "image_path": str(base_dir / q["image_path"]),
            "prompt": q["prompt"],
        })
    return items


def _prepare_single_inputs(processor: Any, image_path: Path, prompt: str, reasoning_effort: str, device: Any) -> dict[str, Any]:
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": str(image_path)},
            {"type": "text", "text": prompt},
        ],
    }]
    inputs = processor.apply_chat_template(
        messages,
        reasoning_effort=reasoning_effort,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}


def _collect_env(model_id: str, revision: str) -> dict[str, Any]:
    import torch
    import transformers

    gpu = {}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu = {
            "device_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_vram_mb": round(props.total_memory / (1024 * 1024), 2),
            "cuda_runtime": torch.version.cuda,
        }
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": platform.platform(),
        "python": sys.version,
        "gpu": gpu,
        "packages": {"torch": torch.__version__, "transformers": transformers.__version__},
        "pinned_model_id": model_id,
        "pinned_model_revision": revision,
    }


def run_dspark_suite(
    model: Any,
    processor: Any,
    dspark: Any,
    items: list[dict[str, Any]],
    *,
    draft_ks: tuple[int, ...] = (3, 5, 7),
    max_new_tokens: int = 256,
    reasoning_effort: str = "low",
    target_passes: int = 3,
    n_margin_checks: int = 3,
) -> dict[str, Any]:
    import torch
    from loopbench.dspark_mtp import dspark_mtp_generate

    device = model.device
    tokenizer = getattr(processor, "tokenizer", processor)
    cfg_eos = getattr(getattr(model, "config", None), "eos_token_id", 200006)
    eos_id = int(cfg_eos[0]) if isinstance(cfg_eos, (list, tuple)) else int(cfg_eos)

    # 1. Fresh same-GPU `loop=3` baselines
    baselines: dict[str, dict[str, Any]] = {}
    for item in items:
        inputs = _prepare_single_inputs(processor, Path(item["image_path"]), item["prompt"], reasoning_effort, device)
        in_len = int(inputs["input_ids"].shape[-1])
        apply_loop_num_passes(model, target_passes)
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        torch.cuda.synchronize(device)
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out_ids[0][in_len:].detach().cpu().tolist()
        baselines[item["question_id"]] = {
            "question_id": item["question_id"],
            "suite": item["suite"],
            "gen_ids": gen_ids,
            "n_tokens": len(gen_ids),
            "baseline_e2e_ms": round(e2e_ms, 2),
            "baseline_ms_per_tok": round(e2e_ms / max(1, len(gen_ids)), 2),
        }
        print(f"B1_BASELINE {item['question_id']}: n_tok={len(gen_ids)} e2e={e2e_ms:.1f}ms ({e2e_ms/max(1,len(gen_ids)):.1f}ms/tok)", flush=True)

    # 2. Sweep DSpark K
    all_runs: list[dict[str, Any]] = []
    sweep_summary: list[dict[str, Any]] = []
    margin_checks: list[dict[str, Any]] = []

    for k in draft_ks:
        k_rows: list[dict[str, Any]] = []
        for item in items:
            qid = item["question_id"]
            base = baselines[qid]
            inputs = _prepare_single_inputs(processor, Path(item["image_path"]), item["prompt"], reasoning_effort, device)
            torch.cuda.empty_cache()
            res = dspark_mtp_generate(
                model,
                dspark,
                inputs,
                tokenizer=tokenizer,
                target_passes=target_passes,
                draft_k=k,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_id,
            )
            eq = verify_exact_equivalence(res["generated_ids"], base["gen_ids"])
            speedup = base["baseline_e2e_ms"] / max(1.0, res["e2e_ms"])
            if k == max(draft_ks) and (not eq["exact_match"]) and len(margin_checks) < n_margin_checks:
                mm = compute_first_mismatch_logit_margin(
                    model, inputs, base["gen_ids"], res["generated_ids"], eq["first_mismatch_idx"], target_passes=target_passes
                )
                margin_checks.append({"question_id": qid, "draft_k": k, **mm})

            rec = {
                "question_id": qid,
                "suite": item["suite"],
                "draft_k": k,
                "baseline_e2e_ms": base["baseline_e2e_ms"],
                "baseline_n_tokens": base["n_tokens"],
                "speedup_vs_loop3": round(speedup, 4),
                **eq,
                **{rk: rv for rk, rv in res.items() if rk != "generated_ids"},
            }
            k_rows.append(rec)
            all_runs.append(rec)
            print(
                f"B1_DSPARK K={k} {qid}: speedup={speedup:.2f}x acc={res['acceptance_rate']*100:.1f}% "
                f"tok/rnd={res['mean_tokens_per_verify_round']:.2f} exact={eq['exact_match']} "
                f"(draft={res['draft_ms']:.0f}ms verify={res['verify_ms']:.0f}ms inj={res['inject_ms']:.0f}ms e2e={res['e2e_ms']:.0f}ms)",
                flush=True,
            )

        tot_base_ms = sum(r["baseline_e2e_ms"] for r in k_rows)
        tot_spec_ms = sum(r["e2e_ms"] for r in k_rows)
        th_d = sum(r["thinking_drafted"] for r in k_rows)
        th_a = sum(r["thinking_accepted"] for r in k_rows)
        an_d = sum(r["answer_drafted"] for r in k_rows)
        an_a = sum(r["answer_accepted"] for r in k_rows)
        sweep_summary.append({
            "draft_k": k,
            "n_items": len(k_rows),
            "exact_match_rate": round(sum(r["exact_match"] for r in k_rows) / max(1, len(k_rows)), 4),
            "mean_speedup_vs_loop3": round(tot_base_ms / max(1.0, tot_spec_ms), 4),
            "mean_acceptance_rate": round(sum(r["total_accepted"] for r in k_rows) / max(1, sum(r["total_drafted"] for r in k_rows)), 4),
            "mean_tokens_per_verify_round": round(float(np.mean([r["mean_tokens_per_verify_round"] for r in k_rows])), 3),
            "thinking_acceptance_rate": round(th_a / th_d, 4) if th_d else None,
            "answer_acceptance_rate": round(an_a / an_d, 4) if an_d else None,
            "total_baseline_s": round(tot_base_ms / 1000.0, 2),
            "total_spec_s": round(tot_spec_ms / 1000.0, 2),
            "total_prefill_s": round(sum(r["prefill_ms"] for r in k_rows) / 1000.0, 2),
            "total_inject_s": round(sum(r["inject_ms"] for r in k_rows) / 1000.0, 2),
            "total_draft_s": round(sum(r["draft_ms"] for r in k_rows) / 1000.0, 2),
            "total_verify_s": round(sum(r["verify_ms"] for r in k_rows) / 1000.0, 2),
            "total_rollback_s": round(sum(r["rollback_ms"] for r in k_rows) / 1000.0, 2),
            "max_peak_vram_mb": max((r["peak_vram_mb"] or 0.0) for r in k_rows),
        })

    return {
        "sweep_summary": sweep_summary,
        "mismatch_margin_checks": margin_checks,
        "runs": all_runs,
    }


def render_b1_figure(payload: dict[str, Any], out_path: Path) -> None:
    varloop = payload.get("varloop_dspark", {})
    sweep = varloop.get("sweep_summary") or []
    prof = payload.get("profiler_breakdown") or {}
    if not sweep:
        return

    with matplotlib.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5}):
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=150)
        ax1, ax2 = axes[0], axes[1]

        ks = [r["draft_k"] for r in sweep]
        sp = [r["mean_speedup_vs_loop3"] for r in sweep]
        tpr = [r["mean_tokens_per_verify_round"] for r in sweep]
        ax1.plot(ks, sp, "-o", color="#2E75B6", linewidth=2.4, markersize=8, label="Official DSpark MTP (varloop)")
        mini_sw = (payload.get("mini_dspark") or {}).get("sweep_summary") or []
        if mini_sw:
            ax1.scatter(
                [r["draft_k"] for r in mini_sw],
                [r["mean_speedup_vs_loop3"] for r in mini_sw],
                marker="D", s=75, color="#70AD47", zorder=5, label="Official DSpark MTP (Inkling-2-Mini)",
            )
        ax1.axhline(1.0, color="#666", linestyle="--", linewidth=1.1, label="Naive loop=3 (1.00×)")
        ax1.axhline(1.077, color="#C00000", linestyle=":", linewidth=1.3, label="Phase 8B Zero-Train 1→3 (1.08×)")
        for x, y, t in zip(ks, sp, tpr):
            ax1.annotate(f"{y:.2f}×\n({t:.2f} tok/rnd)", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, fontweight="bold")
        ax1.set_xlabel("DSpark Draft Horizon K (block_size = K + 1)")
        ax1.set_ylabel("E2E Wall Speedup vs Naive loop=3 (×)")
        ax1.set_xticks(ks)
        ax1.set_ylim(0.5, max(sp + [2.0]) * 1.25)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="lower right", fontsize=8.0, frameon=True)
        ax1.set_title("A. Official mtp.safetensors (DSpark) Speedup", fontweight="bold")

        regimes = ["loop3_decode_seq1", "loop3_verify_seq5", "loop3_verify_seq8", "loop1_draft_seq1", "dspark_mtp_draft_k7"]
        avail = [r for r in regimes if r in prof]
        labels = [
            "L3 Dec\n(seq=1)",
            "L3 Ver\n(seq=5)",
            "L3 Ver\n(seq=8)",
            "L1 Draft\n(24L, 1tok)",
            "DSpark\n(3L, 7tok)",
        ][: len(avail)]
        cuda_ms = [prof[r]["total_self_cuda_ms_per_iter"] for r in avail]
        uniq_exp = [prof[r].get("mean_unique_experts_per_layer") for r in avail]
        colors = ["#2E75B6", "#ED7D31", "#C00000", "#5B9BD5", "#70AD47"][: len(avail)]
        xs = np.arange(len(avail))
        ax2.bar(xs, cuda_ms, color=colors, edgecolor="#222", width=0.58)
        for x, c, ue in zip(xs, cuda_ms, uniq_exp):
            txt = f"{c:.1f}ms\n({ue:.1f} exp/L)" if ue is not None else f"{c:.1f}ms\n(dense)"
            ax2.text(x, c + 1.8, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax2.set_xticks(xs, labels, fontsize=8.0)
        ax2.set_ylabel("Pure CUDA Kernel Time per Step (ms)")
        ax2.set_ylim(0, max(cuda_ms + [110.0]) * 1.22)
        ax2.grid(axis="y", alpha=0.3)
        ax2.set_title("B. torch.profiler CUDA Kernel Time & MoE Fan-Out", fontweight="bold")

        fig.suptitle("LoopBench Phase 9 B1: Official DSpark MTP Baseline & Eager MoE Profiler (Blackwell G4)", fontweight="bold", fontsize=11.0)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out_path, metadata={"Software": "LoopBench"})
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Phase 9 B1: Official DSpark MTP + torch.profiler")
    ap.add_argument("--config", default=str(ROOT / "configs/phase7_mathvista.yaml"))
    ap.add_argument("--mini-config", default=str(ROOT / "configs/phase8_mini_mathvista.yaml"))
    ap.add_argument("--mathvista-dir", default=str(ROOT / "data/mathvista_hard83"))
    ap.add_argument("--chartqa-dir", default=str(ROOT / "data/chartqa80"))
    ap.add_argument("--out", default=str(ROOT / "runs/phase9_spec"))
    ap.add_argument("--draft-ks", default="3,5,7")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--profile-iters", type=int, default=8)
    ap.add_argument("--include-mini", action="store_true")
    ap.add_argument("--mini-only", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / ("phase9_b1_mini_summary.json" if args.mini_only else "phase9_b1_summary.json")
    if args.report_only:
        payload = json.loads(summary_p.read_text(encoding="utf-8"))
        render_b1_figure(payload, out_dir / "phase9_b1_mtp_profiler.png")
        print("PHASE9_B1_FIGURE_RENDERED", flush=True)
        return

    from loopbench.data.holdout import build_chartqa_holdout
    from loopbench.data.mathvista import build_mathvista_hard_holdout
    from loopbench.dspark_mtp import DSparkMTPDraftModel, profile_eager_decode_breakdown

    mv_dir = Path(args.mathvista_dir)
    cq_dir = Path(args.chartqa_dir)
    if not (mv_dir / "questions.json").is_file():
        build_mathvista_hard_holdout(mv_dir)
    if not (cq_dir / "questions.json").is_file():
        build_chartqa_holdout(cq_dir, seed=20261125, n_images=40)

    items = load_locked_10_items(mv_dir, cq_dir)
    ks = tuple(int(x.strip()) for x in args.draft_ks.split(",") if x.strip())
    backend = TransformersBackend()

    if args.mini_only:
        mini_cfg = load_config(args.mini_config)
        m_model, m_proc, _, _ = backend._get_model_and_processor(mini_cfg)
        m_dspark, m_load = DSparkMTPDraftModel.from_pretrained_mtp(m_model, mini_cfg["model_id"], mini_cfg["model_revision"])
        print(f"B1_MINI_DSPARK_LOADED: {m_load['loaded_tensors']} tensors in {m_load['load_s']}s", flush=True)
        mini_res = run_dspark_suite(m_model, m_proc, m_dspark, items, draft_ks=ks, max_new_tokens=args.max_new_tokens)
        payload = {
            "environment": _collect_env(mini_cfg["model_id"], mini_cfg["model_revision"]),
            "mini_model_id": mini_cfg["model_id"],
            "mini_model_revision": mini_cfg["model_revision"],
            "mini_dspark_load_info": m_load,
            "mini_dspark": mini_res,
        }
        atomic_write_text(summary_p, json.dumps(payload, indent=2) + "\n")
        print("PHASE9_B1_MINI_DONE", flush=True)
        return

    cfg = load_config(args.config)
    model, processor, _, _ = backend._get_model_and_processor(cfg)
    dspark, dspark_load = DSparkMTPDraftModel.from_pretrained_mtp(model, cfg["model_id"], cfg["model_revision"])
    print(f"B1_DSPARK_LOADED: {dspark_load['loaded_tensors']} tensors in {dspark_load['load_s']}s", flush=True)

    # 1. Profiler breakdown on first MathVista item
    prof_inputs = _prepare_single_inputs(processor, Path(items[0]["image_path"]), items[0]["prompt"], "low", model.device)
    prof_res = profile_eager_decode_breakdown(model, prof_inputs, dspark_draft=dspark, n_iters=args.profile_iters)
    atomic_write_text(out_dir / "phase9_profiler.json", json.dumps(prof_res, indent=2) + "\n")
    for rk, rv in prof_res.items():
        print(
            f"B1_PROF {rk}: wall={rv['wall_ms_per_iter']}ms cuda={rv['total_self_cuda_ms_per_iter']}ms "
            f"host_gap={rv['estimated_host_launch_gap_ms']}ms uniq_exp={rv.get('mean_unique_experts_per_layer')}",
            flush=True,
        )

    # 2. Official DSpark MTP sweep on TML-d24-varloop-research
    varloop_res = run_dspark_suite(model, processor, dspark, items, draft_ks=ks, max_new_tokens=args.max_new_tokens)

    payload: dict[str, Any] = {
        "environment": _collect_env(cfg["model_id"], cfg["model_revision"]),
        "dspark_load_info": dspark_load,
        "profiler_breakdown": prof_res,
        "varloop_dspark": varloop_res,
    }

    # 3. Optional official Inkling-2-Mini DSpark comparison (K=7)
    if args.include_mini:
        import gc
        import torch

        del dspark, model, processor
        clear_model_cache()
        gc.collect()
        torch.cuda.empty_cache()

        mini_cfg = load_config(args.mini_config)
        m_model, m_proc, _, _ = backend._get_model_and_processor(mini_cfg)
        m_dspark, m_load = DSparkMTPDraftModel.from_pretrained_mtp(m_model, mini_cfg["model_id"], mini_cfg["model_revision"])
        print(f"B1_MINI_DSPARK_LOADED: {m_load['loaded_tensors']} tensors in {m_load['load_s']}s", flush=True)
        mini_res = run_dspark_suite(m_model, m_proc, m_dspark, items, draft_ks=(7,), max_new_tokens=args.max_new_tokens)
        payload["mini_model_id"] = mini_cfg["model_id"]
        payload["mini_model_revision"] = mini_cfg["model_revision"]
        payload["mini_dspark_load_info"] = m_load
        payload["mini_dspark"] = mini_res

    atomic_write_text(summary_p, json.dumps(payload, indent=2) + "\n")
    render_b1_figure(payload, out_dir / "phase9_b1_mtp_profiler.png")
    print("PHASE9_B1_DONE", flush=True)


if __name__ == "__main__":
    main()
