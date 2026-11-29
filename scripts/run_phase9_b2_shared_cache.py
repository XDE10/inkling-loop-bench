"""Phase 9 B2: Zero-Training Prelude + Pass-1 Shared-Cache Self-Speculative Benchmark.

Runs under the exact locked Phase 8B 10-item protocol (`max_new_tokens=256`, `reasoning_effort="low"`,
`temperature=0.0`, BF16 eager PyTorch on Blackwell G4):
  1. Forward-Equivalence Gate: verifies split Prelude+Pass1 -> Pass2..3+Verify Coda matches stock
     `Inkling2LoopForConditionalGeneration.forward` on prefill + 5 decode steps.
  2. Fresh same-GPU `loop=3` baseline + same-GPU Phase 8B separate-cache (`K=4`) anchor control.
  3. B2 Prelude+Pass-1 shared-cache sweep (`K in {2, 4, 6, 8}`) with exact latency breakdown
     (`prefill`, `draft`, `verify_tail_p1`, `verify_p23_coda`, `draft_coda_catchup`, `rollback`),
     cache layer count (`54` vs `72`), peak VRAM, and first-mismatch logit-margin checks.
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

from loopbench.backends.transformers_backend import TransformersBackend, apply_loop_num_passes
from loopbench.config import load_config
from loopbench.shared_cache_spec import shared_cache_speculative_generate, verify_shared_forward_equivalence
from loopbench.speculative import (
    compute_first_mismatch_logit_margin,
    speculative_loop_generate,
    verify_exact_equivalence,
)
from loopbench.storage import atomic_write_text
from run_phase9_b1_mtp_profiler import _collect_env, _prepare_single_inputs, load_locked_10_items


def render_b2_figure(payload: dict[str, Any], out_path: Path) -> None:
    sweep = payload.get("sweep_summary") or []
    if not sweep:
        return
    p8b_anchor = payload.get("phase8b_separate_cache_anchor") or {}

    with matplotlib.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5}):
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=150)
        ax1, ax2 = axes[0], axes[1]

        ks = [r["draft_k"] for r in sweep]
        sp = [r["mean_speedup_vs_loop3"] for r in sweep]
        tpr = [r["mean_tokens_per_verify_round"] for r in sweep]

        ax1.plot(ks, sp, "-o", color="#2E75B6", linewidth=2.4, markersize=8, label="B2 Shared Prelude+Pass-1 (54 cache layers)")
        if p8b_anchor.get("mean_speedup_vs_loop3"):
            ax1.scatter(
                [p8b_anchor.get("draft_k", 4)],
                [p8b_anchor["mean_speedup_vs_loop3"]],
                marker="s", s=85, color="#C00000", zorder=5,
                label=f"Same-GPU Phase 8B Separate-Cache K=4 ({p8b_anchor['mean_speedup_vs_loop3']:.3f}×, 72 layers)",
            )
        ax1.axhline(1.0, color="#666", linestyle="--", linewidth=1.1, label="Naive loop=3 (1.00×)")
        for x, y, t in zip(ks, sp, tpr):
            ax1.annotate(f"{y:.3f}×\n({t:.2f} tok/rnd)", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, fontweight="bold")
        ax1.set_xlabel("Draft Horizon K")
        ax1.set_ylabel("E2E Wall Speedup vs Naive loop=3 (×)")
        ax1.set_xticks(ks)
        ax1.set_ylim(0.85, max(sp + [1.4]) * 1.18)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="lower right", fontsize=7.8, frameon=True)
        ax1.set_title("A. Shared-Cache vs Separate-Cache E2E Speedup", fontweight="bold")

        xs = np.arange(len(ks))
        d_s = [r["total_draft_s"] for r in sweep]
        vt_s = [r["total_verify_tail_p1_s"] for r in sweep]
        vc_s = [r["total_verify_p23_coda_s"] for r in sweep]
        ot_s = [r["total_prefill_s"] + r["total_draft_coda_catchup_s"] + r["total_rollback_s"] for r in sweep]
        ax2.bar(xs, d_s, color="#2E75B6", edgecolor="#222", label="Draft (24L × K)")
        ax2.bar(xs, vt_s, bottom=d_s, color="#F4B183", edgecolor="#222", label="Verify Tail P1 (18L × 1 tok)")
        b2 = [a + b for a, b in zip(d_s, vt_s)]
        ax2.bar(xs, vc_s, bottom=b2, color="#ED7D31", edgecolor="#222", label="Verify Pass 2–3 + Coda (30L × K+1)")
        b3 = [a + b for a, b in zip(b2, vc_s)]
        ax2.bar(xs, ot_s, bottom=b3, color="#A5A5A5", edgecolor="#222", label="Prefill + Catchup + Rollback")
        if sweep:
            ax2.axhline(sweep[0]["total_baseline_s"], color="#C00000", linestyle="--", linewidth=1.2, label=f"Naive loop=3 ({sweep[0]['total_baseline_s']:.1f}s)")
        ax2.set_xticks(xs, [f"K={k}" for k in ks])
        ax2.set_ylabel("Total Wall Time across 10 Items (s)")
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(loc="upper right", fontsize=7.5, frameon=True)
        ax2.set_title("B. Phase 9 B2 Wall-Time Decomposition", fontweight="bold")

        fig.suptitle("LoopBench Phase 9 B2: Zero-Training Prelude + Pass-1 Shared-Cache Self-Speculative Decoding", fontweight="bold", fontsize=11.0)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out_path, metadata={"Software": "LoopBench"})
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Phase 9 B2: Prelude + Pass-1 Shared-Cache Self-Speculative")
    ap.add_argument("--config", default=str(ROOT / "configs/phase7_mathvista.yaml"))
    ap.add_argument("--mathvista-dir", default=str(ROOT / "data/mathvista_hard83"))
    ap.add_argument("--chartqa-dir", default=str(ROOT / "data/chartqa80"))
    ap.add_argument("--out", default=str(ROOT / "runs/phase9_spec"))
    ap.add_argument("--draft-ks", default="2,4,6,8")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / "phase9_b2_summary.json"
    if args.report_only:
        payload = json.loads(summary_p.read_text(encoding="utf-8"))
        render_b2_figure(payload, out_dir / "phase9_b2_shared_cache.png")
        print("PHASE9_B2_FIGURE_RENDERED", flush=True)
        return

    import torch

    from loopbench.data.holdout import build_chartqa_holdout
    from loopbench.data.mathvista import build_mathvista_hard_holdout

    cfg = load_config(args.config)
    mv_dir = Path(args.mathvista_dir)
    cq_dir = Path(args.chartqa_dir)
    if not (mv_dir / "questions.json").is_file():
        build_mathvista_hard_holdout(mv_dir)
    if not (cq_dir / "questions.json").is_file():
        build_chartqa_holdout(cq_dir, seed=20261125, n_images=40)
    items = load_locked_10_items(mv_dir, cq_dir)
    ks = tuple(int(x.strip()) for x in args.draft_ks.split(",") if x.strip())

    backend = TransformersBackend()
    model, processor, _, _ = backend._get_model_and_processor(cfg)
    device = model.device
    tokenizer = getattr(processor, "tokenizer", processor)
    cfg_eos = getattr(getattr(model, "config", None), "eos_token_id", 200006)
    eos_id = int(cfg_eos[0]) if isinstance(cfg_eos, (list, tuple)) else int(cfg_eos)

    # 1. Strict Split-Forward Equivalence Gate
    gate_inputs = _prepare_single_inputs(processor, Path(items[0]["image_path"]), items[0]["prompt"], "low", device)
    eq_gate = verify_shared_forward_equivalence(model, gate_inputs, target_passes=3, n_decode_steps=5)
    print(f"B2_EQUIV_GATE: {eq_gate}", flush=True)
    if not eq_gate["all_top1_match"] or eq_gate["max_diff_overall"] > 0.05:
        raise RuntimeError(f"B2 forward equivalence gate failed: {eq_gate}")

    # 2. Fresh same-GPU `loop=3` baselines
    baselines: dict[str, dict[str, Any]] = {}
    for item in items:
        inputs = _prepare_single_inputs(processor, Path(item["image_path"]), item["prompt"], "low", device)
        in_len = int(inputs["input_ids"].shape[-1])
        apply_loop_num_passes(model, 3)
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
        torch.cuda.synchronize(device)
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out_ids[0][in_len:].detach().cpu().tolist()
        baselines[item["question_id"]] = {
            "question_id": item["question_id"],
            "suite": item["suite"],
            "gen_ids": gen_ids,
            "n_tokens": len(gen_ids),
            "baseline_e2e_ms": round(e2e_ms, 2),
        }
        print(f"B2_BASELINE {item['question_id']}: n_tok={len(gen_ids)} e2e={e2e_ms:.1f}ms ({e2e_ms/max(1,len(gen_ids)):.1f}ms/tok)", flush=True)

    # 3. Same-GPU Phase 8B Separate-Cache Anchor (`K=4`) for direct apples-to-apples delta
    p8b_rows: list[dict[str, Any]] = []
    for item in items:
        qid = item["question_id"]
        base = baselines[qid]
        inputs = _prepare_single_inputs(processor, Path(item["image_path"]), item["prompt"], "low", device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        res = speculative_loop_generate(
            model, inputs, tokenizer=tokenizer, draft_passes=1, target_passes=3, draft_k=4,
            max_new_tokens=args.max_new_tokens, eos_token_id=eos_id, use_native_crop=True,
        )
        pk = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
        p8b_rows.append({
            "question_id": qid,
            "baseline_e2e_ms": base["baseline_e2e_ms"],
            "e2e_ms": res["e2e_ms"],
            "prefill_ms": res["prefill_ms"],
            "draft_ms": res["draft_ms"],
            "verify_ms": res["verify_ms"],
            "rollback_ms": res["rollback_ms"],
            "acceptance_rate": res["acceptance_rate"],
            "total_accepted": res["total_accepted"],
            "total_drafted": res["total_drafted"],
            "peak_vram_mb": pk,
        })
    p8b_tot_base = sum(r["baseline_e2e_ms"] for r in p8b_rows)
    p8b_tot_spec = sum(r["e2e_ms"] for r in p8b_rows)
    p8b_anchor = {
        "draft_k": 4,
        "active_cache_layers": 72,
        "mean_speedup_vs_loop3": round(p8b_tot_base / max(1.0, p8b_tot_spec), 4),
        "mean_acceptance_rate": round(sum(r["total_accepted"] for r in p8b_rows) / max(1, sum(r["total_drafted"] for r in p8b_rows)), 4),
        "total_baseline_s": round(p8b_tot_base / 1000.0, 2),
        "total_spec_s": round(p8b_tot_spec / 1000.0, 2),
        "total_prefill_s": round(sum(r["prefill_ms"] for r in p8b_rows) / 1000.0, 2),
        "total_draft_s": round(sum(r["draft_ms"] for r in p8b_rows) / 1000.0, 2),
        "total_verify_s": round(sum(r["verify_ms"] for r in p8b_rows) / 1000.0, 2),
        "total_rollback_s": round(sum(r["rollback_ms"] for r in p8b_rows) / 1000.0, 2),
        "max_peak_vram_mb": max(r["peak_vram_mb"] for r in p8b_rows),
    }
    print(f"B2_SAME_GPU_P8B_ANCHOR K=4: {p8b_anchor}", flush=True)

    # 4. B2 Shared-Cache Sweep
    all_runs: list[dict[str, Any]] = []
    sweep_summary: list[dict[str, Any]] = []
    margin_checks: list[dict[str, Any]] = []

    for k in ks:
        k_rows: list[dict[str, Any]] = []
        for item in items:
            qid = item["question_id"]
            base = baselines[qid]
            inputs = _prepare_single_inputs(processor, Path(item["image_path"]), item["prompt"], "low", device)
            torch.cuda.empty_cache()
            res = shared_cache_speculative_generate(
                model, inputs, tokenizer=tokenizer, target_passes=3, draft_k=k,
                max_new_tokens=args.max_new_tokens, eos_token_id=eos_id,
            )
            eq = verify_exact_equivalence(res["generated_ids"], base["gen_ids"])
            speedup = base["baseline_e2e_ms"] / max(1.0, res["e2e_ms"])
            if k == 4 and (not eq["exact_match"]) and len(margin_checks) < 3:
                mm = compute_first_mismatch_logit_margin(
                    model, inputs, base["gen_ids"], res["generated_ids"], eq["first_mismatch_idx"], target_passes=3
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
                f"B2_SHARED K={k} {qid}: speedup={speedup:.3f}x acc={res['acceptance_rate']*100:.1f}% "
                f"tok/rnd={res['mean_tokens_per_verify_round']:.2f} exact={eq['exact_match']} "
                f"(draft={res['draft_ms']:.0f}ms tailP1={res['verify_tail_p1_ms']:.0f}ms p23Coda={res['verify_p23_coda_ms']:.0f}ms e2e={res['e2e_ms']:.0f}ms)",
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
            "active_cache_layers": 54,
            "exact_match_rate": round(sum(r["exact_match"] for r in k_rows) / max(1, len(k_rows)), 4),
            "mean_speedup_vs_loop3": round(tot_base_ms / max(1.0, tot_spec_ms), 4),
            "mean_acceptance_rate": round(sum(r["total_accepted"] for r in k_rows) / max(1, sum(r["total_drafted"] for r in k_rows)), 4),
            "mean_tokens_per_verify_round": round(float(np.mean([r["mean_tokens_per_verify_round"] for r in k_rows])), 3),
            "thinking_acceptance_rate": round(th_a / th_d, 4) if th_d else None,
            "answer_acceptance_rate": round(an_a / an_d, 4) if an_d else None,
            "total_baseline_s": round(tot_base_ms / 1000.0, 2),
            "total_spec_s": round(tot_spec_ms / 1000.0, 2),
            "total_prefill_s": round(sum(r["prefill_ms"] for r in k_rows) / 1000.0, 2),
            "total_draft_s": round(sum(r["draft_ms"] for r in k_rows) / 1000.0, 2),
            "total_verify_s": round(sum(r["verify_ms"] for r in k_rows) / 1000.0, 2),
            "total_verify_tail_p1_s": round(sum(r["verify_tail_p1_ms"] for r in k_rows) / 1000.0, 2),
            "total_verify_p23_coda_s": round(sum(r["verify_p23_coda_ms"] for r in k_rows) / 1000.0, 2),
            "total_draft_coda_catchup_s": round(sum(r["draft_coda_catchup_ms"] for r in k_rows) / 1000.0, 2),
            "total_rollback_s": round(sum(r["rollback_ms"] for r in k_rows) / 1000.0, 2),
            "max_peak_vram_mb": max((r["peak_vram_mb"] or 0.0) for r in k_rows),
        })

    payload = {
        "environment": _collect_env(cfg["model_id"], cfg["model_revision"]),
        "forward_equivalence_gate": eq_gate,
        "phase8b_separate_cache_anchor": p8b_anchor,
        "sweep_summary": sweep_summary,
        "mismatch_margin_checks": margin_checks,
        "runs": all_runs,
    }
    atomic_write_text(summary_p, json.dumps(payload, indent=2) + "\n")
    render_b2_figure(payload, out_dir / "phase9_b2_shared_cache.png")
    print("PHASE9_B2_DONE", flush=True)


if __name__ == "__main__":
    main()
