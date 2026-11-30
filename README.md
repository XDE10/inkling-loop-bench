<div align="center">

# LoopBench

**Measuring Accuracy–Latency–Memory Trade-offs of Latent Looping, Explicit Reasoning, and Speculative Decoding in Multimodal Looped-MoE Models**

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Transformers-5.24%2B-FFD21E.svg" alt="Transformers 5.24+">
  <img src="https://img.shields.io/badge/GPU_Verified-Blackwell_G4_96GB-76B900.svg" alt="Blackwell G4 Verified">
</p>

**English** | [简体中文](README_ZH.md) | [AGENTS.md (For Coding Agents)](AGENTS.md)

</div>

---

**LoopBench** is a reproducible multimodal inference benchmark, speculative-decoding laboratory, and systems profiler built around [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) (variable latent pass depth) and [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (fixed 3-pass deployed checkpoint).

Across **Phases 1–9** (`3,000+` real NVIDIA RTX PRO 6000 Blackwell 96 GB GPU evaluations, `120`-image blind multimodal QA, strict out-of-fold online routing, CUDA-event & `torch.profiler` MoE kernel audits, native-crop & Prelude+Pass-1 shared-cache self-speculative decoding, pure-PyTorch official `mtp.safetensors` DSpark decoding, and `1,920`-step True-Coda cross-pass probes), LoopBench isolates:

1. **Latent depth vs. explicit CoT**: causal effects of `loop_num_passes ∈ {1, 2, 3, 5}` (`24 / 36 / 48 / 72` effective layers) crossed with `reasoning_effort ∈ {none, low, medium, high}` across synthetic charts, Euclidean geometry, `ChartQA-80`, and `MathVista-Hard-83`.
2. **Looped-MoE serving physics**: why unshared `DynamicCache` grows by `+48 KB/tok/pass` inside the `1024`-token sliding window, why `SparseMoE` takes `55.2%` of decode latency, and how parallel verification triggers MoE expert fan-out (`8.0 → 17.5 → 24.1` unique experts/layer across `seq=1/5/8`).
3. **Speculative acceleration roofline**: official `mtp.safetensors` **DSpark** achieves **`1.911×`** (`varloop`, `K=5`, peak item `3.211×`) and **`2.073×`** (`Inkling-2-Mini`, `K=7`, `3.538 tok/rnd`) because each DSpark draft token costs `0.56 ms` CUDA vs. `25.10 ms` for `loop=1` (**`44.8×` cheaper**); meanwhile, **zero-training Prelude+Pass-1 shared-cache** self-speculation cuts active cache layers by **`-25%`** (`72 → 54`), peak VRAM by **`-1.73 GB`**, Prefill by **`-25.8%`**, and parallel Verify by **`-32.4%`**, while rigorously proving why `24L` drafting remains Draft-bound (`1.075×` at `K=4`).

> **Precision & Loader Transparency**: Both pinned checkpoints store NVFP4/MXFP8 + BF16 weights (`~19.5 GB`). Under stock HuggingFace `transformers 5.24.1` (without external NVIDIA ModelOpt kernels), every Phase 2–9 GPU run executes on the **BF16 fallback path** (`~50.6–57.1 GB` VRAM), verified to load with **`0` missing, `0` unexpected, and `0` mismatched keys** ([`model_load_reports.json`](artifacts/phase8a_mini/model_load_reports.json)).

---

## 1-Minute Quickstart (Zero GPU Required)

Clone, install, check your environment, and run an end-to-end deterministic CPU pipeline + full unit test suite with zero manual path setup:

```bash
git clone https://github.com/XDE10/inkling-loop-bench.git
cd inkling-loop-bench
python -m pip install -e ".[dev]"

# 1. Inspect Python / PyTorch / CUDA / VRAM readiness
loopbench doctor

# 2. Run ~3s zero-GPU end-to-end benchmark -> writes to git-ignored runs/quickstart/
loopbench quickstart

# 3. Run the streamlined test suite (no PYTHONPATH needed)
pytest -v
```

---

## One-Click GPU Reproduction

Requires a `>=64 GB` CUDA GPU (e.g., Blackwell RTX PRO 6000 96 GB, H100/A100 80 GB) for the stock HF BF16 fallback path. All GPU commands **automatically materialize datasets into `data/`** and **write outputs to `runs/`** so tracked verified `artifacts/phase*/` snapshots are never overwritten.

```bash
# Install GPU runtime dependencies (PyTorch + Transformers + Safetensors + Accelerate)
python -m pip install -e ".[gpu]"
loopbench doctor

# Optional: pre-build deterministic real-world holdouts (MathVista-Hard-83 & ChartQA-80) into data/
loopbench prepare-data

# Phase 9 B1: Official mtp.safetensors DSpark baseline (varloop + Inkling-2-Mini) & torch.profiler MoE breakdown
loopbench run b1 --include-mini

# Phase 9 B2: Zero-training Prelude+Pass-1 shared-cache self-speculative ablation (K=2,4,6,8)
loopbench run b2

# Phase 8A / 8B / 8C: Official Inkling-2-Mini eval, native-crop self-speculative drafting, True-Coda probes
loopbench run mini --batch-size 4
loopbench run spec
loopbench run probes

# Phase 7B / 7C: MathVista-Hard-83 2x2 grid & Blackwell CUDA-event GPU systems microbenchmarks
loopbench run mathvista --efforts low,medium --passes 1,3
loopbench run systems

# Phases 2–5: Smoke, synth-240 main pass-depth study, effort48 + ChartQA-80 suite
loopbench run phase2
loopbench run smoke48
loopbench run synth240
loopbench run phase5
```

> Extra flags after `loopbench run <suite>` are forwarded directly to the underlying script (e.g., `loopbench run b1 --draft-ks 3,5,7 --max-new-tokens 256 --out runs/my_b1`).

---

## Inkling prefill router

The frozen v2 policy chooses two or three passes from the image and prompt before generation. On its 36-question holdout, it matched fixed three passes at 24 correct and reduced mean request time from 76.0 to 66.8 seconds, including routing. The bundled policy uses the pinned Varloop checkpoint and the MathVision and ChartQA calibration. Requests outside those sources default to three passes.

```bash
loopbench route-prefill --policy artifacts/prefill_router/inkling-v2.json --image question.png --prompt "What is the value shown? Answer with a single number." --source chartqa --classify-only
```

Remove `--classify-only` to generate the answer and report the request time. Both modes use the GPU for calibrated sources. The JSON output reports model loading separately.

---

## Repository Structure

```text
inkling-loop-bench/
├── README.md                  # English overview (this file)
├── README_ZH.md               # Simplified Chinese overview (中文文档)
├── AGENTS.md                  # Coding-agent guide (setup, guardrails, commands, invariants)
├── LICENSE                    # Apache-2.0
├── pyproject.toml             # Package metadata, extras ([gpu]/[dev]/[all]), `loopbench` CLI, pytest config
├── configs/                   # Pinned-SHA YAML configs (mock, smoke, synth240, phase5/7/8)
├── src/loopbench/
│   ├── cli.py                 # Unified `loopbench` CLI (`doctor`, `quickstart`, `prepare-data`, `run`)
│   ├── config.py              # Strict config & commit-SHA pinning validator
│   ├── runner.py              # Crash-resilient, resumable evaluation runner
│   ├── storage.py             # Atomic JSONL store with trailing-corruption salvage
│   ├── grading.py             # Numeric/LaTeX/fraction/scientific extractor & 5-way error taxonomy
│   ├── metrics.py             # Paired image-clustered bootstrap CI + exact McNemar + synth-320 rule
│   ├── report.py              # Summary JSON/Markdown report & Pareto chart builder
│   ├── oracle.py              # Offline router & cascade upper-bound analyzer
│   ├── online_router.py       # Anti-leakage OOF online router (5-Fold, LOTO, zero-shot transfer)
│   ├── speculative.py         # Native-crop self-speculative loop=1->3 engine
│   ├── shared_cache_spec.py   # Zero-training Prelude+Pass-1 shared-cache speculative engine (Phase 9 B2)
│   ├── dspark_mtp.py          # Pure-PyTorch official `mtp.safetensors` DSpark engine (Phase 9 B1)
│   ├── probes.py              # True-Coda + logit_softcap cross-pass latent trajectory probes (Phase 8C)
│   ├── backends/              # `mock`, `transformers` (in-place loop switching), `openai_compat`
│   └── data/                  # Deterministic synthetic generator (v1+v2), ChartQA-80 & MathVista-Hard-83 builders
├── scripts/                   # Standalone phase runners (all auto-materialize datasets & default to `runs/`)
├── tests/                     # 5 focused domain test suites (`pytest -v` in ~6s, torch tests auto-skip on CPU)
├── artifacts/                 # Read-only compact verified GPU summaries, CSVs & PNG figures (Phases 2–9)
├── reports/                   # Detailed phase-by-phase technical reports (Phases 1–9 + blind QA audit)
└── docs/                      # Locked benchmark plan (`FINAL_PLAN.md`)
```

> `data/` (auto-materialized datasets) and `runs/` (new execution outputs) are git-ignored by default so local experiments stay cleanly separated from tracked evidence.

---

## Executive Results Summary (Phases 1–9)

| Phase | Scope & Dataset | Verified Key Results (with Statistical Controls) | Report |
| :---: | --- | --- | --- |
| **1** | Deterministic CPU/mock pipeline, 12-template generator, crash-resilient JSONL, 5-way error taxonomy, cluster bootstrap CI + exact McNemar | Schema v2 locked; parser verified against all `32` historical GPU JSONLs (`1` prediction diff on `chartqa-011-q2`, `0` accuracy diffs) | [phase1_cpu_mock.md](reports/phase1_cpu_mock.md), [FINAL_PLAN.md](docs/FINAL_PLAN.md) |
| **2** | Blackwell G4 verification, causal `loop=1` vs `loop=3` forward-hook audit, backend gate & decoding diagnostic | Verified zero-reload in-place `24L → 48L` switching (`loads=1`); locked `Transformers` reference backend & `temperature=0.0` | [phase2_g4_probe.md](reports/phase2_g4_probe.md) |
| **3** | `smoke-48` pass curve (`loop ∈ {1,2,3,5}`, `192` evals) + `blank` / `mismatched` visual leakage gate (`96` evals) | Visual grounding gate passed (`97.9%` correct vs. `0.0%` blank / `2.1%` mismatched); `VRAM +0.34%` across `3×` depth | [phase3_smoke48.md](reports/phase3_smoke48.md) |
| **4** | Main synthetic suite `synth-240` (`120` images × `2` Qs, `24` templates, `960` GPU evals) + independent blind multimodal QA (`120/120` clear, `97.5%`) | `93.75% → 95.42%` (`loop=1→5`, McNemar `p=0.481`, `3.62×` P50 latency); errors `15 / 17 / 15 / 11` (wrong `10→5`, trunc `5/10/8/6`); CoT `-10.9%`; `VRAM +0.48%` (`+243 MB`); `trigger_synth320=false` | [phase4_synth240.md](reports/phase4_synth240.md), [argon_multimodal_audit.md](reports/argon_multimodal_audit.md) |
| **5** | **5A**: `4×3` Explicit Effort × Latent Pass matrix (`effort48`, `576` evals). **5B**: Real-world `ChartQA-80` holdout (`320` evals) | **5A**: `low + loop=3` peaks at `97.9%` (`47/48`, `0` wrong, `+8.33%` vs `low+loop=1`, P50 `-26.7%`), exact McNemar n.s. (`p=0.125`, `4/0` flips, all paired red-`?` distractors). **5B**: `ChartQA-80` saturates at `loop=1` (`90.0%` relaxed / `92.5%` pct-norm, `3.89×` faster than `loop=5`) | [phase5_effort_holdout.md](reports/phase5_effort_holdout.md) |
| **6** | Offline Router & Cascade Oracles across Phases 4–5 + Cross-Pass CoT Failure/Repair Audit | Offline Router Oracle reaches `98.75% @ 3.38×` speedup on `synth-240` (`70.4%` GPU-s saved) and `2.09×` on `effort48`; isolates 3 CoT flip modes (target-swap repair, pixel-ruler over-calibration, high-effort truncation) | [phase6_oracle_systems.md](reports/phase6_oracle_systems.md) |
| **7A** | Strict anti-leakage Out-of-Fold Online Routing (`image_id` 5-Fold, LOTO `k=24`, Zero-Shot transfer across `1,856` traces) | Exposes the Oracle Gap: post-pass-1 CoT cascades fail on `synth-240` (`93.3%–94.6%`); `PreGen Ridge` hits `96.25% @ 2.24×` in-domain, but weight audits show reliance on synthetic prompt structure | [phase7a_online_routing.md](reports/phase7a_online_routing.md) |
| **7B / 7C** | **7B**: `MathVista-Hard-83` (`2×2` grid `332` evals + `83` blank control). **7C**: Blackwell CUDA-Event breakdown, `bs ∈ {1,2,4,8}` & KV cache ablation | **7B**: `low_loop3` (`85.54%`, trunc `7→1`, CoT `-25.4%`) beats `medium` point estimates (`78.31%/83.13%`, `p=0.109/0.625`) & `low_loop1` (`83.13%`, `p=0.727`, n.s.); blank = `6.02%` (`+77.11 pp` visual gain). **7C**: `DynamicCache` adds `+48 KB/tok/pass` inside `<=1024` window (`~8 KB/tok/pass` beyond); `bs=1→8` scales decode `5.07×–5.76×` (`151.1 / 71.1 tok/s`) within `51.8 GB` VRAM | [phase7b_mathvista_and_7c_systems.md](reports/phase7b_mathvista_and_7c_systems.md) |
| **8** | **8A**: Official `Inkling-2-Mini` (`48L`, `329` evals + `bs=1/4` check + systems probe). **8B**: Native-crop self-speculative `loop=1→3` (`K∈{2,4,6,8}`). **8C**: True-Coda + `logit_softcap` probes (`1,920` steps) | **8A**: Mini hits `87.95%` `MathVista-83 (low)` (`+2.41 pp` vs varloop, `p=0.727`) & `90.0% / 92.5%` `ChartQA-80`. **8B**: Native `crop(-n)` cuts rollback **`140×`** (`14.3% → 0.13%`), yielding positive net speedup **`1.077×`** (`K=4`, peak `1.28×`); `draft=3` control proves non-bit-exactness (`2–4/10`) is BF16 `seqlen>1` vs `seqlen==1` + MoE routing drift. **8C**: Entropy drops `0.518 → 0.459` (`p1→p3`) then plateaus; offline `entropy <= 0.30` saves **`27.2%` layer visits** at `99.84%` single-step fidelity vs. `loop=3` | [phase8_mini_speculative_probes.md](reports/phase8_mini_speculative_probes.md) |
| **9** | **B1**: Official `mtp.safetensors` DSpark (`varloop K∈{3,5,7}` + `Inkling-2-Mini K=7`) & `torch.profiler` MoE breakdown. **B2**: Zero-training Prelude+Pass-1 shared-cache ablation (`K∈{2,4,6,8}` + same-GPU P8B `K=4` anchor) | **B1**: DSpark (54/54 tensors) hits **`1.911×`** on `varloop` (`K=5`, Draft `2.2%`, Verify `94.0%`, peak `3.211×`) and **`2.073×`** on `Inkling-2-Mini` (`K=7`, `3.538 tok/rnd`, `5/10` bit-exact); `torch.profiler` reveals MoE expert fan-out (`8.0 → 17.5 → 24.1` unique experts/layer, `SparseMoE = 55.2%`) & **`44.8×`** draft-cost gap (`0.56 ms` vs `25.10 ms`). **B2**: Split-forward gate **`0.000000`** logit diff; active cache **`72 → 54 (-25%)`**, VRAM **`-1.73 GB`**, Prefill **`-25.8%`**, parallel Verify **`-32.4%`**; beats P8B at `K=6/8` (`1.070×/1.028×`) while proving `24L` drafting stays Draft-bound (`1.075×` at `K=4`) | [phase9_mtp_and_shared_cache_spec.md](reports/phase9_mtp_and_shared_cache_spec.md) |

---

## Key Visual Summary

![Phase 9 Master Comparison: Official DSpark MTP vs Zero-Training Shared-Cache](artifacts/phase9_spec/phase9_master_comparison.png)

![Phase 8A Official Inkling-2-Mini vs Research Varloop](artifacts/phase8a_mini/mini_vs_varloop.png)

![Phase 8B Native-Crop Self-Speculative Speedup & Acceptance](artifacts/phase8b_speculative/speculative_speedup.png)

![Phase 8C True-Coda Cross-Pass Convergence & Offline Early-Exit](artifacts/phase8c_probes/latent_probes_early_exit.png)

![Phase 7B MathVista-Hard-83 Pareto & Breakdown](artifacts/phase7b_mathvista/report/pareto_mathvista_hard.png)

![Phase 7C Blackwell GPU Systems Microbenchmarks](artifacts/phase7c_gpu_systems/gpu_systems_microbench.png)

---

## Locked Evaluation Protocol & Methodological Boundaries

- **Pinned Checkpoints**: `thinkingmachines/TML-d24-varloop-research` @ `c90921bd5f78df6c8168173b9f8a3a850320c594` and `thinkingmachines/Inkling-2-Mini` @ `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`.
- **Decoding Policy**: Greedy (`temperature=0.0`, `top_p=1.0`, `repetition_penalty=1.0`), `max_new_tokens=2048` (`256` for Phase 8B/9 speculative latency sweeps), `concurrency=1` (`bs=4` explicitly documented in Phase 8A).
- **Statistical Rigor**: Paired `image_id`-clustered bootstrap 95% CIs (`B=5000`) always reported alongside exact two-sided McNemar tests, predeclared `synth-320` extension rules, and `blank` / `mismatched` visual grounding controls.
- **Honest Scope & Caveats**:
  - *BF16 Eager Fallback vs. Production Quantized Kernels*: Stock HF `transformers 5.24.1` runs BF16 eager without native NVFP4/PagedAttention kernels; for native Blackwell throughput context, see HuggingFace's production vLLM (`157 tok/s`) and DSpark (`190.6 tok/s`) numbers.
  - *Small-Sample Statistical Boundaries*: `synth-240` (`loop5 − loop1`, `p=0.481`), `effort48` (`low+loop3` vs `low+loop1`, `p=0.125`, `4/0` paired red-`?` flips), and `MathVista-Hard-83` (`+2.41 pp`, `p=0.727`) are reported transparently without over-claiming significance.
  - *Offline Early-Exit Upper Bound*: Phase 8C's `27.2%` layer-visit reduction (`99.84%` fidelity) is a teacher-forced single-step bound that does not model multi-step KV staleness or autoregressive drift.

---

## Citation & License

Released under the [Apache License 2.0](LICENSE). If you build on LoopBench, its datasets, or its speculative-decoding / MoE-profiling findings:

```bibtex
@misc{loopbench2026,
  title  = {LoopBench: Measuring Accuracy-Latency-Memory Trade-offs of Latent Looping, Explicit Reasoning, and Speculative Decoding in Multimodal Looped-MoE Models},
  author = {XDE10},
  year   = {2026},
  url    = {https://github.com/XDE10/inkling-loop-bench}
}
```
