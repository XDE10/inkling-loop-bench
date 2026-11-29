# Phase 9: Official `mtp.safetensors` (DSpark) Baseline, Eager MoE Profiler, and Zero-Training Shared-Cache Self-Speculative Decoding

> **Date**: 2026-11-29 | **Hardware**: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM, CC 12.0, CUDA 13.0) | **Software**: `torch 2.14.1+cu130`, `transformers 5.24.1` (BF16 eager PyTorch)  
> **Checkpoints**: `thinkingmachines/TML-d24-varloop-research` @ `c90921bd5f78df6c8168173b9f8a3a850320c594` and official `thinkingmachines/Inkling-2-Mini` @ `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`  
> **Protocol**: Locked 10-item benchmark (6 MathVista-Hard-83 + 4 ChartQA-80, `reasoning_effort="low"`, `temperature=0.0`, `max_new_tokens=256`, `bs=1`, fresh same-GPU `loop=3` baseline on every GPU)

---

## 1. Executive Summary

Phase 9 extends [Phase 8B](phase8_mini_speculative_probes.md) with two targeted systems ablations under the exact locked LoopBench protocol:

1. **B1 — Official `mtp.safetensors` (DSpark) Baseline + `torch.profiler` Eager MoE Breakdown**:
   - We implement a clean, pure-PyTorch runner ([`src/loopbench/dspark_mtp.py`](../src/loopbench/dspark_mtp.py)) for Thinking Machines Lab's bundled 54-tensor **`mtp.safetensors` (DSpark)** speculator (3-layer dense non-causal block-diffusion backbone + low-rank `rnn_hidden` Markov head, tapping target hidden states at effective layer visits `[5, 23, 41, 48]`), achieving **0 missing / 0 unexpected keys** on both checkpoints.
   - On `TML-d24-varloop-research`, official DSpark reaches **`1.911×`** E2E speedup at `K=5` (`3.021 tok/rnd`) and **`1.901×`** at `K=7` (`3.167 tok/rnd`, single-item peak **`3.211×`** on `chartqa-000-q2`), with Draft + Context Injection + Rollback consuming only **`3.1%–3.4%`** of wall time and Target `loop=3` Verify consuming **`93.9%–94.0%`**.
   - On deployed `thinkingmachines/Inkling-2-Mini` (fixed `loop=3`), official DSpark reaches **`2.073×`** at `K=7` (`3.538 tok/rnd`, **`5/10` bit-exact**, Draft only **`2.4%`** of wall time)—outperforming `varloop` (`1.901×`) and demonstrating that a trained DSpark drafter avoids the early-loop misalignment reported for fixed-loop Mini in `2DSD`.
   - `torch.profiler` + CUDA-event instrumentation reveals **two causal hardware bottlenecks**: (i) `SparseMoE` accounts for **`55.2%`** of single-step module latency, and parallel verification triggers severe **MoE expert fan-out** (`8.0 → 17.52 → 24.10` unique experts/layer for `seqlen = 1 → 5 → 8`, i.e., `384 → 841 → 1,157` expert invocations/step), raising pure CUDA time `56.8 → 92.9 → 104.7 ms` and explaining why `K=5` (`1.911×`) edges out `K=7` (`1.901×`); (ii) per draft token, DSpark costs **`0.56 ms` CUDA** (`3.94 ms` for 7 tokens) versus **`25.10 ms` CUDA** for zero-training `loop=1`—a **`44.8×` draft-compute gap**.

2. **B2 — Zero-Training Prelude + Pass-1 Shared-Cache Self-Speculative Decoding**:
   - Exploiting Inkling-2's three-stage structure (`Prelude 0..5` → `Recurrent Core 6..17 × p` → `Coda 18..23`), [`src/loopbench/shared_cache_spec.py`](../src/loopbench/shared_cache_spec.py) eliminates duplicate Prefill and duplicate Prelude+Pass-1 caches/computation, passing stashed GPU Prelude+Pass-1 hidden/block states and shared `DynamicCache` slots `0..17` directly into Verify's `Pass 2..3` (`slots 24..47`) + `Verify Coda` (`slots 18..23`), while keeping only a 6-layer isolated `draft_coda_cache`.
   - **Verified wins (same-GPU ablation vs Phase 8B separate-cache `K=4` anchor)**:
     - **Split-forward bit-exactness**: **`0.000000`** max abs logit difference across prefill and 5 decode steps (`all_top1_match = True`).
     - **Cache footprint**: **`72 → 54` active cache layers (`-25.0%`)**, lowering peak VRAM by **`-1.73 GB`** (`57,062 MB → 55,329 MB`).
     - **Unified Prefill**: **`-25.8%`** (`3.61 s → 2.68 s`).
     - **Parallel Verify block (`K+1` tokens)**: **`-32.4%`** (`50.92 s → 34.44 s` at `K=4`), flipping `K=8` from slowdown (`0.994×`) to speedup (`1.028×`) and beating Phase 8B at `K=6` (`1.070×` vs `1.049×`).
   - **Honest E2E boundary result**: At `K=4`, net E2E speedup stays at **`1.075×`** (vs same-GPU Phase 8B **`1.079×`**) rather than reaching `1.3×–1.5×`. Exact stage accounting proves why: `24L` sparse-MoE Draft still takes **`80.41 s` (`59.2%` of total time)**, while computing Prelude+Pass-1 for the bonus tail token (`18L × 1 token`, `14.83 s`) plus lazy 6-layer Draft Coda catchup on full accept (`3.37 s`) consumes `18.20 s`, offsetting the `16.48 s` saved in parallel Verify. Zero-training full-24L `loop=1→3` self-speculation is **Draft-bound**, not Verify-bound.

![Phase 9 Master Comparison](../artifacts/phase9_spec/phase9_master_comparison.png)

---

## 2. Same-GPU Controlled Comparison (Blackwell G4, BF16 Eager PyTorch)

Every method below was benchmarked on the exact same locked 10 items (`max_new_tokens=256`, `reasoning_effort="low"`, greedy `temperature=0.0`), anchored against a fresh `loop=3` baseline measured on the **same GPU instance** to eliminate cross-VM clock drift.

| Method | Checkpoint | Training Extra Weights? | Active Cache Layers | `K` | E2E Speedup vs Same-GPU `loop=3` | Accept Rate | Mean `tok/rnd` | Draft + Inject Time | Verify Time | Peak VRAM (GB) | Bit-Exact vs AR |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive `loop=3` (AR Baseline) | `varloop` | None | 48 | — | `1.000×` | — | 1.000 | — | — | ~53.1 | Ref |
| Phase 8B Separate-Cache `1→3` (Same-GPU Anchor) | `varloop` | **Zero** | 72 | 4 | `1.079×` | 77.7% | 4.07* | `80.72 s` (`59.6%`) | `50.92 s` (`37.6%`) | 57.06 | 0/10* |
| **Phase 9 B2 Shared Prelude+Pass-1 `1→3`** | `varloop` | **Zero** | **54** (`-25%`) | 2 | `1.028×` | 85.6% | 2.732 | `60.85 s` (`42.8%`) | `72.10 s` (`50.8%`) | **55.33** | 2/10 |
| **Phase 9 B2 Shared Prelude+Pass-1 `1→3`** | `varloop` | **Zero** | **54** (`-25%`) | **4** | `1.075×` | 78.2% | 4.169 | `80.41 s` (`59.2%`) | `49.28 s` (`36.3%`) | **55.33** | 2/10 |
| **Phase 9 B2 Shared Prelude+Pass-1 `1→3`** | `varloop` | **Zero** | **54** (`-25%`) | 6 | `1.070×` | 72.0% | 5.567 | `92.56 s` (`67.8%`) | `38.93 s` (`28.5%`) | **55.33** | 4/10 |
| **Phase 9 B2 Shared Prelude+Pass-1 `1→3`** | `varloop` | **Zero** | **54** (`-25%`) | 8 | `1.028×` | 67.1% | 6.678 | `104.29 s` (`73.4%`) | `33.41 s` (`23.5%`) | **55.33** | 4/10 |
| **Phase 9 B1A Official `mtp.safetensors` (DSpark)** | `varloop` | Trained (3L dense + RNN) | 48 + 3 | 3 | `1.721×` | 50.8% | 2.592 | `2.98 s` (`2.8%`) | `101.88 s` (`94.4%`) | 55.90 | 3/10 |
| **Phase 9 B1A Official `mtp.safetensors` (DSpark)** | `varloop` | Trained (3L dense + RNN) | 48 + 3 | **5** | **`1.911×`** | 38.3% | 3.021 | **`2.82 s` (`2.9%`)** | `91.32 s` (`94.0%`) | 55.90 | 4/10 |
| **Phase 9 B1A Official `mtp.safetensors` (DSpark)** | `varloop` | Trained (3L dense + RNN) | 48 + 3 | 7 | `1.901×` | 27.9% | 3.167 | `2.98 s` (`3.1%`) | `91.69 s` (`93.9%`) | 55.90 | 2/10 |
| **Phase 9 B1B Official `mtp.safetensors` (DSpark)** | **`Inkling-2-Mini`** | Trained (3L dense + RNN) | 48 + 3 | **7** | **`2.073×`** | 32.5% | **3.538** | **`2.00 s` (`3.0%`)** | `61.06 s` (`93.0%`) | 55.90 | **5/10** |

*\*Note on BF16 non-bit-exactness*: Across B1A, B1B, and B2, first-mismatch logit-margin audits (`artifacts/phase9_spec/phase9_b{1,1_mini,2}_summary.json`) reproduce the exact same BF16 `seqlen>1` (batched GEMM + `causal_conv1d_fn`) vs `seqlen=1` (GEMV + `causal_conv1d_update`) tie-breaking established in Phase 8B's `draft=3 -> target=3` control (e.g., `mathvista-0037-q1` diverges at the exact same token index `57` in both B1A and B2, where `spec_rank_in_tf = 1` matches full-sequence teacher-forced rank-1 while autoregressive `baseline_rank_in_tf = 3`). On `Inkling-2-Mini` (`B1B`), `5/10` items are 100% token-for-token identical, and the remaining mismatches show tight margins (`0.059–0.148` logits).

---

## 3. B1 Deep Dive: `torch.profiler` Eager MoE Breakdown & DSpark Scaling

![Phase 9 B1 DSpark and Profiler](../artifacts/phase9_spec/phase9_b1_mtp_profiler.png)

### 3.1 Operator & Module Profiling (`artifacts/phase9_spec/phase9_profiler.json`)

To diagnose why eager PyTorch BF16 runs at `~83–105 ms/tok` on an RTX PRO 6000 Blackwell (`1.8 TB/s` memory bandwidth) and how parallel verification scales with draft horizon `K`, we ran both clean CUDA-event per-module hooks and `torch.profiler` across five execution regimes (`n_iters = 8` each, post-warmup):

| Regime | Effective Layers | `seqlen` | Pure CUDA Time (`ms/step`) | `linear_gemm_gemv` CUDA (`ms`) | `elementwise` CUDA (`ms`) | `layout/cache` CUDA (`ms`) | Mean Unique Experts / Layer | Total Expert Invocations / Step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `loop3_decode_seq1` | 48 | 1 | **56.82** | 25.06 | 16.27 | 10.92 | **8.00** | 384 |
| `loop3_verify_seq5` (`K=4`) | 48 | 5 | **92.87** (`1.63×`) | 58.49 (`2.33×`) | 17.47 | 12.05 | **17.52** (`2.19×`) | **841** |
| `loop3_verify_seq8` (`K=7`) | 48 | 8 | **104.67** (`1.84×`) | 69.64 (`2.78×`) | 18.05 | 12.13 | **24.10** (`3.01×`) | **1,157** |
| `loop1_draft_seq1` | 24 | 1 | **25.10** | 12.06 | 5.76 | 5.03 | 8.00 | 192 |
| `dspark_mtp_draft_k7` | 3 (dense) + RNN | 8 (`7` drafts) | **3.94** (`0.56/tok`) | 2.68 | 0.55 | 0.55 | N/A (dense) | **0** |

*Module-level CUDA-event decomposition on `loop3_decode_seq1`*:
- **`SparseMoE` (`Inkling2LoopSparseMoeBlock`, Python loop over `expert_hit`)**: **`55.19 ms` (`55.2%`)**
- **`Self-Attention` (SWA + Full + RelPosBias + Sinks + QKV sconv)**: **`35.34 ms` (`35.4%`)**
- **`Post-Attn + Post-MLP ShortConvolutions`**: **`8.68 ms` (`8.7%`)**
- **`LM Head`**: **`0.65 ms` (`0.65%`)**

*Methodological note*: Under `torch.profiler`, CUPTI instrumentation inflates host-side Python dispatch time (`wall_ms_per_iter ~ 604–634 ms` vs uninstrumented `~83–125 ms`). We therefore report pure CUDA kernel times (`total_self_cuda_ms_per_iter`) and uninstrumented E2E wall times separately, never mixing CUPTI-instrumented wall clocks with benchmark timings.

### 3.2 Why DSpark `K=5` Beats `K=7` on Eager MoE — and Why Deployed Mini Beats `varloop`

1. **MoE Expert Fan-Out Ceiling**: In `Inkling2LoopExperts.forward`, eager PyTorch iterates sequentially in Python over every unique routed expert in the batch (`for expert_idx in expert_hit:`). Moving from `seq=1` to `seq=8` (`K=7`) triples unique active experts per layer (`8.0 → 24.1`, `1,157` expert kernel groups per verify call), inflating `linear_gemm_gemv` CUDA time by `2.78×`. Thus `K=5` (`1.911×`, `3.021 tok/rnd`) slightly outperforms `K=7` (`1.901×`, `3.167 tok/rnd`) on `varloop`. Replacing the eager Python loop with fused grouped GEMM (`vLLM`/`SGLang` + CUDA Graph + FP8/NVFP4) directly removes this penalty—explaining why community/2DSD reports on H100 compiled serving engines reach `~2.77×` for bundled MTP (different engine and hardware; not directly comparable to eager BF16 `1.91×–2.07×`).
2. **Official `Inkling-2-Mini` (`2.073×`, `3.538 tok/rnd`) vs `TML-d24-varloop-research` (`1.901×`, `3.167 tok/rnd`)**: While `2DSD` noted that `varloop` has far higher Pass-1→final agreement (`~92%`, matching our Phase 8C `89.1%`) than fixed-loop `Inkling-2-Mini` (`~69%`), Thinking Machines' bundled `mtp.safetensors` was trained specifically against the 3-pass target features `[5, 23, 41, 48]`. Consequently, DSpark delivers *higher* acceptance (`32.5%` vs `27.9%` at `K=7`) and *faster* E2E speedup (`2.073×` vs `1.901×`) on deployed `Inkling-2-Mini`.

---

## 4. B2 Deep Dive: Exact Accounting of Prelude + Pass-1 Shared-Cache Self-Speculation

![Phase 9 B2 Shared Cache Decomposition](../artifacts/phase9_spec/phase9_b2_shared_cache.png)

### 4.1 Architecture & Verification Gate

`Inkling2LoopTextModel` executes `Prelude (0..5)` and `Core Pass 1 (6..17)` identically for `loop=1` and `loop=3`, storing KV + 4 short-conv states in `DynamicCache` slots `0..17`; Passes `2..3` write slots `24..47`, and `Verify Coda` writes slots `18..23`. Only `Draft Coda` (`18..23`) diverges because it consumes Pass-1 hidden states instead of Pass-3 hidden states. Using a zero-copy `DynamicCache` slice view (`shared_cache.layers[18:24]`) so mask and relative-distance builders see exact `past_seen_tokens` even when slots `0..17` are ahead during Verify:
- **Forward equivalence gate** (`verify_shared_forward_equivalence`): **`0.000000`** max abs logit difference on prefill and all 5 autoregressive decode steps (`all_top1_match = True`).
- **Cache reduction**: Active cache layers drop **`72 → 54` (`-25.0%`)**, cutting peak VRAM on Blackwell G4 from **`57,061.9 MB` → `55,328.8 MB` (`-1,733.1 MB`)**.

### 4.2 Stage-by-Stage Wall-Clock Decomposition (`K=4`, 10 Items, Baseline `146.08 s`)

| Stage | Phase 8B Separate-Cache (`K=4`, 72 layers) | Phase 9 B2 Shared-Cache (`K=4`, 54 layers) | Delta |
|---|---:|---:|---:|
| Unified Prefill | `3.61 s` | **`2.68 s`** | **`-0.93 s` (`-25.8%`)** |
| Draft (`24L × K` tokens) | `80.72 s` | `80.41 s` | `-0.31 s` (`-0.4%`) |
| Parallel Verify (`K+1` block) | `50.92 s` (`48L`) | **`34.44 s`** (`30L`) | **`-16.48 s` (`-32.4%`)** |
| Verify Bonus Tail (`18L × 1` token) | `0.00 s` (included above) | `14.83 s` | `+14.83 s` |
| Lazy Draft Coda Catchup (`6L`, full-accept only) | `0.00 s` (included in Draft) | `3.37 s` | `+3.37 s` |
| Native `crop(-n)` Rollback | `0.18 s` | **`0.14 s`** | `-0.04 s` |
| **Total E2E Wall Time (Speedup)** | **`135.44 s` (`1.079×`)** | **`135.89 s` (`1.075×`)** | `+0.45 s` (`-0.3%`) |
| **Peak VRAM** | `57.06 GB` | **`55.33 GB`** | **`-1.73 GB`** |

**Causal Takeaway**:
- Parallel Verify (`K+1`) drops by **32.4% (`-16.48 s`)**, confirming that Prelude+Pass-1 state & hybrid-cache reuse works cleanly in practice.
- At `K=6` and `K=8`, the fixed per-round bonus tail (`18L × 1 tok`) amortizes over more drafted tokens, so B2 pulls ahead of Phase 8B: **`K=6`: `1.070×` vs `1.049×`** and **`K=8`: `1.028×` vs `0.994×`** (converting a slowdown into a net speedup).
- However, because `24L` sparse-MoE drafting (`80.41 s`) already consumes **`59.2%`** of total runtime (`67.8%` at `K=6`, `73.4%` at `K=8`), even a 32% Verify reduction cannot push zero-training `loop=1→3` self-speculation past `~1.08×–1.10×`. Breaking into the `1.9×–2.1×` regime requires compressing the drafter itself (`3L` dense DSpark: `2.14 s` Draft, **`38×` faster Draft** than `loop=1`) or training a compact multi-depth drafter (e.g., `2DSD`).

---

## 5. Related Work & Positioning

Looped self-speculative decoding ("shallow loop draft → deep loop verify") is an active 2024–2026 research area. LoopBench does **not** claim to invent looped self-speculative decoding; our contribution is a **same-GPU, locked-protocol empirical systems study** dissecting Inkling-2's Prelude/Core/Coda hybrid-cache architecture under both zero-training reuse (B2) and official trained DSpark (`mtp.safetensors`, B1).

| Work | Venue / ID | Target Architecture | Extra Drafter Training? | Key Mechanism | Relation to LoopBench Phase 9 |
|---|---|---|---|---|---|
| **Draft & Verify** (Zhang et al.) | `arXiv:2309.08168` (2023) | Standard Transformers | No (layer skip) | Skip intermediate attention/MLP layers to self-draft; verify with full model | Foundational zero-training self-speculative paradigm |
| **LayerSkip** (Elhoushi et al.) | `arXiv:2404.16710` (2024) | Standard Transformers | Yes (layer-dropout training) | Early-exit self-speculation reusing early-layer KV & hidden states into verify | Foundational early-layer KV/state reuse into verify (conceptual ancestor of B2) |
| **LoopSpec** *(paper; distinct from unrelated coding tools)* | `arXiv:2609.17184` (2026) | Looped Transformers | No | Extract drafts from early loop states with pipelined verification | Training-free looped self-speculation baseline family |
| **WaveFront Decoding** | `arXiv:2609.23033` (2026) | Recurrent / Looped LLMs | No | Intermediate recurrence drafting + cross-recurrence KV sharing | Training-free cross-recurrence reuse family |
| **LoopSkim** | `arXiv:2611.19896` (2026) | Looped LLMs | No | Lossless checking & skimming via intermediate loop depth | Training-free looped early checking family |
| **2DSD** (Kim et al., SqueezeAILab) | `github.com/SqueezeAILab/2DSD` (2026) | Looped LLMs (incl. `TML-d24-varloop-research`) | **Yes** (5-layer DFlash drafter + optional shared-KV adaptation) | 2D speculation across tokens & loop depth + last-loop KV sharing; reports ~`3.37×` (vs ~`2.77×` bundled MTP) on H100 `R=3` (different serving engine) | Directly targets `TML-d24-varloop-research`; explains why compact trained drafters (`5L`) dramatically outpace `24L` zero-training drafts |
| **Floodgates** | `arXiv:2611.33896` (2026) | Looped LLMs | **Yes** (LoRA parallel MTP) | Shallow-loop drafting augmented with LoRA parallel multi-token prediction | Bridges shallow-loop self-speculation and parallel MTP |
| **Official `mtp.safetensors` / DSpark** (Thinking Machines Lab) | Bundled in `Inkling-2-Mini` & `TML-d24-varloop-research` (2026) | `Inkling2Loop` (24L MoE + hybrid SWA/ShortConv) | **Yes** (3L dense block-diffusion + `rnn_hidden` Markov head) | Non-causal `block_size=8` draft conditioned on target visits `[5,23,41,48]` | **Benchmarked directly in Phase 9 B1A (`1.911×`) & B1B (`2.073×`) on Blackwell G4** |
| **LoopBench Phase 9 (This Study)** | `XDE10/inkling-loop-bench` | `Inkling2Loop` (`varloop` & `Mini`) | **Zero (B2)** vs **Official Trained (B1)** | Controlled same-GPU Blackwell G4 ablation: Prelude+Pass-1 hybrid-cache sharing (`-25%` cache, `-1.73 GB` VRAM, `-32.4%` parallel verify, `0.0` logit diff) + pure-PyTorch DSpark + `torch.profiler` MoE fan-out | Quantifies the exact Draft-bound roof of zero-training `24L` drafting (`1.075×`) vs `3L` dense DSpark (`1.91×–2.07×`) under locked eager BF16 |

---

## 6. Limitations & Next Engineering Levers

1. **Serving Backend**: All Phase 9 numbers are measured under HuggingFace `transformers 5.24.1` BF16 eager PyTorch (where `vLLM 0.34.0` and `SGLang 0.5.23` remain gated on Colab). Moving to fused MoE grouped-GEMM + CUDA Graph + native NVFP4/MXFP8 kernels will shrink both single-step `loop=3` latency and the `seq=8` MoE fan-out penalty, amplifying DSpark's speedup toward compiled-engine ceilings (`~2.8×+`).
2. **Sample Size for Latency Sweeps**: Following Phase 8B, latency sweeps use the locked 10-item multimodal mix (`6` MathVista-Hard + `4` ChartQA, `max_new_tokens=256`). Accuracy-power expansion (`B4`, `n=300–500` / MathVision) and closed-loop online early exit (`B3`) remain cleanly separated future extensions.

---

## 7. Reproducibility & Artifacts

- Core modules: [`src/loopbench/dspark_mtp.py`](../src/loopbench/dspark_mtp.py), [`src/loopbench/shared_cache_spec.py`](../src/loopbench/shared_cache_spec.py)
- Benchmark runners: [`scripts/run_phase9_b1_mtp_profiler.py`](../scripts/run_phase9_b1_mtp_profiler.py), [`scripts/run_phase9_b2_shared_cache.py`](../scripts/run_phase9_b2_shared_cache.py)
- Unit tests: [`tests/test_speculative_and_probes.py`](../tests/test_speculative_and_probes.py) (passed on both CPU and Blackwell G4 PyTorch)
- Compact artifacts (`artifacts/phase9_spec/`):
  - [`phase9_b1_summary.json`](../artifacts/phase9_spec/phase9_b1_summary.json)
  - [`phase9_b1_mini_summary.json`](../artifacts/phase9_spec/phase9_b1_mini_summary.json)
  - [`phase9_profiler.json`](../artifacts/phase9_spec/phase9_profiler.json)
  - [`phase9_b2_summary.json`](../artifacts/phase9_spec/phase9_b2_summary.json)
  - [`phase9_b1_mtp_profiler.png`](../artifacts/phase9_spec/phase9_b1_mtp_profiler.png)
  - [`phase9_b2_shared_cache.png`](../artifacts/phase9_spec/phase9_b2_shared_cache.png)
  - [`phase9_master_comparison.png`](../artifacts/phase9_spec/phase9_master_comparison.png)
