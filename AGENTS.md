# AGENTS.md — Guide for Coding Agents

This file gives autonomous coding agents (Claude Code, Codex, Cursor, Antigravity, etc.) the exact repository map, setup commands, runtime constraints, and safety invariants needed to install, verify, reproduce, or extend **LoopBench** without guessing.

---

## 1. Repository Overview

**LoopBench** benchmarks accuracy–latency–memory trade-offs, online routing, latent pass probes, and speculative decoding (`loop=1→3` self-speculation, Prelude+Pass-1 shared-cache, and official `mtp.safetensors` DSpark) on looped multimodal MoE models:

- `thinkingmachines/TML-d24-varloop-research` @ `c90921bd5f78df6c8168173b9f8a3a850320c594` (`is_varloop=True`, supports `loop_num_passes ∈ {1, 2, 3, 5}` → `24 / 36 / 48 / 72` effective layers).
- `thinkingmachines/Inkling-2-Mini` @ `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (`is_varloop=False`, fixed `3` passes / `48` effective layers).

### High-Value Entry Points

| Path | Responsibility |
| --- | --- |
| `src/loopbench/cli.py` | Unified `loopbench` CLI (`doctor`, `quickstart`, `prepare-data`, `run <suite>`). |
| `src/loopbench/config.py` | Strict YAML schema validation + pinned commit SHA enforcement (`validate_runtime_ready`). |
| `src/loopbench/backends/transformers_backend.py` | HF `transformers 5.24.1+` loader, in-place zero-reload `apply_loop_num_passes()`, `is_varloop=False` guard, thinking/answer output parser. |
| `src/loopbench/dspark_mtp.py` | Pure-PyTorch official `mtp.safetensors` DSpark draft model + speculative engine (Phase 9 B1). |
| `src/loopbench/shared_cache_spec.py` | Zero-training Prelude+Pass-1 shared-cache self-speculative engine + split-forward verification (Phase 9 B2). |
| `src/loopbench/speculative.py` | Native `activate_past_recording()` + `crop(-n)` separate-cache self-speculative engine (Phase 8B). |
| `src/loopbench/probes.py` | True-Coda + `logit_softcap` cross-pass latent trajectory probes (Phase 8C). |
| `src/loopbench/grading.py` & `metrics.py` | Numeric/LaTeX answer extraction, 5-way error taxonomy, image-clustered bootstrap 95% CI, exact McNemar test. |
| `src/loopbench/runner.py` & `storage.py` | Resumable evaluation loop & crash-resilient JSONL storage with trailing partial-line salvage. |
| `scripts/run_phase*.py` | Standalone experiment runners (all default to writing into git-ignored `runs/` and auto-materializing datasets into `data/`). |
| `tests/` | 5 fast domain test files (`pytest -v` finishes in ~6s on CPU; torch-only tests auto-skip when `torch` is absent). |
| `artifacts/phase*/` & `reports/` | **Read-only** verified benchmark evidence and phase reports for Phases 1–9. |

---

## 2. Fast Setup & Verification Commands

### CPU-Only Setup (Development, Analysis, Unit Tests)

```bash
python -m pip install -e ".[dev]"
loopbench doctor
loopbench quickstart
pytest -v
```

- `pyproject.toml` sets `pythonpath = ["src", "scripts"]`, so **plain `pytest` works without `PYTHONPATH`**.
- `loopbench quickstart` runs a ~3s deterministic mock benchmark into `runs/quickstart/`.

### GPU Setup (Full Reproduction & Speculative/Profiler Benchmarks)

```bash
python -m pip install -e ".[gpu]"
loopbench doctor
loopbench prepare-data
```

- **VRAM requirement**: Stock HF `transformers 5.24.1` loads NVFP4/MXFP8 checkpoints via the **BF16 fallback path**, requiring **`~50.6–57.1 GB` VRAM** (verified on NVIDIA RTX PRO 6000 Blackwell 96 GB, `sm_120`, CUDA 13.0, `torch 2.14.1`, `transformers 5.24.1`). Use a `>=64 GB` GPU (e.g., 80 GB A100/H100 or 96 GB Blackwell).
- **One-click GPU suites** (all default to `runs/<suite>` and auto-build `data/mathvista_hard83` & `data/chartqa80` if absent):
  - `loopbench run b1 --include-mini` (Phase 9 B1: DSpark `mtp.safetensors` + `torch.profiler` MoE breakdown)
  - `loopbench run b2` (Phase 9 B2: Prelude+Pass-1 shared-cache self-speculative ablation)
  - `loopbench run mini --batch-size 4` (Phase 8A: Official `Inkling-2-Mini` eval)
  - `loopbench run spec` (Phase 8B: Native-crop separate-cache self-speculative sweep)
  - `loopbench run probes` (Phase 8C: True-Coda cross-pass probes)
  - `loopbench run systems` (Phase 7C: CUDA-event breakdown & `bs=1..8` throughput scaling)
  - `loopbench run mathvista --efforts low,medium --passes 1,3` (Phase 7B: `MathVista-Hard-83`)
  - `loopbench run smoke48` / `loopbench run synth240` / `loopbench run phase5` / `loopbench run phase2`

---

## 3. Hard Guardrails & Invariants (Do Not Violate)

1. **Never overwrite `artifacts/phase*/` or `artifacts/argon_audit/` during routine runs.**
   - These directories hold pinned, verified evidence referenced by `README.md`, `README_ZH.md`, and `reports/*.md`.
   - Write all new experiments to `runs/` (the default `--out` for every script and CLI command).
2. **Never unpin `model_revision` in `configs/*.yaml`.**
   - `config.py` intentionally rejects empty strings, `TBD`, `TODO`, `main`, and `HEAD` for non-mock backends to guarantee reproducibility.
3. **Respect the `is_varloop=False` guard.**
   - `Inkling-2-Mini` has `is_varloop=False` (fixed `48L` / `3` passes). `apply_loop_num_passes()` intentionally raises `ValueError` if called with any pass count other than `3` on a fixed-pass checkpoint.
4. **Do not break native `transformers 5.24.1` cache-rollback compatibility.**
   - `speculative.py`, `dspark_mtp.py`, and `shared_cache_spec.py` rely on `DynamicCache.activate_past_recording()` + negative `crop(-n)` (and active-slot-only cropping in `shared_cache_spec.py` to avoid `IndexError` on uninitialized slots `0..17` of the draft Coda cache). Always keep both CPU unit tests and `torch`-guarded equivalence tests green after touching cache logic.
5. **Know the BF16 non-bit-exactness physics before "debugging" exact-match rates.**
   - Under BF16 eager execution on Blackwell, parallel verification (`seqlen > 1`) vs. single-token decode (`seqlen == 1`) produces tiny BF16 matmul / MoE top-k routing boundary flips (`exact = 2–5/10` items over `256` tokens), even when `draft_passes == target_passes == 3` (`4/4` diverge in Phase 8B control). In `shared_cache_spec.py`, true mathematical equivalence is gated on single-step split-forward max abs logit diff `== 0.000000`.
6. **Keep `data/` and `runs/` untracked.**
   - Never commit large datasets, raw `.jsonl` logs, model weights, or temporary scratch directories.
7. **Keep both READMEs synchronized.**
   - When changing CLI commands, directory layout, or headline results, update both `README.md` (English) and `README_ZH.md` (Simplified Chinese).

---

## 4. Pre-Commit Verification Checklist

Before finalizing any code or documentation change, run:

```bash
# 1. Core unit & renderer suite (if torch is installed, all 18 tests run; otherwise 12 pass + 6 torch-only skip)
pytest -v

# 2. CLI smoke verification
loopbench doctor
loopbench quickstart --out runs/ci_smoke --n-per-type 2
rm -rf runs/ci_smoke

# 3. Ensure no accidental edits to pinned artifacts or untracked junk
git status
```
