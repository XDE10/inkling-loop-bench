from pathlib import Path
from types import SimpleNamespace

import pytest

from loopbench.backends.transformers_backend import apply_loop_num_passes
from loopbench.probes import compute_pass_trajectory_metrics, summarize_token_trajectories
from loopbench.shared_cache_spec import _CacheSliceView, _crop_cache_slots
from loopbench.speculative import (
    _restore_recurrent_snapshot,
    _snapshot_cache,
    speculative_loop_generate,
    verify_exact_equivalence,
)
from run_phase7_gpu_systems import render_gpu_systems_figure
from run_phase8_mini_eval import render_mini_comparison_figure
from run_phase8_probes import render_probes_figure
from run_phase8_speculative import render_speculative_figure
from run_phase9_b1_mtp_profiler import render_b1_figure
from run_phase9_b2_shared_cache import render_b2_figure


def test_probes_summary_cache_views_and_all_figure_renderers(tmp_path: Path):
    assert verify_exact_equivalence([1, 2, 3], [1, 2, 3])["exact_match"] is True
    mm = verify_exact_equivalence([1, 2, 9], [1, 2, 3])
    assert mm["exact_match"] is False and mm["first_mismatch_idx"] == 2

    step_metrics = [
        {
            "passes": 5,
            "cos_sim_prev": [None, 0.92, 0.97, 0.992, 0.997],
            "rel_l2_prev": [None, 0.35, 0.18, 0.09, 0.04],
            "adjacent_delta_ratio": [None, None, 0.52, 0.50, 0.45],
            "top1_ids": [5, 7, 7, 7, 7],
            "top1_probs": [0.55, 0.80, 0.91, 0.96, 0.98],
            "entropies": [0.95, 0.42, 0.18, 0.09, 0.04],
            "kl_to_final": [0.60, 0.15, 0.05, 0.01, 0.0],
            "kl_to_loop3": [0.45, 0.10, 0.0, 0.02, 0.04],
            "agree_final": [False, True, True, True, True],
            "agree_loop3": [False, True, True, True, True],
            "first_stable_pass": 2,
        }
        for _ in range(8)
    ]
    agg = summarize_token_trajectories(step_metrics, passes=5)
    assert len(agg["per_pass"]) == 5 and agg["per_pass"][-1]["agree_final_rate"] == 1.0
    assert agg["per_pass"][2]["mean_adjacent_delta_ratio"] == pytest.approx(0.52)
    assert len(agg["early_exit_vs_loop3"]) >= 5

    # Snapshot / restore hybrid state
    class _FakeHybridLayer:
        def __init__(self):
            self.sliding_window = 1024
            self.keys = [1, 2, 3]
            self.conv_states = [[10, 20]]
            self.cumulative_length = 3

    lyr = _FakeHybridLayer()
    c = SimpleNamespace(layers=[lyr])
    snap = _snapshot_cache(c)
    lyr.keys.append(99)
    lyr.conv_states[0].append(999)
    lyr.cumulative_length = 4
    _restore_recurrent_snapshot(c, snap)
    assert lyr.keys == [1, 2, 3] and lyr.conv_states == [[10, 20]] and lyr.cumulative_length == 3

    # Shared-cache zero-copy slice view & active-only slot cropping
    class _FakeSlot:
        def __init__(self, is_sliding: bool, seq_len: int, initialized: bool = True):
            self.is_sliding = is_sliding
            self.seq_len = seq_len
            self.is_initialized = initialized
            self.crops = []

        def get_seq_length(self):
            return self.seq_len

        def get_mask_sizes(self, q_len: int):
            return (self.seq_len + q_len, 0)

        def crop(self, n: int):
            self.crops.append(n)
            if n < 0:
                self.seq_len += n

    slots = [_FakeSlot(is_sliding=((i % 6) != 5), seq_len=(15 if i < 18 else 10)) for i in range(48)]
    view = _CacheSliceView(SimpleNamespace(layers=slots), 18, 24)
    assert view.is_sliding == [True, True, True, True, True, False]
    assert view.get_seq_length(0) == 10 and view.get_mask_sizes(5, 0) == (15, 0)

    dc_slots = [_FakeSlot(False, 0, initialized=(i >= 18)) for i in range(24)]
    _crop_cache_slots(SimpleNamespace(layers=dc_slots), range(18, 24), -2)
    assert all(len(dc_slots[i].crops) == 0 for i in range(18))
    assert all(dc_slots[i].crops == [-2] for i in range(18, 24))

    # Smoke-test all key figure renderers
    render_mini_comparison_figure({
        "mathvista_mini": {"low_loop3": {"accuracy": 0.87, "reasoning_tokens_mean": 340, "truncated": 1}},
        "mathvista_varloop_ref": {"low_loop3": {"accuracy": 0.855, "reasoning_tokens_mean": 364, "truncated": 1}},
        "chartqa_mini": {"relaxed_accuracy": 0.91, "reasoning_tokens_mean": 210, "truncated": 0},
        "chartqa_varloop_ref": {"relaxed_accuracy": 0.888, "reasoning_tokens_mean": 247, "truncated": 0},
    }, tmp_path / "mini.png")
    render_speculative_figure({
        "sweep_summary": [
            {"draft_k": 2, "mean_speedup_vs_loop3": 1.05, "mean_tokens_per_verify_round": 2.7, "mean_acceptance_rate": 0.86, "thinking_acceptance_rate": 0.85, "answer_acceptance_rate": 0.92},
            {"draft_k": 4, "mean_speedup_vs_loop3": 1.08, "mean_tokens_per_verify_round": 4.1, "mean_acceptance_rate": 0.78, "thinking_acceptance_rate": 0.77, "answer_acceptance_rate": 0.94},
        ]
    }, tmp_path / "spec.png")
    render_probes_figure({"overall_summary": agg}, tmp_path / "probe.png")
    render_gpu_systems_figure({
        "stage_breakdown": [
            {
                "loop_num_passes": 1, "effective_layers_expected": 24,
                "decode_prelude_ms": 6.0, "decode_core_ms": 14.0, "decode_coda_ms": 6.0,
                "decode_overhead_ms": 4.0, "decode_tpot_wall_ms": 30.0, "core_share_of_decode_pct": 46.7,
                "kv_cache_delta_per_tok_kb": 96.0, "kv_cache_after_decode_mb": 42.0,
            },
            {
                "loop_num_passes": 3, "effective_layers_expected": 48,
                "decode_prelude_ms": 6.0, "decode_core_ms": 42.0, "decode_coda_ms": 6.0,
                "decode_overhead_ms": 4.0, "decode_tpot_wall_ms": 58.0, "core_share_of_decode_pct": 72.4,
                "kv_cache_delta_per_tok_kb": 192.0, "kv_cache_after_decode_mb": 84.0,
            },
        ],
        "batch_throughput": [
            {"loop_num_passes": 1, "batch_size": 1, "agg_decode_tok_per_s": 30.0, "peak_vram_mb": 51000.0, "oom": False},
            {"loop_num_passes": 1, "batch_size": 8, "agg_decode_tok_per_s": 150.0, "peak_vram_mb": 51800.0, "oom": False},
        ],
        "use_cache_ablation": [],
    }, tmp_path / "sys.png")
    render_b1_figure({
        "varloop_dspark": {"sweep_summary": [{"draft_k": 5, "mean_speedup_vs_loop3": 1.91, "mean_tokens_per_verify_round": 3.02}]},
        "mini_dspark": {"sweep_summary": [{"draft_k": 7, "mean_speedup_vs_loop3": 2.07}]},
        "profiler_breakdown": {
            "loop3_decode_seq1": {"total_self_cuda_ms_per_iter": 56.8, "mean_unique_experts_per_layer": 8.0},
            "loop3_verify_seq8": {"total_self_cuda_ms_per_iter": 104.7, "mean_unique_experts_per_layer": 24.1},
            "dspark_mtp_draft_k7": {"total_self_cuda_ms_per_iter": 3.9},
        },
    }, tmp_path / "b1.png")
    render_b2_figure({
        "phase8b_separate_cache_anchor": {"draft_k": 4, "mean_speedup_vs_loop3": 1.079},
        "sweep_summary": [{
            "draft_k": 4, "mean_speedup_vs_loop3": 1.075, "mean_tokens_per_verify_round": 4.17,
            "total_baseline_s": 146.1, "total_draft_s": 80.4, "total_verify_tail_p1_s": 14.8,
            "total_verify_p23_coda_s": 34.4, "total_prefill_s": 2.7, "total_draft_coda_catchup_s": 3.4, "total_rollback_s": 0.14,
        }],
    }, tmp_path / "b2.png")
    for fn in ("mini.png", "spec.png", "probe.png", "sys.png", "b1.png", "b2.png"):
        assert (tmp_path / fn).stat().st_size > 10_000


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("draft_k", [2, 4])
def test_self_speculative_loop_decoding_bit_exact_torch(hybrid: bool, draft_k: int):
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class _ToyCache:
        def __init__(self):
            self.key_cache, self.value_cache = [], []

        def get_seq_length(self) -> int:
            return int(self.key_cache[0].shape[-2]) if self.key_cache else 0

        def crop(self, max_length: int) -> None:
            self.key_cache = [k[..., :max_length, :] for k in self.key_cache]
            self.value_cache = [v[..., :max_length, :] for v in self.value_cache]

    class _ToyHybridCache(_ToyCache):
        def __init__(self, d_model: int):
            super().__init__()
            self.conv_states = [torch.zeros(1, d_model)]

    class _ToyLoopedLM(nn.Module):
        def __init__(self, vocab_size: int = 24, d_model: int = 12, eos_id: int = 23):
            super().__init__()
            torch.manual_seed(1234)
            self.d_model = d_model
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(
                eos_token_id=eos_id,
                text_config=SimpleNamespace(loop_num_passes=3, loop_config={"is_varloop": True, "num_passes": 3}),
            )
            self.emb = nn.Embedding(vocab_size, d_model)
            self.core = nn.Linear(d_model, d_model, bias=False)
            nn.init.eye_(self.core.weight)
            with torch.no_grad():
                self.core.weight += 0.08 * torch.randn_like(self.core.weight)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.model = SimpleNamespace(
                language_model=SimpleNamespace(
                    config=SimpleNamespace(loop_num_passes=3, total_num_hidden_layers=48),
                    norm=nn.LayerNorm(d_model),
                )
            )

        def forward(self, input_ids, past_key_values=None, attention_mask=None, use_cache=True, cache_position=None):
            passes = int(self.model.language_model.config.loop_num_passes)
            x = self.emb(input_ids)
            if past_key_values is None:
                cache = _ToyHybridCache(self.d_model) if hybrid else _ToyCache()
                k_full = x.unsqueeze(1)
                cache.key_cache, cache.value_cache = [k_full], [k_full]
            else:
                cache = past_key_values
                k_full = torch.cat([cache.key_cache[0], x.unsqueeze(1)], dim=-2)
                cache.key_cache, cache.value_cache = [k_full], [k_full]
            T = input_ids.shape[1]
            start_pos = k_full.shape[-2] - T
            h_steps = []
            conv_s = cache.conv_states[0] if hybrid else None
            for t in range(T):
                pos = start_pos + t
                ctx = k_full[0, 0, : pos + 1, :].mean(dim=0, keepdim=True)
                cur = x[0, t : t + 1, :] + 0.5 * ctx
                if hybrid:
                    conv_s = 0.6 * conv_s + 0.4 * cur
                    cur = cur + 0.25 * conv_s
                h = cur
                for _ in range(passes):
                    h = torch.tanh(self.core(h))
                h_steps.append(h)
            if hybrid:
                cache.conv_states = [conv_s]
            return SimpleNamespace(
                logits=self.lm_head(self.model.language_model.norm(torch.stack(h_steps, dim=1))),
                past_key_values=cache,
            )

    model = _ToyLoopedLM()
    prompt = torch.tensor([[1, 5, 3, 9, 2]], dtype=torch.long)
    apply_loop_num_passes(model, 3)
    out = model(prompt, use_cache=True)
    pkv, tok = out.past_key_values, int(out.logits[:, -1, :].argmax(-1).item())
    baseline = [tok]
    for _ in range(19):
        if tok == 23:
            break
        out = model(torch.tensor([[tok]], dtype=torch.long), past_key_values=pkv, use_cache=True)
        pkv, tok = out.past_key_values, int(out.logits[:, -1, :].argmax(-1).item())
        baseline.append(tok)

    spec = speculative_loop_generate(
        model, {"input_ids": prompt, "attention_mask": torch.ones_like(prompt)},
        draft_passes=1, target_passes=3, draft_k=draft_k, max_new_tokens=20, eos_token_id=23,
    )
    assert verify_exact_equivalence(spec["generated_ids"], baseline)["exact_match"] is True


def test_dspark_mtp_folded_vs_unfolded_and_e2e_torch():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from loopbench.dspark_mtp import DSparkMTPDraftModel, dspark_mtp_generate

    torch.manual_seed(42)
    vocab, unpadded_vocab, hidden, rank = 40, 36, 32, 8
    mtp_cfg = {
        "hidden_size": hidden, "num_hidden_layers": 3, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 48,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "local_layer_ids": [0, 2],
        "sliding_window_size": 16, "block_size": 8, "markov_rank": rank,
        "markov_head_type": "rnn_hidden", "target_layer_ids": [1, 3, 5, 6],
    }
    draft = DSparkMTPDraftModel(mtp_cfg, vocab_size=vocab, unpadded_vocab_size=unpadded_vocab, logit_softcap=30.0)
    raw_sd = {
        "fuse_weight": torch.randn(4, 4), "norm.weight": torch.ones(hidden), "mask_embed": torch.randn(hidden),
        "markov_head.dflare_norm.weight": torch.ones(hidden), "markov_head.markov_w1.weight": torch.randn(vocab, rank),
        "markov_head.rnn_proj.weight": torch.randn(3 * rank, 2 * rank + 2 * hidden) * 0.1,
        "markov_head.rnn_proj.bias": torch.randn(3 * rank) * 0.1,
        "markov_head.hidden_out.weight": torch.randn(hidden, rank) * 0.1,
        "markov_head.hidden_out.bias": torch.randn(hidden) * 0.1,
    }
    for il in range(3):
        raw_sd.update({
            f"layers.{il}.dflare_norm.weight": torch.ones(hidden),
            f"layers.{il}.input_layernorm.weight": torch.ones(hidden),
            f"layers.{il}.post_attention_layernorm.weight": torch.ones(hidden),
            f"layers.{il}.self_attn.q_proj.weight": torch.randn(32, hidden) * 0.1,
            f"layers.{il}.self_attn.k_proj.weight": torch.randn(16, hidden) * 0.1,
            f"layers.{il}.self_attn.v_proj.weight": torch.randn(16, hidden) * 0.1,
            f"layers.{il}.self_attn.o_proj.weight": torch.randn(hidden, 32) * 0.1,
            f"layers.{il}.self_attn.q_norm.weight": torch.ones(8),
            f"layers.{il}.self_attn.k_norm.weight": torch.ones(8),
            f"layers.{il}.self_attn.k_proj_ctx.weight": torch.randn(16, hidden) * 0.1,
            f"layers.{il}.self_attn.v_proj_ctx.weight": torch.randn(16, hidden) * 0.1,
            f"layers.{il}.self_attn.k_norm_ctx.weight": torch.ones(8),
            f"layers.{il}.mlp.gate_proj.weight": torch.randn(48, hidden) * 0.1,
            f"layers.{il}.mlp.up_proj.weight": torch.randn(48, hidden) * 0.1,
            f"layers.{il}.mlp.down_proj.weight": torch.randn(hidden, 48) * 0.1,
        })
    info = draft.load_mtp_state_dict(raw_sd)
    assert info["loaded_tensors"] == 54 and not info["missing"] and not info["unexpected"]

    class _ToyCache:
        def __init__(self):
            self.seq_len, self.hist = 0, None

        def get_seq_length(self):
            return self.seq_len

        def crop(self, max_len: int):
            self.hist = self.hist[:, :max_len, :]
            self.seq_len = max_len

    class _ToyLayer(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.proj = nn.Linear(d, d, bias=False)
            nn.init.eye_(self.proj.weight)
            with torch.no_grad():
                self.proj.weight += 0.05 * torch.randn_like(self.proj.weight)

        def forward(self, x):
            return torch.tanh(self.proj(x))

    class _ToyLang(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(loop_num_passes=3, total_num_hidden_layers=6)
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList([_ToyLayer(hidden) for _ in range(4)])
            self.norm = nn.LayerNorm(hidden)

        def forward(self, input_ids, past_key_values=None):
            x = self.embed_tokens(input_ids)
            if past_key_values is None:
                cache = _ToyCache()
                cache.hist, cache.seq_len = x, x.shape[1]
            else:
                cache = past_key_values
                cache.hist = torch.cat([cache.hist, x], dim=1)
                cache.seq_len = cache.hist.shape[1]
            T, start = x.shape[1], cache.seq_len - x.shape[1]
            h = torch.cat([x[:, t : t + 1, :] + 0.3 * cache.hist[:, : start + t + 1, :].mean(dim=1, keepdim=True) for t in range(T)], dim=1)
            h = self.layers[0](h)
            for _ in range(2):
                h = self.layers[2](self.layers[1](h))
            return SimpleNamespace(last_hidden_state=self.norm(self.layers[3](h)), past_key_values=cache)

    class _ToyTarget(nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(eos_token_id=35, text_config=SimpleNamespace(loop_num_passes=3))
            self.model = SimpleNamespace(language_model=_ToyLang())
            self.lm_head = nn.Linear(hidden, unpadded_vocab, bias=False)

        def forward(self, input_ids, past_key_values=None, attention_mask=None, use_cache=True, cache_position=None):
            out = self.model.language_model(input_ids, past_key_values=past_key_values)
            return SimpleNamespace(logits=self.lm_head(out.last_hidden_state), past_key_values=out.past_key_values)

    target = _ToyTarget()
    feats, pos = torch.randn(1, 5, 4, hidden), torch.arange(5)
    draft.attach_target_modules(target, fold_markov_w2=False)
    cc, f_rnn = draft.inject_target_features(feats, pos, draft.init_ctx_cache())
    toks_unfolded = draft.draft_block(3, f_rnn, anchor_pos=5, ctx_cache=cc, num_draft_tokens=7)
    draft.attach_target_modules(target, fold_markov_w2=True)
    assert toks_unfolded == draft.draft_block(3, f_rnn, anchor_pos=5, ctx_cache=cc, num_draft_tokens=7)

    prompt = torch.tensor([[1, 4, 2, 7, 3]], dtype=torch.long)
    with torch.inference_mode():
        o = target(prompt)
        pkv, tok = o.past_key_values, int(o.logits[:, -1, :].argmax(-1).item())
        baseline = [tok]
        for _ in range(15):
            if tok == 35:
                break
            o = target(torch.tensor([[tok]]), past_key_values=pkv)
            pkv, tok = o.past_key_values, int(o.logits[:, -1, :].argmax(-1).item())
            baseline.append(tok)

    res = dspark_mtp_generate(
        target, draft, {"input_ids": prompt, "attention_mask": torch.ones_like(prompt)},
        target_passes=3, draft_k=5, max_new_tokens=16, eos_token_id=35, use_native_crop=False,
    )
    assert verify_exact_equivalence(res["generated_ids"], baseline)["exact_match"] is True


def test_compute_pass_trajectory_metrics_torch():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    torch.manual_seed(7)
    lang_model = SimpleNamespace(norm=nn.LayerNorm(16))
    lm_head = nn.Linear(16, 20, bias=False)
    base_h = torch.randn(16)
    hs = [base_h + (0.4 / (p + 1)) * torch.randn(16) for p in range(5)]
    m = compute_pass_trajectory_metrics(hs, lang_model, lm_head)
    assert m["passes"] == 5 and m["agree_final"][-1] is True and m["kl_to_final"][-1] == 0.0
