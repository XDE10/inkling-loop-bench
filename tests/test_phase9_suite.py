from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_phase9_b1_mtp_profiler import render_b1_figure
from run_phase9_b2_shared_cache import render_b2_figure


def test_phase9_figure_renderers(tmp_path: Path):
    p1 = tmp_path / "b1.png"
    render_b1_figure({
        "varloop_dspark": {
            "sweep_summary": [
                {"draft_k": 3, "mean_speedup_vs_loop3": 1.45, "mean_tokens_per_verify_round": 2.8},
                {"draft_k": 5, "mean_speedup_vs_loop3": 1.72, "mean_tokens_per_verify_round": 3.7},
                {"draft_k": 7, "mean_speedup_vs_loop3": 1.88, "mean_tokens_per_verify_round": 4.3},
            ]
        },
        "mini_dspark": {"sweep_summary": [{"draft_k": 7, "mean_speedup_vs_loop3": 1.75}]},
        "profiler_breakdown": {
            "loop3_decode_seq1": {"total_self_cuda_ms_per_iter": 56.8, "estimated_host_launch_gap_ms": 56.0, "mean_unique_experts_per_layer": 8.0},
            "loop3_verify_seq5": {"total_self_cuda_ms_per_iter": 92.9, "estimated_host_launch_gap_ms": 74.0, "mean_unique_experts_per_layer": 17.5},
            "loop3_verify_seq8": {"total_self_cuda_ms_per_iter": 104.7, "estimated_host_launch_gap_ms": 88.0, "mean_unique_experts_per_layer": 24.1},
            "loop1_draft_seq1": {"total_self_cuda_ms_per_iter": 25.1, "estimated_host_launch_gap_ms": 31.0, "mean_unique_experts_per_layer": 8.0},
            "dspark_mtp_draft_k7": {"total_self_cuda_ms_per_iter": 3.9, "estimated_host_launch_gap_ms": 4.2},
        },
    }, p1)
    assert p1.is_file() and p1.stat().st_size > 10_000

    p2 = tmp_path / "b2.png"
    render_b2_figure({
        "phase8b_separate_cache_anchor": {"draft_k": 4, "mean_speedup_vs_loop3": 1.077},
        "sweep_summary": [
            {
                "draft_k": 2, "mean_speedup_vs_loop3": 1.15, "mean_tokens_per_verify_round": 2.7,
                "total_baseline_s": 149.0, "total_draft_s": 60.0, "total_verify_tail_p1_s": 16.0,
                "total_verify_p23_coda_s": 48.0, "total_prefill_s": 2.5, "total_draft_coda_catchup_s": 2.0, "total_rollback_s": 0.2,
            },
            {
                "draft_k": 4, "mean_speedup_vs_loop3": 1.24, "mean_tokens_per_verify_round": 4.1,
                "total_baseline_s": 149.0, "total_draft_s": 78.0, "total_verify_tail_p1_s": 11.0,
                "total_verify_p23_coda_s": 28.0, "total_prefill_s": 2.5, "total_draft_coda_catchup_s": 1.0, "total_rollback_s": 0.2,
            },
        ],
    }, p2)
    assert p2.is_file() and p2.stat().st_size > 10_000


def test_dspark_mtp_draft_math_folded_vs_unfolded_and_e2e_torch():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from loopbench.dspark_mtp import DSparkMTPDraftModel, dspark_mtp_generate
    from loopbench.speculative import verify_exact_equivalence

    torch.manual_seed(42)
    vocab, unpadded_vocab, hidden, rank = 40, 36, 32, 8
    mtp_cfg = {
        "hidden_size": hidden,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 48,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "local_layer_ids": [0, 2],
        "sliding_window_size": 16,
        "block_size": 8,
        "markov_rank": rank,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [1, 3, 5, 6],
    }

    # Verify raw mtp.safetensors key mapping (all 54 keys!)
    draft = DSparkMTPDraftModel(mtp_cfg, vocab_size=vocab, unpadded_vocab_size=unpadded_vocab, logit_softcap=30.0)
    raw_sd = {
        "fuse_weight": torch.randn(4, 4),
        "norm.weight": torch.ones(hidden),
        "mask_embed": torch.randn(hidden),
        "markov_head.dflare_norm.weight": torch.ones(hidden),
        "markov_head.markov_w1.weight": torch.randn(vocab, rank),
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
    assert len(raw_sd) == 54
    info = draft.load_mtp_state_dict(raw_sd)
    assert info["loaded_tensors"] == 54 and not info["missing"] and not info["unexpected"]

    # Build a tiny causal target model exposing language_model.layers (6 visits + final norm)
    class _ToyCache:
        def __init__(self):
            self.seq_len = 0
            self.hist = None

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
            self.layers = nn.ModuleList([_ToyLayer(hidden) for _ in range(4)])  # 0 (pre), 1-2 (core x2), 3 (coda) => 6 visits!
            self.norm = nn.LayerNorm(hidden)

        def forward(self, input_ids, past_key_values=None):
            x = self.embed_tokens(input_ids)
            if past_key_values is None:
                cache = _ToyCache()
                cache.hist = x
                cache.seq_len = x.shape[1]
            else:
                cache = past_key_values
                cache.hist = torch.cat([cache.hist, x], dim=1)
                cache.seq_len = cache.hist.shape[1]
            T = x.shape[1]
            start = cache.seq_len - T
            hs = []
            for t in range(T):
                ctx = cache.hist[:, : start + t + 1, :].mean(dim=1, keepdim=True)
                hs.append(x[:, t : t + 1, :] + 0.3 * ctx)
            h = torch.cat(hs, dim=1)
            h = self.layers[0](h)
            for _ in range(2):
                h = self.layers[1](h)
                h = self.layers[2](h)
            h = self.layers[3](h)
            return SimpleNamespace(last_hidden_state=self.norm(h), past_key_values=cache)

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
    # Compare folded vs unfolded Markov drafting identity
    draft.attach_target_modules(target, fold_markov_w2=False)
    feats = torch.randn(1, 5, 4, hidden)
    pos = torch.arange(5)
    cc, f_rnn = draft.inject_target_features(feats, pos, draft.init_ctx_cache())
    toks_unfolded = draft.draft_block(3, f_rnn, anchor_pos=5, ctx_cache=cc, num_draft_tokens=7)
    draft.attach_target_modules(target, fold_markov_w2=True)
    toks_folded = draft.draft_block(3, f_rnn, anchor_pos=5, ctx_cache=cc, num_draft_tokens=7)
    assert toks_unfolded == toks_folded

    # Compare full dspark_mtp_generate vs naive autoregressive greedy
    prompt = torch.tensor([[1, 4, 2, 7, 3]], dtype=torch.long)
    with torch.inference_mode():
        o = target(prompt)
        pkv = o.past_key_values
        tok = int(o.logits[:, -1, :].argmax(-1).item())
        baseline = [tok]
        for _ in range(15):
            if tok == 35:
                break
            o = target(torch.tensor([[tok]]), past_key_values=pkv)
            pkv = o.past_key_values
            tok = int(o.logits[:, -1, :].argmax(-1).item())
            baseline.append(tok)

    res = dspark_mtp_generate(
        target, draft, {"input_ids": prompt, "attention_mask": torch.ones_like(prompt)},
        target_passes=3, draft_k=5, max_new_tokens=16, eos_token_id=35, use_native_crop=False,
    )
    eq = verify_exact_equivalence(res["generated_ids"], baseline)
    assert eq["exact_match"] is True, f"DSpark E2E mismatch: {eq}"
    assert res["verify_rounds"] > 0


def test_shared_cache_slice_view_and_crop_slots():
    from loopbench.shared_cache_spec import _CacheSliceView, _crop_cache_slots

    class _FakeLayer:
        def __init__(self, is_sliding: bool, seq_len: int, initialized: bool = True):
            self.is_sliding = is_sliding
            self.seq_len = seq_len
            self.is_initialized = initialized
            self.crop_calls = []

        def get_seq_length(self):
            return self.seq_len

        def get_mask_sizes(self, q_len: int):
            return (self.seq_len + q_len, 0)

        def crop(self, n: int):
            self.crop_calls.append(n)
            if n < 0:
                self.seq_len += n

    # Simulate 24+24=48 slots where 0..17 are at len=15 and 18..47 are at len=10
    layers = [
        _FakeLayer(is_sliding=((i % 6) != 5), seq_len=(15 if i < 18 else 10), initialized=True)
        for i in range(48)
    ]
    fake_cache = SimpleNamespace(layers=layers)
    view_coda = _CacheSliceView(fake_cache, 18, 24)
    assert view_coda.is_sliding == [True, True, True, True, True, False]
    assert view_coda.get_seq_length(0) == 10
    assert view_coda.get_seq_length(5) == 10
    assert view_coda.get_mask_sizes(5, 0) == (15, 0)

    # Uninitialized slots should be skipped cleanly by _crop_cache_slots
    dc_layers = [_FakeLayer(False, 0, initialized=(i >= 18)) for i in range(24)]
    dc_cache = SimpleNamespace(layers=dc_layers)
    _crop_cache_slots(dc_cache, range(18, 24), -2)
    assert all(len(dc_layers[i].crop_calls) == 0 for i in range(18))
    assert all(dc_layers[i].crop_calls == [-2] for i in range(18, 24))
