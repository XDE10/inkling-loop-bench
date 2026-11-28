"""Official Thinking Machines Lab `mtp.safetensors` (DSpark) Speculative Drafter & Eager Profiler.

Implements the exact Inkling-2 DSpark block-diffusion + semi-autoregressive `rnn_hidden`
Markov head drafter bundled in `mtp.safetensors` for both `thinkingmachines/TML-d24-varloop-research`
and `thinkingmachines/Inkling-2-Mini`, running natively in pure PyTorch on top of the locked
HuggingFace `transformers >= 5.24` BF16 target model:

- Extracts target hidden states by effective layer visit (`target_layer_ids = [5, 23, 41, 48]`),
  where visits `0..47` are the decoder-layer inputs across Prelude (`0..5`), Core Passes `1..3`
  (`6..41`), and Coda (`42..47`), and visit `48` is the post-`final_input` + `norm` `last_hidden_state`.
- Mixes the 4 tapped target states with `alpha = softmax(fuse_weight, dim=-1)` (shape `[4, 4]`):
  rows `0..2` feed per-layer `dflare_norm` -> `k_proj_ctx` (`k_norm_ctx` + NeoX RoPE) / `v_proj_ctx`
  into an append-only (zero-rollback) 3-layer draft KV cache (`local_layer_ids = [0, 2]` with
  `sliding_window_size = 1024`, layer `1` full attention); row `3` feeds `markov_head.dflare_norm`
  to produce the anchor context vector `f_rnn`.
- Runs a single 3-layer dense non-causal block-diffusion forward on `[embed(anchor), mask_embed * K]`
  (`K <= block_size - 1 = 7`), then executes `K` lightweight sequential `rnn_hidden` Markov steps
  (`rank = 256`) using `lm_head`-folded weights `(W2, b2)` to emit `K` draft tokens per round.
- Verifies `[anchor, d_1..d_K]` in one parallel target `loop=3` forward with native `DynamicCache`
  `activate_past_recording()` + O(1) `crop(-n)` rollback, and appends only the `1 + n_match`
  committed target feature positions to the DSpark draft KV cache.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backends.transformers_backend import (
    END_MSG_TOKEN,
    EOS_SAMPLING_TOKEN,
    TEXT_START_TOKEN,
    THINK_START_TOKEN,
    apply_loop_num_passes,
)
from .speculative import _forward_step, _get_out_cache, _try_create_native_recording_cache


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    in_dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * weight.float()).to(in_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_neox_rope(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply standard NeoX half-split RoPE to `(B, H, T, D)` using `positions` `(T,)`."""
    freqs = torch.outer(positions.to(inv_freq.device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)  # (T, D)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]
    xf = x.float()
    return (xf * cos + _rotate_half(xf) * sin).to(x.dtype)


class DSparkDraftLayer(nn.Module):
    def __init__(self, mtp_cfg: dict[str, Any], layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = int(mtp_cfg["hidden_size"])
        self.num_heads = int(mtp_cfg["num_attention_heads"])
        self.num_kv_heads = int(mtp_cfg["num_key_value_heads"])
        self.head_dim = int(mtp_cfg["head_dim"])
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.intermediate_size = int(mtp_cfg["intermediate_size"])
        self.rms_norm_eps = float(mtp_cfg.get("rms_norm_eps", 1e-6))
        self.is_sliding = layer_idx in set(mtp_cfg.get("local_layer_ids") or [])
        self.sliding_window_size = int(mtp_cfg.get("sliding_window_size", 1024)) if self.is_sliding else None
        self.scale = self.head_dim ** -0.5

        self.dflare_norm = nn.Parameter(torch.ones(self.hidden_size))
        self.input_layernorm = nn.Parameter(torch.ones(self.hidden_size))
        self.post_attention_layernorm = nn.Parameter(torch.ones(self.hidden_size))

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=bool(mtp_cfg.get("q_bias", False)))
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=bool(mtp_cfg.get("o_bias", False)))
        self.q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm = nn.Parameter(torch.ones(self.head_dim))

        self.k_proj_ctx = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj_ctx = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.k_norm_ctx = nn.Parameter(torch.ones(self.head_dim))

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def project_ctx_kv(
        self,
        mixed_feats: torch.Tensor,
        positions: torch.Tensor,
        inv_freq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = mixed_feats.shape
        ctx = _rms_norm(mixed_feats, self.dflare_norm, self.rms_norm_eps)
        k = self.k_proj_ctx(ctx).view(B, T, self.num_kv_heads, self.head_dim)
        k = _rms_norm(k, self.k_norm_ctx, self.rms_norm_eps).transpose(1, 2)
        k = _apply_neox_rope(k, positions, inv_freq)
        v = self.v_proj_ctx(ctx).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward_block(
        self,
        x: torch.Tensor,
        block_positions: torch.Tensor,
        inv_freq: torch.Tensor,
        ctx_k: torch.Tensor | None,
        ctx_v: torch.Tensor | None,
    ) -> torch.Tensor:
        B, blk_len, _ = x.shape
        h = _rms_norm(x, self.input_layernorm, self.rms_norm_eps)
        q = self.q_proj(h).view(B, blk_len, self.num_heads, self.head_dim)
        q = _rms_norm(q, self.q_norm, self.rms_norm_eps).transpose(1, 2)
        q = _apply_neox_rope(q, block_positions, inv_freq)

        k_blk = self.k_proj(h).view(B, blk_len, self.num_kv_heads, self.head_dim)
        k_blk = _rms_norm(k_blk, self.k_norm, self.rms_norm_eps).transpose(1, 2)
        k_blk = _apply_neox_rope(k_blk, block_positions, inv_freq)
        v_blk = self.v_proj(h).view(B, blk_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if ctx_k is not None and ctx_v is not None and ctx_k.shape[-2] > 0:
            if self.sliding_window_size is not None and ctx_k.shape[-2] > self.sliding_window_size:
                # Whole block shares the anchor's sliding window (`sliding_window_size` past context positions)
                k_past = ctx_k[:, :, -self.sliding_window_size :, :]
                v_past = ctx_v[:, :, -self.sliding_window_size :, :]
            else:
                k_past, v_past = ctx_k, ctx_v
            k_all = torch.cat([k_past, k_blk], dim=-2)
            v_all = torch.cat([v_past, v_blk], dim=-2)
        else:
            k_all, v_all = k_blk, v_blk

        # GQA expand
        if self.num_kv_groups > 1:
            k_rep = k_all[:, :, None, :, :].expand(B, self.num_kv_heads, self.num_kv_groups, -1, self.head_dim).reshape(B, self.num_heads, -1, self.head_dim)
            v_rep = v_all[:, :, None, :, :].expand(B, self.num_kv_heads, self.num_kv_groups, -1, self.head_dim).reshape(B, self.num_heads, -1, self.head_dim)
        else:
            k_rep, v_rep = k_all, v_all

        # Non-causal block attention over [visible context KV, block KV]
        attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False, scale=self.scale)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, blk_len, self.num_heads * self.head_dim)
        x = x + self.o_proj(attn_out)

        h2 = _rms_norm(x, self.post_attention_layernorm, self.rms_norm_eps)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp_out


class DSparkMTPDraftModel(nn.Module):
    """Exact pure-PyTorch Inkling-2 DSpark MTP drafter loaded from `mtp.safetensors`."""

    def __init__(self, mtp_cfg: dict[str, Any], *, vocab_size: int, unpadded_vocab_size: int, logit_softcap: float = 30.0):
        super().__init__()
        self.mtp_cfg = dict(mtp_cfg)
        self.hidden_size = int(mtp_cfg["hidden_size"])
        self.num_layers = int(mtp_cfg["num_hidden_layers"])
        self.head_dim = int(mtp_cfg["head_dim"])
        self.block_size = int(mtp_cfg.get("block_size", 8))
        self.markov_rank = int(mtp_cfg.get("markov_rank", 256))
        self.rms_norm_eps = float(mtp_cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(mtp_cfg.get("rope_theta", 1000000.0))
        self.target_layer_ids = [int(x) for x in mtp_cfg["target_layer_ids"]]
        self.vocab_size = int(vocab_size)
        self.unpadded_vocab_size = int(unpadded_vocab_size)
        self.logit_softcap = float(logit_softcap)

        self.fuse_weight = nn.Parameter(torch.zeros(self.num_layers + 1, len(self.target_layer_ids)))
        self.layers = nn.ModuleList([DSparkDraftLayer(mtp_cfg, i) for i in range(self.num_layers)])
        self.norm = nn.Parameter(torch.ones(self.hidden_size))
        self.mask_embed = nn.Parameter(torch.zeros(self.hidden_size))

        # RNN-hidden Markov head parameters
        self.markov_dflare_norm = nn.Parameter(torch.ones(self.hidden_size))
        self.markov_w1 = nn.Parameter(torch.zeros(self.vocab_size, self.markov_rank))
        self.markov_rnn_proj = nn.Linear(2 * self.markov_rank + 2 * self.hidden_size, 3 * self.markov_rank, bias=True)
        self.markov_hidden_out = nn.Linear(self.markov_rank, self.hidden_size, bias=True)

        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Folded Markov projection `W2 = lm_head @ hidden_out.weight`, `b2 = lm_head @ hidden_out.bias`
        self.register_buffer("folded_w2", None, persistent=False)
        self.register_buffer("folded_b2", None, persistent=False)
        self._embed_tokens: nn.Module | None = None
        self._lm_head: nn.Module | None = None

    def load_mtp_state_dict(self, sd: dict[str, torch.Tensor]) -> dict[str, list[str]]:
        """Map raw `mtp.safetensors` keys onto this module and verify 0 missing / 0 unexpected keys."""
        mapped: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k == "fuse_weight":
                mapped["fuse_weight"] = v
            elif k == "norm.weight":
                mapped["norm"] = v
            elif k == "mask_embed":
                mapped["mask_embed"] = v
            elif k == "markov_head.dflare_norm.weight":
                mapped["markov_dflare_norm"] = v
            elif k == "markov_head.markov_w1.weight":
                mapped["markov_w1"] = v
            elif k == "markov_head.rnn_proj.weight":
                mapped["markov_rnn_proj.weight"] = v
            elif k == "markov_head.rnn_proj.bias":
                mapped["markov_rnn_proj.bias"] = v
            elif k == "markov_head.hidden_out.weight":
                mapped["markov_hidden_out.weight"] = v
            elif k == "markov_head.hidden_out.bias":
                mapped["markov_hidden_out.bias"] = v
            elif k.startswith("layers."):
                parts = k.split(".")
                lid = parts[1]
                rest = ".".join(parts[2:])
                remap = {
                    "dflare_norm.weight": "dflare_norm",
                    "input_layernorm.weight": "input_layernorm",
                    "post_attention_layernorm.weight": "post_attention_layernorm",
                    "self_attn.q_proj.weight": "q_proj.weight",
                    "self_attn.k_proj.weight": "k_proj.weight",
                    "self_attn.v_proj.weight": "v_proj.weight",
                    "self_attn.o_proj.weight": "o_proj.weight",
                    "self_attn.q_norm.weight": "q_norm",
                    "self_attn.k_norm.weight": "k_norm",
                    "self_attn.k_proj_ctx.weight": "k_proj_ctx.weight",
                    "self_attn.v_proj_ctx.weight": "v_proj_ctx.weight",
                    "self_attn.k_norm_ctx.weight": "k_norm_ctx",
                    "self_attn.k_proj_ctx.bias": "k_proj_ctx.bias",
                    "mlp.gate_proj.weight": "gate_proj.weight",
                    "mlp.up_proj.weight": "up_proj.weight",
                    "mlp.down_proj.weight": "down_proj.weight",
                }
                if rest not in remap:
                    raise KeyError(f"Unmapped mtp.safetensors layer key: {k}")
                mapped[f"layers.{lid}.{remap[rest]}"] = v
            else:
                raise KeyError(f"Unmapped mtp.safetensors root key: {k}")

        res = self.load_state_dict(mapped, strict=False)
        missing = [m for m in res.missing_keys if m not in ("inv_freq", "folded_w2", "folded_b2")]
        unexpected = list(res.unexpected_keys)
        if missing or unexpected:
            raise RuntimeError(f"mtp.safetensors key mismatch: missing={missing}, unexpected={unexpected}")
        return {"missing": missing, "unexpected": unexpected, "loaded_tensors": len(mapped)}

    def attach_target_modules(self, target_model: Any, *, fold_markov_w2: bool = True) -> None:
        lang_model = getattr(getattr(target_model, "model", None), "language_model", None)
        embed_tokens = getattr(lang_model, "embed_tokens", None) if lang_model is not None else getattr(target_model, "embed_tokens", None)
        lm_head = getattr(target_model, "lm_head", None)
        if embed_tokens is None or lm_head is None:
            raise ValueError("target_model must expose `embed_tokens` and `lm_head`.")
        self._embed_tokens = embed_tokens
        self._lm_head = lm_head

        if fold_markov_w2:
            # Exact float64 folding matching vLLM / llama.cpp: W2 = unembed @ hidden_out.weight
            with torch.no_grad():
                w_unembed = lm_head.weight[: self.unpadded_vocab_size].detach().to(torch.float64)
                h_w = self.markov_hidden_out.weight.detach().to(w_unembed.device, dtype=torch.float64)
                h_b = self.markov_hidden_out.bias.detach().to(w_unembed.device, dtype=torch.float64)
                w2 = (w_unembed @ h_w).to(dtype=self.markov_w1.dtype)
                b2 = (w_unembed @ h_b).to(dtype=self.markov_w1.dtype)
                self.folded_w2 = w2.to(self.markov_w1.device)
                self.folded_b2 = b2.to(self.markov_w1.device)

    @classmethod
    def from_pretrained_mtp(
        cls,
        target_model: Any,
        model_id: str,
        revision: str,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple["DSparkMTPDraftModel", dict[str, Any]]:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        t0 = time.perf_counter()
        cfg_path = hf_hub_download(repo_id=model_id, revision=revision, filename="config.json")
        mtp_path = hf_hub_download(repo_id=model_id, revision=revision, filename="mtp.safetensors")
        raw_cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        mtp_cfg = raw_cfg.get("mtp_config")
        if not mtp_cfg:
            raise ValueError(f"No `mtp_config` found in {model_id}@{revision}/config.json")
        tc = raw_cfg.get("text_config", {})
        draft = cls(
            mtp_cfg,
            vocab_size=int(tc.get("vocab_size", 201024)),
            unpadded_vocab_size=int(tc.get("unpadded_vocab_size", 200058)),
            logit_softcap=float(tc.get("final_logit_softcapping", 30.0)),
        )
        sd = load_file(mtp_path, device="cpu")
        load_info = draft.load_mtp_state_dict(sd)
        dev = device if device is not None else getattr(target_model, "device", torch.device("cpu"))
        draft.to(device=dev, dtype=dtype)
        draft.eval()
        draft.attach_target_modules(target_model, fold_markov_w2=True)
        load_info["load_s"] = round(time.perf_counter() - t0, 3)
        load_info["mtp_config"] = mtp_cfg
        return draft, load_info

    def init_ctx_cache(self) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
        return [(None, None) for _ in range(self.num_layers)]

    def inject_target_features(
        self,
        stacked_feats: torch.Tensor,
        positions: torch.Tensor,
        ctx_cache: list[tuple[torch.Tensor | None, torch.Tensor | None]],
    ) -> tuple[list[tuple[torch.Tensor | None, torch.Tensor | None]], torch.Tensor]:
        """Inject committed target hidden features `(B, T, n_taps, D)` into draft KV cache.

        Returns `(updated_ctx_cache, f_rnn_last)` where `f_rnn_last` is `(B, D)` for the
        last committed position (used as Markov RNN context for drafting the next block).
        """
        alpha = torch.softmax(self.fuse_weight.float(), dim=-1)  # (num_layers + 1, n_taps)
        feats_f = stacked_feats.float()  # (B, T, n_taps, D)
        out_dtype = self.norm.dtype

        new_cache: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
        for il, layer in enumerate(self.layers):
            mixed = torch.einsum("k,btkd->btd", alpha[il], feats_f).to(out_dtype)
            k_new, v_new = layer.project_ctx_kv(mixed, positions, self.inv_freq)
            old_k, old_v = ctx_cache[il]
            if old_k is None or old_v is None:
                k_cat, v_cat = k_new, v_new
            else:
                k_cat = torch.cat([old_k, k_new], dim=-2)
                v_cat = torch.cat([old_v, v_new], dim=-2)
            # Sliding layers only ever need the latest `sliding_window_size` committed tokens
            if layer.sliding_window_size is not None and k_cat.shape[-2] > layer.sliding_window_size:
                k_cat = k_cat[:, :, -layer.sliding_window_size :, :]
                v_cat = v_cat[:, :, -layer.sliding_window_size :, :]
            new_cache.append((k_cat, v_cat))

        # Only the last committed token's f_rnn is needed for the next draft block
        last_feats = feats_f[:, -1, :, :]  # (B, n_taps, D)
        f_rnn_raw = torch.einsum("k,bkd->bd", alpha[-1], last_feats).to(out_dtype)
        f_rnn_last = _rms_norm(f_rnn_raw, self.markov_dflare_norm, self.rms_norm_eps)
        return new_cache, f_rnn_last

    def draft_block(
        self,
        anchor_token_id: int,
        f_rnn_anchor: torch.Tensor,
        anchor_pos: int,
        ctx_cache: list[tuple[torch.Tensor | None, torch.Tensor | None]],
        *,
        num_draft_tokens: int = 7,
        eos_token_id: int | None = None,
    ) -> list[int]:
        """Run 1 parallel 3-layer block diffusion pass + `num_draft_tokens` RNN Markov steps."""
        if self._embed_tokens is None or self._lm_head is None:
            raise RuntimeError("Call attach_target_modules() before draft_block().")
        k_req = min(int(num_draft_tokens), self.block_size - 1)
        if k_req < 1:
            return []

        device = self.norm.device
        dtype = self.norm.dtype
        blk_len = 1 + k_req

        anchor_t = torch.tensor([[anchor_token_id]], dtype=torch.long, device=device)
        anchor_emb = self._embed_tokens(anchor_t).to(dtype)  # (1, 1, D) — already embed_norm'd on Inkling2Loop!
        masks = self.mask_embed.to(dtype).view(1, 1, self.hidden_size).expand(1, k_req, self.hidden_size)
        x = torch.cat([anchor_emb, masks], dim=1)  # (1, 1 + k_req, D)
        block_pos = torch.arange(anchor_pos, anchor_pos + blk_len, dtype=torch.long, device=device)

        for il, layer in enumerate(self.layers):
            ctx_k, ctx_v = ctx_cache[il]
            x = layer.forward_block(x, block_pos, self.inv_freq, ctx_k, ctx_v)

        h_draft = _rms_norm(x, self.norm, self.rms_norm_eps)  # (1, 1 + k_req, D)
        h_slots = h_draft[:, 1:, :]  # slots 1..k_req (slot 0 is anchor, sample_from_anchor=False)

        # Base logits for all K draft slots in one batched GEMM
        base_logits = self._lm_head(h_slots)[0].float()  # (k_req, V_unpadded)

        state = torch.zeros((1, self.markov_rank), dtype=dtype, device=device)
        prev_tok = int(anchor_token_id)
        f_rnn = f_rnn_anchor.to(dtype=dtype, device=device)
        if f_rnn.ndim == 1:
            f_rnn = f_rnn.unsqueeze(0)

        draft_tokens: list[int] = []
        for i in range(k_req):
            w1_prev = self.markov_w1[prev_tok : prev_tok + 1]  # (1, R)
            h_i = h_slots[:, i, :]  # (1, D)
            joint = torch.cat([state, w1_prev, h_i, f_rnn], dim=-1)  # (1, 2R + 2D)
            gate_raw, cand_raw, out_raw = self.markov_rnn_proj(joint).chunk(3, dim=-1)
            gate = torch.sigmoid(gate_raw.float())
            cand = torch.tanh(cand_raw.float())
            state = (gate * state.float() + (1.0 - gate) * cand).to(dtype)
            markov = torch.tanh(out_raw.float()).to(dtype)

            if self.folded_w2 is not None and self.folded_b2 is not None:
                bias = F.linear(markov, self.folded_w2, self.folded_b2)[0].float()
            else:
                h_bias = self.markov_hidden_out(markov)
                bias = self._lm_head(h_bias)[0].float()

            logits_i = base_logits[i] + bias
            if self.logit_softcap > 0.0:
                logits_i = torch.tanh(logits_i / self.logit_softcap) * self.logit_softcap
            tok = int(logits_i.argmax(dim=-1).item())
            draft_tokens.append(tok)
            prev_tok = tok
            if eos_token_id is not None and tok == eos_token_id:
                break

        return draft_tokens


class _TargetFeatureTap:
    """Zero-modification forward hook that captures `target_layer_ids` by effective layer visit."""

    def __init__(self, target_model: Any, target_layer_ids: list[int]):
        self.target_model = target_model
        self.target_layer_ids = [int(x) for x in target_layer_ids]
        self.visit_set = set(self.target_layer_ids)
        self.final_visit_id = max(self.target_layer_ids)
        self._visit_counter = 0
        self._captured: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []

    def reset(self) -> None:
        self._visit_counter = 0
        self._captured.clear()

    def attach(self) -> None:
        lang_model = getattr(getattr(self.target_model, "model", None), "language_model", None)
        if lang_model is None:
            lang_model = getattr(self.target_model, "model", self.target_model)
        layers = getattr(lang_model, "layers", None)
        if layers is None:
            raise ValueError("Target model does not expose `language_model.layers` for DSpark feature tapping.")

        def _pre_hook(_mod, args):
            v = self._visit_counter
            self._visit_counter += 1
            if v in self.visit_set:
                h = args[0] if isinstance(args, tuple) and args else args
                self._captured[v] = h.detach()

        def _lm_post(_mod, _inp, out):
            h = getattr(out, "last_hidden_state", None)
            if h is None and isinstance(out, tuple) and out:
                h = out[0]
            if h is not None and self.final_visit_id in self.visit_set:
                self._captured[self.final_visit_id] = h.detach()

        for lyr in layers:
            self._handles.append(lyr.register_forward_pre_hook(_pre_hook))
        self._handles.append(lang_model.register_forward_hook(_lm_post))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def get_stacked_features(self) -> torch.Tensor:
        missing = [tid for tid in self.target_layer_ids if tid not in self._captured]
        if missing:
            raise RuntimeError(
                f"DSpark feature tap missed target_layer_ids={missing} "
                f"(observed visits={self._visit_counter}, captured={sorted(self._captured.keys())})"
            )
        return torch.stack([self._captured[tid] for tid in self.target_layer_ids], dim=-2)


def dspark_mtp_generate(
    target_model: Any,
    dspark_draft: DSparkMTPDraftModel,
    base_inputs: dict[str, Any],
    *,
    tokenizer: Any = None,
    target_passes: int = 3,
    draft_k: int = 7,
    max_new_tokens: int = 256,
    eos_token_id: int | None = None,
    use_native_crop: bool = True,
) -> dict[str, Any]:
    """Run greedy speculative decoding using official Thinking Machines `mtp.safetensors` (DSpark)."""
    if draft_k < 1 or draft_k > dspark_draft.block_size - 1:
        raise ValueError(f"draft_k must be in [1, {dspark_draft.block_size - 1}], got {draft_k}")

    device = getattr(target_model, "device", base_inputs["input_ids"].device)
    use_cuda = torch.cuda.is_available() and getattr(device, "type", "cpu") == "cuda"

    if eos_token_id is None:
        cfg_eos = getattr(getattr(target_model, "config", None), "eos_token_id", 200006)
        eos_token_id = int(cfg_eos[0]) if isinstance(cfg_eos, (list, tuple)) else int(cfg_eos)

    tok_think = tokenizer.convert_tokens_to_ids(THINK_START_TOKEN) if tokenizer is not None else 200008
    tok_text = tokenizer.convert_tokens_to_ids(TEXT_START_TOKEN) if tokenizer is not None else 200004
    tok_end = tokenizer.convert_tokens_to_ids(END_MSG_TOKEN) if tokenizer is not None else 200010
    tok_eos_s = tokenizer.convert_tokens_to_ids(EOS_SAMPLING_TOKEN) if tokenizer is not None else eos_token_id

    prompt_len = int(base_inputs["input_ids"].shape[-1])

    def _sync():
        if use_cuda:
            torch.cuda.synchronize(device)

    apply_loop_num_passes(target_model, target_passes)
    tap = _TargetFeatureTap(target_model, dspark_draft.target_layer_ids)
    tap.attach()

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    _sync()
    t_total_start = time.perf_counter()

    prefill_ms = 0.0
    inject_ms = 0.0
    draft_ms = 0.0
    verify_ms = 0.0
    rollback_ms = 0.0

    try:
        with torch.inference_mode():
            native_target_cache = _try_create_native_recording_cache(target_model) if use_native_crop else None
            using_native_crop = native_target_cache is not None

            # 1. Target Prefill + Initial Context KV Injection into DSpark
            t_pre0 = time.perf_counter()
            tap.reset()
            if using_native_crop:
                out_t = target_model(**base_inputs, cache=native_target_cache, use_cache=True)
                target_kv = _get_out_cache(out_t)
                target_kv.crop(0)
            else:
                out_t = target_model(**base_inputs, use_cache=True)
                target_kv = _get_out_cache(out_t)
            first_tok = int(out_t.logits[:, -1, :].argmax(dim=-1).item())
            prefill_feats = tap.get_stacked_features()
            _sync()
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

            ti0 = time.perf_counter()
            ctx_cache = dspark_draft.init_ctx_cache()
            pre_pos = torch.arange(0, prompt_len, dtype=torch.long, device=device)
            ctx_cache, f_rnn_anchor = dspark_draft.inject_target_features(prefill_feats, pre_pos, ctx_cache)
            _sync()
            inject_ms += (time.perf_counter() - ti0) * 1000.0

            generated: list[int] = [first_tok]
            cached_len = prompt_len

            cur_mode = "other"
            if first_tok == tok_think:
                cur_mode = "thinking"
            elif first_tok == tok_text:
                cur_mode = "answer"

            verify_rounds = 0
            total_drafted = 0
            total_accepted = 0
            bonus_tokens = 0
            thinking_drafted = 0
            thinking_accepted = 0
            answer_drafted = 0
            answer_accepted = 0

            if first_tok != eos_token_id and max_new_tokens > 1:
                while len(generated) < max_new_tokens:
                    rem = max_new_tokens - len(generated)
                    k_cur = min(draft_k, rem)
                    if k_cur <= 0:
                        break

                    anchor_tok = generated[-1]

                    # 2. DSpark Block Draft (1 parallel 3L pass + k_cur RNN steps)
                    _sync()
                    td0 = time.perf_counter()
                    draft_tokens = dspark_draft.draft_block(
                        anchor_tok,
                        f_rnn_anchor,
                        anchor_pos=cached_len,
                        ctx_cache=ctx_cache,
                        num_draft_tokens=k_cur,
                        eos_token_id=eos_token_id,
                    )
                    _sync()
                    draft_ms += (time.perf_counter() - td0) * 1000.0
                    k_actual = len(draft_tokens)

                    draft_modes: list[str] = []
                    sim_mode = cur_mode
                    for dt in draft_tokens:
                        draft_modes.append(sim_mode)
                        if dt == tok_think:
                            sim_mode = "thinking"
                        elif dt == tok_text:
                            sim_mode = "answer"
                        elif dt in (tok_end, tok_eos_s, eos_token_id):
                            sim_mode = "other"

                    # 3. Parallel Target Verify (`[anchor_tok] + draft_tokens`)
                    _sync()
                    tv0 = time.perf_counter()
                    tap.reset()
                    verify_seq = [anchor_tok] + draft_tokens
                    v_in = torch.tensor([verify_seq], dtype=torch.long, device=device)
                    v_out = _forward_step(target_model, v_in, target_kv, cached_len, device, use_cache_kwarg=using_native_crop)
                    target_kv = _get_out_cache(v_out)
                    target_preds = v_out.logits[0].argmax(dim=-1).detach().cpu().tolist()
                    verify_feats = tap.get_stacked_features()  # (1, 1 + k_actual, 4, D)
                    _sync()
                    verify_ms += (time.perf_counter() - tv0) * 1000.0

                    verify_rounds += 1
                    total_drafted += k_actual

                    n_match = 0
                    for j in range(k_actual):
                        if draft_modes[j] == "thinking":
                            thinking_drafted += 1
                        elif draft_modes[j] == "answer":
                            answer_drafted += 1
                        if int(target_preds[j]) == int(draft_tokens[j]):
                            n_match += 1
                            if draft_modes[j] == "thinking":
                                thinking_accepted += 1
                            elif draft_modes[j] == "answer":
                                answer_accepted += 1
                        else:
                            for j2 in range(j + 1, k_actual):
                                if draft_modes[j2] == "thinking":
                                    thinking_drafted += 1
                                elif draft_modes[j2] == "answer":
                                    answer_drafted += 1
                            break

                    total_accepted += n_match

                    committed: list[int] = draft_tokens[:n_match]
                    hit_eos = any(t == eos_token_id for t in committed)
                    if not hit_eos and len(generated) + len(committed) < max_new_tokens:
                        if n_match == k_actual:
                            next_exact = int(target_preds[k_actual])
                            bonus_tokens += 1
                        else:
                            next_exact = int(target_preds[n_match])
                        committed.append(next_exact)
                        if next_exact == eos_token_id:
                            hit_eos = True

                    for t in committed:
                        if t == tok_think:
                            cur_mode = "thinking"
                        elif t == tok_text:
                            cur_mode = "answer"
                        elif t in (tok_end, tok_eos_s, eos_token_id):
                            cur_mode = "other"

                    generated.extend(committed)
                    if hit_eos or len(generated) >= max_new_tokens:
                        break

                    # 4. Target O(1) Cache Rollback & Append-Only DSpark Context Injection
                    n_committed_positions = 1 + n_match
                    n_reject = k_actual - n_match

                    _sync()
                    tr0 = time.perf_counter()
                    if using_native_crop:
                        target_kv.crop(-n_reject if n_reject > 0 else 0)
                    elif hasattr(target_kv, "crop"):
                        target_kv.crop(cached_len + n_committed_positions)
                    _sync()
                    rollback_ms += (time.perf_counter() - tr0) * 1000.0

                    _sync()
                    ti0 = time.perf_counter()
                    accepted_feats = verify_feats[:, :n_committed_positions, :, :]
                    acc_pos = torch.arange(cached_len, cached_len + n_committed_positions, dtype=torch.long, device=device)
                    ctx_cache, f_rnn_anchor = dspark_draft.inject_target_features(accepted_feats, acc_pos, ctx_cache)
                    _sync()
                    inject_ms += (time.perf_counter() - ti0) * 1000.0

                    cached_len += n_committed_positions
    finally:
        tap.detach()

    _sync()
    e2e_ms = (time.perf_counter() - t_total_start) * 1000.0
    n_gen = len(generated)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2) if use_cuda else None
    return {
        "generated_ids": generated,
        "drafter": "official_dspark_mtp",
        "target_passes": target_passes,
        "draft_k": draft_k,
        "rollback_mode": "native_crop_append_only_draft" if use_native_crop else "crop_append_only_draft",
        "verify_rounds": verify_rounds,
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "bonus_tokens": bonus_tokens,
        "acceptance_rate": round(total_accepted / max(1, total_drafted), 4),
        "mean_accepted_drafts_per_round": round(total_accepted / max(1, verify_rounds), 3),
        "mean_tokens_per_verify_round": round((n_gen - 1) / max(1, verify_rounds), 3) if verify_rounds else float(n_gen),
        "thinking_drafted": thinking_drafted,
        "thinking_accepted": thinking_accepted,
        "thinking_acceptance_rate": round(thinking_accepted / thinking_drafted, 4) if thinking_drafted else None,
        "answer_drafted": answer_drafted,
        "answer_accepted": answer_accepted,
        "answer_acceptance_rate": round(answer_accepted / answer_drafted, 4) if answer_drafted else None,
        "prefill_ms": round(prefill_ms, 2),
        "inject_ms": round(inject_ms, 2),
        "draft_ms": round(draft_ms, 2),
        "verify_ms": round(verify_ms, 2),
        "rollback_ms": round(rollback_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "ms_per_tok": round(e2e_ms / max(1, n_gen), 2),
        "peak_vram_mb": peak_vram_mb,
    }


def _classify_profiler_op(op_name: str) -> str:
    n = op_name.lower()
    if any(k in n for k in ("conv1d", "unfold", "flip")):
        return "short_conv"
    if any(k in n for k in ("one_hot", "nonzero", "where", "index_add", "topk", "scatter", "gather", "index")):
        return "moe_routing_and_dispatch"
    if any(k in n for k in ("addmm", "mm", "bmm", "matmul", "linear", "gemm", "cublas")):
        return "linear_gemm_gemv"
    if any(k in n for k in ("softmax", "scaled_dot_product", "sdpa")):
        return "attention_softmax"
    if any(k in n for k in ("rsqrt", "pow", "tanh", "sigmoid", "silu", "mul", "add", "div", "clamp", "mean", "sum")):
        return "elementwise_norm_softcap"
    if any(k in n for k in ("cat", "copy_", "clone", "contiguous", "slice", "view", "reshape", "transpose", "permute", "to", "empty")):
        return "tensor_layout_and_cache"
    return "other"


def _summarize_torch_profiler(prof: Any, n_iters: int, wall_ms_per_iter: float) -> dict[str, Any]:
    key_avgs = prof.key_averages()
    cat_cuda_us: dict[str, float] = {}
    cat_cpu_us: dict[str, float] = {}
    cat_calls: dict[str, int] = {}
    top_ops: list[dict[str, Any]] = []

    total_cuda_us = 0.0
    total_cpu_us = 0.0
    for evt in key_avgs:
        cuda_us = float(getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0)) or 0.0)
        cpu_us = float(getattr(evt, "self_cpu_time_total", 0.0) or 0.0)
        calls = int(getattr(evt, "count", 0))
        cat = _classify_profiler_op(evt.key)
        cat_cuda_us[cat] = cat_cuda_us.get(cat, 0.0) + cuda_us
        cat_cpu_us[cat] = cat_cpu_us.get(cat, 0.0) + cpu_us
        cat_calls[cat] = cat_calls.get(cat, 0) + calls
        total_cuda_us += cuda_us
        total_cpu_us += cpu_us
        top_ops.append({
            "op": evt.key,
            "category": cat,
            "calls_per_iter": round(calls / max(1, n_iters), 1),
            "self_cuda_ms_per_iter": round(cuda_us / (1000.0 * max(1, n_iters)), 4),
            "self_cpu_ms_per_iter": round(cpu_us / (1000.0 * max(1, n_iters)), 4),
        })

    top_ops.sort(key=lambda r: r["self_cpu_ms_per_iter"] + r["self_cuda_ms_per_iter"], reverse=True)
    total_cuda_ms = total_cuda_us / (1000.0 * max(1, n_iters))
    total_cpu_ms = total_cpu_us / (1000.0 * max(1, n_iters))
    python_overhead_ms = max(0.0, wall_ms_per_iter - total_cuda_ms)

    categories = {}
    for cat in sorted(set(cat_cuda_us) | set(cat_cpu_us)):
        c_ms = cat_cuda_us.get(cat, 0.0) / (1000.0 * max(1, n_iters))
        p_ms = cat_cpu_us.get(cat, 0.0) / (1000.0 * max(1, n_iters))
        categories[cat] = {
            "self_cuda_ms": round(c_ms, 3),
            "self_cuda_pct": round(100.0 * c_ms / max(1e-6, total_cuda_ms), 2),
            "self_cpu_ms": round(p_ms, 3),
            "self_cpu_pct": round(100.0 * p_ms / max(1e-6, total_cpu_ms), 2),
            "calls_per_iter": round(cat_calls.get(cat, 0) / max(1, n_iters), 1),
        }

    return {
        "n_iters": n_iters,
        "wall_ms_per_iter": round(wall_ms_per_iter, 3),
        "total_self_cuda_ms_per_iter": round(total_cuda_ms, 3),
        "total_self_cpu_ms_per_iter": round(total_cpu_ms, 3),
        "estimated_host_launch_gap_ms": round(python_overhead_ms, 3),
        "cuda_utilization_ratio": round(total_cuda_ms / max(1e-6, wall_ms_per_iter), 4),
        "categories": categories,
        "top_15_ops": top_ops[:15],
    }


def profile_eager_decode_breakdown(
    target_model: Any,
    base_inputs: dict[str, Any],
    *,
    dspark_draft: DSparkMTPDraftModel | None = None,
    n_iters: int = 8,
) -> dict[str, Any]:
    """Run `torch.profiler` + module-level CUDA-event timers across decode / verify / draft regimes.

    Measures:
      1. `loop=3` single-token decode (`seqlen=1`)
      2. `loop=3` parallel verify (`seqlen=5`, i.e., `K=4`)
      3. `loop=3` parallel verify (`seqlen=8`, i.e., `K=7` for DSpark)
      4. `loop=1` single-token draft (`seqlen=1`, 24L)
      5. Official `mtp.safetensors` DSpark block draft (`3L` block=8 + 7-step RNN Markov)
    Also counts exact unique routed MoE experts hit per layer as a function of `seqlen`.
    """
    from torch.profiler import ProfilerActivity, profile

    device = getattr(target_model, "device", base_inputs["input_ids"].device)
    use_cuda = torch.cuda.is_available() and getattr(device, "type", "cpu") == "cuda"
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA] if use_cuda else [ProfilerActivity.CPU]

    lang_model = target_model.model.language_model
    module_timers: dict[str, list[float]] = {}
    unique_experts_per_layer: list[int] = []

    def _measure_regime(label: str, passes: int, step_len: int) -> dict[str, Any]:
        apply_loop_num_passes(target_model, passes)
        cache = _try_create_native_recording_cache(target_model)
        with torch.inference_mode():
            out_pre = target_model(**base_inputs, cache=cache, use_cache=True)
            kv = _get_out_cache(out_pre)
            kv.crop(0)
            prompt_len = int(base_inputs["input_ids"].shape[-1])
            seed_tok = int(out_pre.logits[:, -1, :].argmax(dim=-1).item())
            step_ids = torch.full((1, step_len), seed_tok, dtype=torch.long, device=device)

            # Warmup 2 steps with rollback so cache stays at prompt_len
            for _ in range(2):
                _ = _forward_step(target_model, step_ids, kv, prompt_len, device, use_cache_kwarg=True)
                kv.crop(-step_len)

            # Module-level timing + unique expert count pass (single clean pass)
            module_timers.clear()
            unique_experts_per_layer.clear()
            handles = []
            start_events: dict[int, Any] = {}

            def _make_hooks(bucket: str):
                def _pre(m, _inp):
                    if use_cuda:
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        start_events[id(m)] = ev
                    else:
                        start_events[id(m)] = time.perf_counter()

                def _post(m, _inp, _out):
                    if use_cuda:
                        ev_end = torch.cuda.Event(enable_timing=True)
                        ev_end.record()
                        torch.cuda.synchronize(device)
                        dt = start_events[id(m)].elapsed_time(ev_end)
                    else:
                        dt = (time.perf_counter() - start_events[id(m)]) * 1000.0
                    module_timers.setdefault(bucket, []).append(float(dt))

                return _pre, _post

            def _moe_gate_post(_m, _inp, out):
                # Inkling2LoopTopKRouter returns (logits, weights, selected_experts)
                if isinstance(out, tuple) and len(out) >= 3 and isinstance(out[2], torch.Tensor):
                    unique_experts_per_layer.append(int(torch.unique(out[2]).numel()))

            for lyr in lang_model.layers:
                for attr, bname in (
                    ("self_attn", "self_attn"),
                    ("mlp", "sparse_moe_mlp"),
                    ("post_attention_convolution", "post_conv"),
                    ("post_mlp_convolution", "post_conv"),
                ):
                    sub = getattr(lyr, attr, None)
                    if sub is not None:
                        pre_h, post_h = _make_hooks(bname)
                        handles.append(sub.register_forward_pre_hook(pre_h))
                        handles.append(sub.register_forward_hook(post_h))
                gate = getattr(getattr(lyr, "mlp", None), "gate", None)
                if gate is not None:
                    handles.append(gate.register_forward_hook(_moe_gate_post))

            pre_lm, post_lm = _make_hooks("lm_head")
            handles.append(target_model.lm_head.register_forward_pre_hook(pre_lm))
            handles.append(target_model.lm_head.register_forward_hook(post_lm))

            try:
                _ = _forward_step(target_model, step_ids, kv, prompt_len, device, use_cache_kwarg=True)
                kv.crop(-step_len)
            finally:
                for h in handles:
                    h.remove()

            mod_summary = {
                k: {"total_ms": round(sum(v), 3), "calls": len(v), "mean_ms": round(sum(v) / max(1, len(v)), 4)}
                for k, v in module_timers.items()
            }
            mean_unique_exp = round(sum(unique_experts_per_layer) / max(1, len(unique_experts_per_layer)), 2)

            # Full torch.profiler run (without per-module sync overhead)
            if use_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with profile(activities=activities, record_shapes=False) as prof:
                for _ in range(n_iters):
                    _ = _forward_step(target_model, step_ids, kv, prompt_len, device, use_cache_kwarg=True)
                    kv.crop(-step_len)
            if use_cuda:
                torch.cuda.synchronize(device)
            wall_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_iters)

            summary = _summarize_torch_profiler(prof, n_iters, wall_ms)
            summary["label"] = label
            summary["passes"] = passes
            summary["step_len"] = step_len
            summary["mean_unique_experts_per_layer"] = mean_unique_exp
            summary["total_expert_invocations_per_step"] = sum(unique_experts_per_layer)
            summary["module_breakdown_ms"] = mod_summary
            return summary

    results: dict[str, Any] = {}
    results["loop3_decode_seq1"] = _measure_regime("loop3_decode_seq1", passes=3, step_len=1)
    results["loop3_verify_seq5"] = _measure_regime("loop3_verify_seq5", passes=3, step_len=5)
    results["loop3_verify_seq8"] = _measure_regime("loop3_verify_seq8", passes=3, step_len=8)
    results["loop1_draft_seq1"] = _measure_regime("loop1_draft_seq1", passes=1, step_len=1)

    if dspark_draft is not None:
        apply_loop_num_passes(target_model, 3)
        tap = _TargetFeatureTap(target_model, dspark_draft.target_layer_ids)
        tap.attach()
        try:
            with torch.inference_mode():
                tap.reset()
                out_pre = target_model(**base_inputs, use_cache=False)
                prompt_len = int(base_inputs["input_ids"].shape[-1])
                seed_tok = int(out_pre.logits[:, -1, :].argmax(dim=-1).item())
                feats = tap.get_stacked_features()
                ctx_cache = dspark_draft.init_ctx_cache()
                pre_pos = torch.arange(0, prompt_len, dtype=torch.long, device=device)
                ctx_cache, f_rnn = dspark_draft.inject_target_features(feats, pre_pos, ctx_cache)

                for _ in range(2):
                    _ = dspark_draft.draft_block(seed_tok, f_rnn, anchor_pos=prompt_len, ctx_cache=ctx_cache, num_draft_tokens=7)

                if use_cuda:
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with profile(activities=activities, record_shapes=False) as prof:
                    for _ in range(n_iters):
                        _ = dspark_draft.draft_block(seed_tok, f_rnn, anchor_pos=prompt_len, ctx_cache=ctx_cache, num_draft_tokens=7)
                if use_cuda:
                    torch.cuda.synchronize(device)
                wall_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_iters)
                d_sum = _summarize_torch_profiler(prof, n_iters, wall_ms)
                d_sum["label"] = "dspark_mtp_draft_k7"
                d_sum["step_len"] = 8
                results["dspark_mtp_draft_k7"] = d_sum
        finally:
            tap.detach()

    return results
