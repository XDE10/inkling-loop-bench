"""Phase 9 B2: Zero-Training Prelude + Pass-1 Shared-Cache Self-Speculative Decoding.

Exploits the exact three-stage looped decomposition of `Inkling2LoopTextModel`:
  - Prelude (`layers[0..5]`, slots `0..5`): identical across Draft (`loop=1`) and Verify (`loop=3`).
  - Core Pass 1 (`layers[6..17]`, slots `6..17`, `messages=None`): identical across Draft & Verify.
  - Core Pass 2..P (`layers[6..17]`, slots `24..47`): Verify only.
  - Coda (`layers[18..23]`): Draft uses an isolated 6-layer `draft_coda_cache` (slots `18..23`);
    Verify uses `shared_cache` slots `18..23`.

Key systems improvements over Phase 8B separate-cache self-speculative decoding:
  1. Unified single Prefill (1× Prelude+Pass1+Pass2..P+Verify Coda + 6-layer Draft Coda instead of 2× full prefill).
  2. 25% smaller KV/short-conv cache footprint: `54` active cache layers (`48` shared + `6` draft Coda)
     versus `72` active cache layers (`48` target + `24` draft).
  3. Verify skips the entire 18-layer `K+1` parallel Prelude+Pass1 pass! It only computes 1 single-token
     Prelude+Pass1 tail (`draft_tokens[-1]`), concatenates the stashed GPU hidden/block states from Draft,
     and executes only `Core Pass 2..P` (24L) + `Verify Coda` (6L) = **30 layers** over `K+1` positions.
  4. Native O(1) `DynamicCache` `activate_past_recording()` + `crop(-n)` rollback on all 54 active slots,
     zero `pending_draft_catchup` drift, and built-in forward-equivalence gate vs stock `model.forward()`.
"""

from __future__ import annotations

import copy
import time
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from .backends.transformers_backend import (
    END_MSG_TOKEN,
    EOS_SAMPLING_TOKEN,
    TEXT_START_TOKEN,
    THINK_START_TOKEN,
    apply_loop_num_passes,
)


class _CacheSliceView:
    """Zero-copy view exposing a 6-layer `[sliding×5, full×1]` slice of a `DynamicCache`
    to `transformers` mask & relative-distance builders so Pass 2..P and Coda see exact
    `past_seen_tokens` even when Prelude+Pass1 slots `0..17` are temporarily ahead."""

    def __init__(self, base_cache: Any, start_idx: int, end_idx: int):
        self.layers = base_cache.layers[start_idx:end_idx]
        self._base = base_cache

    @property
    def is_sliding(self) -> list[bool]:
        return [bool(getattr(l, "is_sliding", False)) for l in self.layers]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if not self.layers or layer_idx >= len(self.layers):
            return 0
        return int(self.layers[layer_idx].get_seq_length())

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.layers[layer_idx].get_mask_sizes(query_length)

    def get_query_offset(self, layer_idx: int) -> int:
        lyr = self.layers[layer_idx]
        if hasattr(lyr, "get_query_offset"):
            return int(lyr.get_query_offset())
        return int(lyr.get_seq_length())

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        lyr = self.layers[layer_idx]
        if hasattr(lyr, "get_max_length"):
            return int(lyr.get_max_length())
        return -1

    def __len__(self) -> int:
        return len(self.layers)


def _make_cache_slice_view(base_cache: Any, start_idx: int, end_idx: int) -> Any:
    """Return a zero-copy authentic `DynamicCache` view (or `_CacheSliceView` fallback)
    over `base_cache.layers[start_idx:end_idx]`."""
    try:
        from transformers.cache_utils import DynamicCache

        view = DynamicCache()
        view.layers = base_cache.layers[start_idx:end_idx]
        return view
    except Exception:
        return _CacheSliceView(base_cache, start_idx, end_idx)


def _crop_cache_slots(cache: Any, slot_indices: range | list[int], tokens_to_remove: int) -> None:
    """Apply native `transformers >= 5.24` O(1) `crop(-n)` / `crop(0)` only on active slots."""
    for idx in slot_indices:
        lyr = cache.layers[idx]
        if getattr(lyr, "is_initialized", True):
            lyr.crop(tokens_to_remove)


def _create_expanded_recording_caches(model: Any, target_passes: int) -> tuple[Any, Any]:
    """Create `(shared_cache[48], draft_coda_cache[24 with only 18..23 active])` with past recording."""
    from transformers.cache_utils import DynamicCache

    lang_model = model.model.language_model
    text_cfg = lang_model.config
    apply_loop_num_passes(model, target_passes)

    loop_start = int(text_cfg.loop_layer_index_start)
    loop_end = int(text_cfg.loop_layer_index_end)

    shared_cache = DynamicCache(config=text_cfg)
    if len(shared_cache.layers) == int(text_cfg.num_hidden_layers):
        loop_layers = shared_cache.layers[loop_start:loop_end]
        shared_cache.layers += [copy.deepcopy(l) for l in loop_layers * (target_passes - 1)]
    shared_cache.activate_past_recording()

    draft_coda_cache = DynamicCache(config=text_cfg)
    draft_coda_cache.activate_past_recording()
    return shared_cache, draft_coda_cache


def _build_masks_and_rel_dist(
    lang_model: Any,
    inputs_embeds: Any,
    cache_view: Any,
    past_seen_tokens: int,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Build exact `position_ids`, `causal_mask_mapping`, and `relative_distance_mapping`
    matching `Inkling2LoopTextModel.forward`."""
    import torch
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    q_len = int(inputs_embeds.shape[1])
    device = inputs_embeds.device
    position_ids = (torch.arange(q_len, device=device, dtype=torch.long) + past_seen_tokens).unsqueeze(0)
    attn_mask = torch.ones((inputs_embeds.shape[0], past_seen_tokens + q_len), dtype=torch.long, device=device)

    mask_kwargs = {
        "config": lang_model.config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attn_mask,
        "cache": cache_view,
        "position_ids": position_ids,
    }
    causal_mask_mapping = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    relative_distance_mapping = {
        "full_attention": get_relative_distance(inputs_embeds, cache_view, is_sliding=False),
        "sliding_attention": get_relative_distance(inputs_embeds, cache_view, is_sliding=True),
    }
    return position_ids, causal_mask_mapping, relative_distance_mapping


def _prepare_multimodal_inputs_embeds(model: Any, base_inputs: dict[str, Any]) -> Any:
    """Embed text tokens and scatter vision encoder features identically to `Inkling2LoopModel.forward`."""
    import torch

    inner = model.model
    input_ids = base_inputs["input_ids"]
    inputs_embeds = inner.get_input_embeddings()(input_ids)
    pixel_values = base_inputs.get("pixel_values")
    image_grid_thw = base_inputs.get("image_grid_thw")
    if pixel_values is not None:
        img_out = inner.get_image_features(pixel_values, image_grid_thw, return_dict=True)
        image_embeds = torch.cat(img_out.pooler_output).to(inputs_embeds.device, inputs_embeds.dtype)
        special_mask = inner.get_placeholder_mask(input_ids, inputs_embeds, image_embeds, inner.config.image_token_id)
        inputs_embeds = inputs_embeds.masked_scatter(special_mask, image_embeds)
    return inputs_embeds


def _run_prelude_and_pass1(
    lang_model: Any,
    inputs_embeds: Any,
    shared_cache: Any,
    past_seen_tokens: int,
) -> tuple[Any, Any, Any, Any]:
    """Run Prelude (`0..loop_start-1`) and Core Pass 1 (`loop_start..loop_end-1`) on `shared_cache[0..17]`."""
    import torch

    cfg = lang_model.config
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)

    cache_view = _make_cache_slice_view(shared_cache, 0, loop_start)
    position_ids, masks, rel_dist = _build_masks_and_rel_dist(lang_model, inputs_embeds, cache_view, past_seen_tokens)

    hidden_states = inputs_embeds
    block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

    for decoder_layer in lang_model.layers[:loop_start]:
        new_h = decoder_layer(
            hidden_states,
            block_states,
            attention_mask=masks[decoder_layer.attention_type],
            relative_distance=rel_dist[decoder_layer.attention_type],
            conv_mask=masks["linear_attention"],
            cache=shared_cache,
            position_ids=position_ids,
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_h

    pre_loop_h, pre_loop_blocks = hidden_states, block_states

    for decoder_layer in lang_model.layers[loop_start:loop_end]:
        new_h = decoder_layer(
            hidden_states,
            block_states,
            attention_mask=masks[decoder_layer.attention_type],
            relative_distance=rel_dist[decoder_layer.attention_type],
            conv_mask=masks["linear_attention"],
            cache=shared_cache,
            position_ids=position_ids,
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_h

    return pre_loop_h, pre_loop_blocks, hidden_states, block_states


def _run_coda_and_logits(
    model: Any,
    hidden_states: Any,
    block_states: Any,
    coda_cache: Any,
    past_seen_tokens: int,
    *,
    return_logits: bool = True,
) -> Any | None:
    """Run Coda (`loop_end..num_hidden_layers-1`) on `coda_cache[loop_end..23]` + final head."""
    import torch

    lang_model = model.model.language_model
    cfg = lang_model.config
    loop_end = int(cfg.loop_layer_index_end)
    num_phys = int(cfg.num_hidden_layers)

    cache_view = _make_cache_slice_view(coda_cache, loop_end, num_phys)
    position_ids, masks, rel_dist = _build_masks_and_rel_dist(lang_model, hidden_states, cache_view, past_seen_tokens)

    in_dtype = hidden_states.dtype
    for decoder_layer in lang_model.layers[loop_end:]:
        new_h = decoder_layer(
            hidden_states,
            block_states,
            attention_mask=masks[decoder_layer.attention_type],
            relative_distance=rel_dist[decoder_layer.attention_type],
            conv_mask=masks["linear_attention"],
            cache=coda_cache,
            position_ids=position_ids,
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_h

    if not return_logits:
        return None

    hidden_states = lang_model.final_input(block_states, hidden_states)[0]
    hidden_states = lang_model.norm(hidden_states).to(in_dtype)
    logits = model.lm_head(hidden_states).float()
    if hasattr(model, "logit_softcap") and model.logit_softcap is not None:
        logits = model.logit_softcap(logits)
    return logits


def _run_passes_2_to_P_and_verify_coda(
    model: Any,
    pre_loop_h: Any,
    pre_loop_blocks: Any,
    p1_h: Any,
    p1_blocks: Any,
    shared_cache: Any,
    past_seen_tokens: int,
    target_passes: int,
) -> Any:
    """Skip Prelude & Pass 1 completely; run Core Passes `2..target_passes` (`24..47`) + Verify Coda (`18..23`)."""
    import torch

    lang_model = model.model.language_model
    cfg = lang_model.config
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)
    num_phys = int(cfg.num_hidden_layers)
    num_loop_layers = loop_end - loop_start
    num_pre_loop_blocks = int(pre_loop_blocks.shape[-2])

    # Build masks & relative distances from Verify Coda slots `18..23` (which are still at `past_seen_tokens`!)
    cache_view = _make_cache_slice_view(shared_cache, loop_end, num_phys)
    position_ids, masks, rel_dist = _build_masks_and_rel_dist(lang_model, pre_loop_h, cache_view, past_seen_tokens)

    hidden_states, block_states = p1_h, p1_blocks
    for loop_idx in range(1, target_passes):
        previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
        previous_hidden_states = hidden_states
        hidden_states, block_states = pre_loop_h, pre_loop_blocks

        cache_offset = num_phys + (loop_idx - 1) * num_loop_layers - loop_start
        for loop_layer_idx, decoder_layer in enumerate(lang_model.layers[loop_start:loop_end]):
            messages = lang_model.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
            new_h = decoder_layer(
                hidden_states,
                block_states,
                messages,
                attention_mask=masks[decoder_layer.attention_type],
                relative_distance=rel_dist[decoder_layer.attention_type],
                conv_mask=masks["linear_attention"],
                cache=shared_cache,
                cache_offset=cache_offset,
                position_ids=position_ids,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h

    # Verify Coda (`18..23`, slots `18..23` of `shared_cache`)
    in_dtype = pre_loop_h.dtype
    for decoder_layer in lang_model.layers[loop_end:]:
        new_h = decoder_layer(
            hidden_states,
            block_states,
            attention_mask=masks[decoder_layer.attention_type],
            relative_distance=rel_dist[decoder_layer.attention_type],
            conv_mask=masks["linear_attention"],
            cache=shared_cache,
            position_ids=position_ids,
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_h

    hidden_states = lang_model.final_input(block_states, hidden_states)[0]
    hidden_states = lang_model.norm(hidden_states).to(in_dtype)
    logits = model.lm_head(hidden_states).float()
    if hasattr(model, "logit_softcap") and model.logit_softcap is not None:
        logits = model.logit_softcap(logits)
    return logits


def verify_shared_forward_equivalence(
    model: Any,
    base_inputs: dict[str, Any],
    *,
    target_passes: int = 3,
    n_decode_steps: int = 5,
) -> dict[str, Any]:
    """Strict equivalence gate verifying split Prelude+Pass1 -> Pass2..P+Coda matches stock `model.forward`."""
    import torch
    from transformers.cache_utils import DynamicCache

    lang_model = model.model.language_model
    text_cfg = lang_model.config
    device = getattr(model, "device", base_inputs["input_ids"].device)
    apply_loop_num_passes(model, target_passes)

    with torch.inference_mode():
        # 1. Reference stock forward (prefill + n_decode_steps)
        ref_cache = DynamicCache(config=text_cfg)
        ref_cache.activate_past_recording()
        ref_out = model(**base_inputs, cache=ref_cache, use_cache=True)
        ref_cache.crop(0)
        ref_prefill_logits = ref_out.logits[:, -1, :].float()

        # 2. Split forward (prefill + n_decode_steps)
        shared_cache, _ = _create_expanded_recording_caches(model, target_passes)
        inputs_embeds = _prepare_multimodal_inputs_embeds(model, base_inputs)
        prompt_len = int(inputs_embeds.shape[1])
        pre_h, pre_b, p1_h, p1_b = _run_prelude_and_pass1(lang_model, inputs_embeds, shared_cache, past_seen_tokens=0)
        split_prefill_logits = _run_passes_2_to_P_and_verify_coda(
            model, pre_h, pre_b, p1_h, p1_b, shared_cache, past_seen_tokens=0, target_passes=target_passes
        )[:, -1, :].float()
        _crop_cache_slots(shared_cache, range(len(shared_cache.layers)), 0)

        prefill_max_diff = float((ref_prefill_logits - split_prefill_logits).abs().max().item())
        prefill_top1_match = int(ref_prefill_logits.argmax(-1).item()) == int(split_prefill_logits.argmax(-1).item())

        # Multi-step decode equivalence
        tok = int(ref_prefill_logits.argmax(-1).item())
        step_diffs: list[float] = []
        step_matches: list[bool] = []
        cur_pos = prompt_len
        for _ in range(n_decode_steps):
            t_in = torch.tensor([[tok]], dtype=torch.long, device=device)
            attn_m = torch.ones((1, cur_pos + 1), dtype=torch.long, device=device)
            c_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
            r_out = model(input_ids=t_in, attention_mask=attn_m, cache=ref_cache, cache_position=c_pos, use_cache=True)
            ref_cache.crop(0)
            r_log = r_out.logits[:, -1, :].float()

            emb = lang_model.embed_tokens(t_in)
            sh_pre_h, sh_pre_b, sh_p1_h, sh_p1_b = _run_prelude_and_pass1(lang_model, emb, shared_cache, past_seen_tokens=cur_pos)
            s_log = _run_passes_2_to_P_and_verify_coda(
                model, sh_pre_h, sh_pre_b, sh_p1_h, sh_p1_b, shared_cache, past_seen_tokens=cur_pos, target_passes=target_passes
            )[:, -1, :].float()
            _crop_cache_slots(shared_cache, range(len(shared_cache.layers)), 0)

            step_diffs.append(round(float((r_log - s_log).abs().max().item()), 6))
            step_matches.append(int(r_log.argmax(-1).item()) == int(s_log.argmax(-1).item()))
            tok = int(r_log.argmax(-1).item())
            cur_pos += 1

    return {
        "prefill_max_abs_logit_diff": round(prefill_max_diff, 6),
        "prefill_top1_match": prefill_top1_match,
        "decode_step_max_abs_logit_diffs": step_diffs,
        "decode_step_top1_matches": step_matches,
        "all_top1_match": prefill_top1_match and all(step_matches),
        "max_diff_overall": round(max([prefill_max_diff] + step_diffs), 6),
    }


def shared_cache_speculative_generate(
    model: Any,
    base_inputs: dict[str, Any],
    *,
    tokenizer: Any = None,
    target_passes: int = 3,
    draft_k: int = 4,
    max_new_tokens: int = 256,
    eos_token_id: int | None = None,
) -> dict[str, Any]:
    """Zero-training Prelude + Pass-1 Shared-Cache Self-Speculative Decoding (`loop=1` -> `loop=target_passes`)."""
    import torch

    if draft_k < 1:
        raise ValueError(f"draft_k must be >= 1, got {draft_k}")
    if target_passes < 2:
        raise ValueError(f"target_passes must be >= 2 for shared-cache loop speculation, got {target_passes}")

    lang_model = model.model.language_model
    cfg = lang_model.config
    loop_end = int(cfg.loop_layer_index_end)
    num_phys = int(cfg.num_hidden_layers)
    device = getattr(model, "device", base_inputs["input_ids"].device)
    use_cuda = torch.cuda.is_available() and getattr(device, "type", "cpu") == "cuda"

    if eos_token_id is None:
        cfg_eos = getattr(getattr(model, "config", None), "eos_token_id", 200006)
        eos_token_id = int(cfg_eos[0]) if isinstance(cfg_eos, (list, tuple)) else int(cfg_eos)

    tok_think = tokenizer.convert_tokens_to_ids(THINK_START_TOKEN) if tokenizer is not None else 200008
    tok_text = tokenizer.convert_tokens_to_ids(TEXT_START_TOKEN) if tokenizer is not None else 200004
    tok_end = tokenizer.convert_tokens_to_ids(END_MSG_TOKEN) if tokenizer is not None else 200010
    tok_eos_s = tokenizer.convert_tokens_to_ids(EOS_SAMPLING_TOKEN) if tokenizer is not None else eos_token_id

    def _sync():
        if use_cuda:
            torch.cuda.synchronize(device)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    _sync()
    t_total_start = time.perf_counter()

    with torch.inference_mode():
        shared_cache, draft_coda_cache = _create_expanded_recording_caches(model, target_passes)
        n_shared_slots = len(shared_cache.layers)  # 48 for target_passes=3
        coda_slots = range(loop_end, num_phys)     # 18..23 (6 layers)
        active_cache_layers = n_shared_slots + len(coda_slots)  # 54 vs 72 in Phase 8B

        # 1. Unified single Prefill (1× Prelude + Pass 1 shared, then Pass 2..P + Verify Coda + 6L Draft Coda)
        t_pre0 = time.perf_counter()
        inputs_embeds = _prepare_multimodal_inputs_embeds(model, base_inputs)
        prompt_len = int(inputs_embeds.shape[1])

        pre_h, pre_b, p1_h, p1_b = _run_prelude_and_pass1(lang_model, inputs_embeds, shared_cache, past_seen_tokens=0)
        verify_pre_logits = _run_passes_2_to_P_and_verify_coda(
            model, pre_h, pre_b, p1_h, p1_b, shared_cache, past_seen_tokens=0, target_passes=target_passes
        )
        first_tok = int(verify_pre_logits[:, -1, :].argmax(dim=-1).item())

        # Populate Draft Coda (only 6 layers!) from the already-computed Pass 1 prefill states
        _run_coda_and_logits(model, p1_h, p1_b, draft_coda_cache, past_seen_tokens=0, return_logits=False)
        _crop_cache_slots(shared_cache, range(n_shared_slots), 0)
        _crop_cache_slots(draft_coda_cache, coda_slots, 0)
        _sync()
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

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

        draft_ms = 0.0
        verify_tail_p1_ms = 0.0
        verify_p23_coda_ms = 0.0
        draft_coda_catchup_ms = 0.0
        rollback_ms = 0.0

        if first_tok != eos_token_id and max_new_tokens > 1:
            while len(generated) < max_new_tokens:
                rem = max_new_tokens - len(generated)
                k_cur = min(draft_k, rem)
                if k_cur <= 0:
                    break

                # 2. Draft K tokens: Prelude+Pass1 writes `shared_cache[0..17]` + stashes states;
                #    Draft Coda runs on `draft_coda_cache[18..23]`.
                _sync()
                td0 = time.perf_counter()
                buf_pre_h: list[torch.Tensor] = []
                buf_pre_b: list[torch.Tensor] = []
                buf_p1_h: list[torch.Tensor] = []
                buf_p1_b: list[torch.Tensor] = []
                draft_tokens: list[int] = []
                draft_modes: list[str] = []

                cur_tok = generated[-1]
                sim_mode = cur_mode
                for j in range(k_cur):
                    pos_j = cached_len + j
                    emb_j = lang_model.embed_tokens(torch.tensor([[cur_tok]], dtype=torch.long, device=device))
                    pre_h_j, pre_b_j, p1_h_j, p1_b_j = _run_prelude_and_pass1(
                        lang_model, emb_j, shared_cache, past_seen_tokens=pos_j
                    )
                    buf_pre_h.append(pre_h_j)
                    buf_pre_b.append(pre_b_j)
                    buf_p1_h.append(p1_h_j)
                    buf_p1_b.append(p1_b_j)

                    d_logits = _run_coda_and_logits(
                        model, p1_h_j, p1_b_j, draft_coda_cache, past_seen_tokens=pos_j, return_logits=True
                    )
                    d_tok = int(d_logits[:, -1, :].argmax(dim=-1).item())
                    draft_tokens.append(d_tok)
                    draft_modes.append(sim_mode)
                    if d_tok == tok_think:
                        sim_mode = "thinking"
                    elif d_tok == tok_text:
                        sim_mode = "answer"
                    elif d_tok in (tok_end, tok_eos_s, eos_token_id):
                        sim_mode = "other"
                    if d_tok == eos_token_id:
                        break
                    cur_tok = d_tok
                _sync()
                draft_ms += (time.perf_counter() - td0) * 1000.0
                k_actual = len(draft_tokens)

                # 3A. Verify tail: run Prelude+Pass1 for ONLY the final 1 token (`draft_tokens[-1]`)
                _sync()
                tvt0 = time.perf_counter()
                pos_tail = cached_len + k_actual
                emb_tail = lang_model.embed_tokens(torch.tensor([[draft_tokens[-1]]], dtype=torch.long, device=device))
                pre_h_t, pre_b_t, p1_h_t, p1_b_t = _run_prelude_and_pass1(
                    lang_model, emb_tail, shared_cache, past_seen_tokens=pos_tail
                )
                buf_pre_h.append(pre_h_t)
                buf_pre_b.append(pre_b_t)
                buf_p1_h.append(p1_h_t)
                buf_p1_b.append(p1_b_t)
                _sync()
                verify_tail_p1_ms += (time.perf_counter() - tvt0) * 1000.0

                # 3B. Verify core: concatenate K+1 stashed Prelude+Pass1 states and run ONLY Pass 2..P + Verify Coda (30L!)
                _sync()
                tvc0 = time.perf_counter()
                cat_pre_h = torch.cat(buf_pre_h, dim=1)
                cat_pre_b = torch.cat(buf_pre_b, dim=1)
                cat_p1_h = torch.cat(buf_p1_h, dim=1)
                cat_p1_b = torch.cat(buf_p1_b, dim=1)
                v_logits = _run_passes_2_to_P_and_verify_coda(
                    model,
                    cat_pre_h,
                    cat_pre_b,
                    cat_p1_h,
                    cat_p1_b,
                    shared_cache,
                    past_seen_tokens=cached_len,
                    target_passes=target_passes,
                )
                target_preds = v_logits[0].argmax(dim=-1).detach().cpu().tolist()
                _sync()
                verify_p23_coda_ms += (time.perf_counter() - tvc0) * 1000.0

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
                used_bonus = False
                if not hit_eos and len(generated) + len(committed) < max_new_tokens:
                    if n_match == k_actual:
                        next_exact = int(target_preds[k_actual])
                        bonus_tokens += 1
                        used_bonus = True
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

                # 4. Exact O(1) Native Rollback & Lazy 6-Layer Draft Coda Catchup (only on full accept!)
                new_cached_len = cached_len + 1 + n_match
                n_reject_shared = k_actual - n_match

                _sync()
                tr0 = time.perf_counter()
                _crop_cache_slots(shared_cache, range(n_shared_slots), -n_reject_shared if n_reject_shared > 0 else 0)
                if n_match == k_actual and used_bonus:
                    _crop_cache_slots(draft_coda_cache, coda_slots, 0)
                    _sync()
                    rollback_ms += (time.perf_counter() - tr0) * 1000.0

                    # Advance Draft Coda by 1 token (`draft_tokens[-1]`) using already-computed `(p1_h_t, p1_b_t)`!
                    tc0 = time.perf_counter()
                    _run_coda_and_logits(model, p1_h_t, p1_b_t, draft_coda_cache, past_seen_tokens=pos_tail, return_logits=False)
                    _crop_cache_slots(draft_coda_cache, coda_slots, 0)
                    _sync()
                    draft_coda_catchup_ms += (time.perf_counter() - tc0) * 1000.0
                else:
                    n_reject_dc = k_actual - 1 - n_match
                    _crop_cache_slots(draft_coda_cache, coda_slots, -n_reject_dc if n_reject_dc > 0 else 0)
                    _sync()
                    rollback_ms += (time.perf_counter() - tr0) * 1000.0

                cached_len = new_cached_len

    _sync()
    e2e_ms = (time.perf_counter() - t_total_start) * 1000.0
    n_gen = len(generated)
    verify_total_ms = verify_tail_p1_ms + verify_p23_coda_ms
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2) if use_cuda else None
    return {
        "generated_ids": generated,
        "drafter": "zero_training_shared_prelude_pass1",
        "draft_passes": 1,
        "target_passes": target_passes,
        "draft_k": draft_k,
        "rollback_mode": "native_crop_shared_prelude_pass1",
        "active_cache_layers": active_cache_layers,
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
        "draft_ms": round(draft_ms, 2),
        "verify_ms": round(verify_total_ms, 2),
        "verify_tail_p1_ms": round(verify_tail_p1_ms, 2),
        "verify_p23_coda_ms": round(verify_p23_coda_ms, 2),
        "draft_coda_catchup_ms": round(draft_coda_catchup_ms, 2),
        "rollback_ms": round(rollback_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "ms_per_tok": round(e2e_ms / max(1, n_gen), 2),
        "peak_vram_mb": peak_vram_mb,
    }
