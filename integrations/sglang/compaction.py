"""Core Attention Matching compaction hook for SGLang.

This module reads a request's KV cache out of SGLang's token pool, runs one of
the compaction methods from `compaction.compaction_methods.registry`, writes
the compacted K/V back into a smaller set of pool slots, and returns the
indices plus lengths needed by the rest of SGLang's pipeline.

It is deliberately framework-agnostic: the only SGLang types it touches are
the token-pool, req-to-token-pool, and allocator objects, and it does not
import SGLang at the module level -- the caller passes them in. That keeps
the compaction repo importable without SGLang installed.
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional, Tuple

import torch

from compaction.compaction_methods.registry import get_compaction_method
from evaluation.configs.utils import load_query_config

from .config import CompactionConfig

logger = logging.getLogger(__name__)


# Layout of a KV tensor expected by the compaction methods:
#   (batch, num_heads, seq_len, head_dim)
# SGLang's MHATokenToKVPool stores each layer's buffer as
#   (pool_size + page_size, num_heads, head_dim)
# so we gather along dim 0 to produce (seq_len, num_heads, head_dim) and then
# reshape to the 4D layout.


def _gather_layer_kv(
    buffer: torch.Tensor,
    slot_indices: torch.Tensor,
) -> torch.Tensor:
    """Read a single layer's K or V for a sequence out of the pool buffer.

    Parameters
    ----------
    buffer:
        Layer buffer of shape (pool_size, num_heads, head_dim).
    slot_indices:
        1D long tensor of token-level pool slot indices, length = seq_len.

    Returns
    -------
    tensor of shape (1, num_heads, seq_len, head_dim).
    """
    kv = buffer[slot_indices]  # (seq_len, num_heads, head_dim)
    kv = kv.permute(1, 0, 2).contiguous()  # (num_heads, seq_len, head_dim)
    return kv.unsqueeze(0)  # (1, num_heads, seq_len, head_dim)


def _scatter_layer_kv(
    buffer: torch.Tensor,
    slot_indices: torch.Tensor,
    compacted: torch.Tensor,
) -> None:
    """Write a compacted (1, num_heads, t, head_dim) tensor into pool slots."""
    # (1, num_heads, t, head_dim) -> (t, num_heads, head_dim)
    t_layer = compacted.squeeze(0).permute(1, 0, 2).contiguous()
    # Cast to pool dtype (pool may be quantized / different dtype than model fp).
    if t_layer.dtype != buffer.dtype:
        t_layer = t_layer.to(buffer.dtype)
    buffer[slot_indices] = t_layer


def _build_past_key_values(
    token_to_kv_pool: Any,
    kv_slot_indices: torch.Tensor,
    num_layers: int,
    start_layer: int = 0,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
    """Build a HuggingFace-style past_key_values tuple out of a pool."""
    layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for layer_id in range(start_layer, start_layer + num_layers):
        k_buf = token_to_kv_pool.get_key_buffer(layer_id)
        v_buf = token_to_kv_pool.get_value_buffer(layer_id)
        k = _gather_layer_kv(k_buf, kv_slot_indices)
        v = _gather_layer_kv(v_buf, kv_slot_indices)
        layers.append((k, v))
    return tuple(layers)


def compact_request_kv_in_pool(
    *,
    req: Any,
    token_to_kv_pool: Any,
    req_to_token_pool: Any,
    allocator: Any,
    model: Any,
    tokenizer: Any,
    config: CompactionConfig,
    num_layers: int,
    start_layer: int = 0,
    sliding_layer_indices: Optional[set] = None,
) -> Optional[Tuple[torch.Tensor, int, int]]:
    """Run Attention Matching compaction on a single completed-prefill request.

    The function:
      1. Reads every layer's K/V out of the pool for the request's slots.
      2. Invokes the configured compaction method to obtain per-layer
         (C1, beta, C2) tensors of shape (1, num_heads, t, head_dim).
      3. Allocates `t` fresh pool slots, scatters the compacted K/V into them.
      4. Frees the original slots and rewrites `req_to_token` so that
         positions `[0, t)` reference the new compacted slots.
      5. Returns `(new_slots, compacted_seqlen, original_seqlen)` so the caller
         can update per-request metadata and propagate it to the decode
         worker (e.g. through the disagg metadata buffers).

    Bias terms returned by the method (`beta`) are *dropped* for this
    integration per the first-pass scope ("don't worry about biases for
    now"). They can be re-added later by extending the attention kernel to
    consume a per-slot additive pre-softmax bias.

    Returns `None` when compaction is skipped (disabled, sequence too short,
    target equal to original length, etc.).
    """
    if not config.enabled:
        return None

    original_seqlen = int(len(req.fill_ids)) if getattr(req, "fill_ids", None) else 0
    if original_seqlen == 0:
        original_seqlen = int(len(getattr(req, "origin_input_ids", [])))
    if original_seqlen <= 0:
        return None

    if original_seqlen < config.min_compact_tokens:
        return None

    target_size = config.resolve_target(original_seqlen)
    if target_size >= original_seqlen:
        return None

    device = token_to_kv_pool.device
    req_pool_idx = int(req.req_pool_idx)

    # Slice out the request's current slot indices.
    kv_slot_indices = req_to_token_pool.req_to_token[
        req_pool_idx, :original_seqlen
    ].to(device=device, dtype=torch.int64)

    # 1. Read KV out of the pool into a (num_layers,) tuple of (K, V) tensors.
    past_key_values = _build_past_key_values(
        token_to_kv_pool=token_to_kv_pool,
        kv_slot_indices=kv_slot_indices,
        num_layers=num_layers,
        start_layer=start_layer,
    )

    # 2. Build an indices range honoring `preserve_tail_tokens`.
    if config.preserve_tail_tokens > 0:
        tail = min(config.preserve_tail_tokens, original_seqlen - 1)
        indices = range(0, original_seqlen - tail)
    else:
        indices = None  # compact the whole prefix

    # 3. Run compaction.
    method = get_compaction_method(
        config.method, method_kwargs=config.build_method_kwargs()
    )
    query_config = load_query_config(config.query_config_name)

    # We don't have the formatted context text here (SGLang works with token
    # ids, not strings). The query generator needs it only for methods that
    # run text-level self-study; for `context_prefill` / `repeat` and similar
    # token-level methods, it is re-derived inside the method. We pass an
    # empty string and rely on the method to handle it.
    formatted_context = getattr(req, "origin_input_text", None) or ""

    compacted_cache, _stats = method.compact_kv_cache(
        past_key_values=past_key_values,
        target_size=target_size,
        indices=indices,
        query_config=query_config,
        model=model,
        tokenizer=tokenizer,
        formatted_context=formatted_context,
        compute_stats=False,
        sliding_layer_indices=sliding_layer_indices,
    )

    # compacted_cache is ((C1, beta, C2), ...) with C1/C2 shape
    # (1, num_heads, t, head_dim) where t == target_size (padded to the
    # longest layer under nonuniform head budgets).
    compacted_seqlen = int(compacted_cache[0][0].shape[2])
    if compacted_seqlen >= original_seqlen:
        logger.warning(
            "Compaction produced no shrinkage (req=%s, orig=%d, compacted=%d)",
            getattr(req, "rid", "?"),
            original_seqlen,
            compacted_seqlen,
        )
        return None

    # 4. Allocate fresh pool slots for the compacted KV.
    new_slots = allocator.alloc(compacted_seqlen)
    if new_slots is None:
        logger.warning(
            "Allocator out of memory during compaction (req=%s, need=%d); "
            "keeping original KV cache.",
            getattr(req, "rid", "?"),
            compacted_seqlen,
        )
        return None
    new_slots = new_slots.to(device=device, dtype=torch.int64)

    # 5. Scatter compacted K/V into the new slots.
    for layer_offset, (C1, _beta, C2) in enumerate(compacted_cache):
        layer_id = start_layer + layer_offset
        k_buf = token_to_kv_pool.get_key_buffer(layer_id)
        v_buf = token_to_kv_pool.get_value_buffer(layer_id)
        # Nonuniform budgets can produce shorter layers padded to the max; trim.
        C1_t = C1[:, :, :compacted_seqlen, :]
        C2_t = C2[:, :, :compacted_seqlen, :]
        _scatter_layer_kv(k_buf, new_slots, C1_t)
        _scatter_layer_kv(v_buf, new_slots, C2_t)

    # 6. Free the original slots.
    allocator.free(kv_slot_indices)

    # 7. Rewrite req_to_token so the first `compacted_seqlen` logical positions
    #    point at the new compacted slots. Positions `[compacted_seqlen,
    #    original_seqlen)` are invalid after this -- the caller is responsible
    #    for updating `seq_lens` / `kv_committed_len` to reflect the new
    #    length and for passing `original_seqlen` through for position-id
    #    computation on the decode side.
    req_to_token_pool.req_to_token[req_pool_idx, :compacted_seqlen] = new_slots
    # Zero out the tail to avoid accidentally reading stale indices.
    req_to_token_pool.req_to_token[
        req_pool_idx, compacted_seqlen:original_seqlen
    ] = 0

    # Stash metadata on the req for downstream consumers.
    req.kv_compacted_seqlen = compacted_seqlen
    req.kv_original_seqlen = original_seqlen
    req.kv_position_offset = original_seqlen - compacted_seqlen

    # Downstream pieces (e.g. cache_unfinished_req, send_kv_chunk, decode
    # _pre_alloc) should consult `kv_compacted_seqlen` when computing
    # allocation / transfer sizes, and `kv_position_offset` when computing
    # position ids for the next decoded token.
    logger.info(
        "Compacted req %s: %d -> %d KV tokens (position_offset=%d)",
        getattr(req, "rid", "?"),
        original_seqlen,
        compacted_seqlen,
        original_seqlen - compacted_seqlen,
    )

    return new_slots, compacted_seqlen, original_seqlen
