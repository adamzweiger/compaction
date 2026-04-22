"""High-level prefill-time hook for SGLang disaggregated prefill.

Call `compaction_prefill_hook(scheduler, req)` from
`Scheduler.send_kv_chunk(req, last_chunk=True)` *before* the KV is handed to
`req.disagg_kv_sender.send(...)`. When compaction is enabled the req's pool
slots are rewritten in-place so the subsequent `send_kv_chunk` ships the
compacted cache over NIXL (or any other disagg backend).

Sequence-id correctness
-----------------------
After compaction the pool only stores `compacted_seqlen` tokens of KV, but
the model must continue to compute the *next* token's RoPE at position
`original_seqlen`. The hook:
  * stores both lengths on the `Req` (`kv_compacted_seqlen`,
    `kv_original_seqlen`, `kv_position_offset`),
  * trims `req.fill_ids` / `req.start_send_idx` so `send_kv_chunk` gathers
    only the `compacted_seqlen` real slots,
  * writes the `(compacted_seqlen, original_seqlen)` pair into the disagg
    metadata buffer under a dedicated key, so the decode worker can
    initialize its own metadata and apply a RoPE offset when computing
    position ids for decoded tokens.

The caller is still responsible for the SGLang-side patches that actually
consume `kv_position_offset` in the attention kernels and in the decode
worker's `_pre_alloc`; see `integrations/sglang/README.md`.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from .compaction import compact_request_kv_in_pool
from .config import CompactionConfig

logger = logging.getLogger(__name__)


def compaction_prefill_hook(
    scheduler: Any,
    req: Any,
    config: Optional[CompactionConfig] = None,
) -> None:
    """Run compaction for `req` and update scheduler-side state accordingly.

    This function is a no-op when compaction is disabled or skipped (short
    sequence, target >= original, allocator OOM, ...). It never raises --
    errors fall back to "no compaction for this request" so production
    traffic is never regressed by the integration.
    """
    cfg = config or getattr(scheduler, "compaction_config", None)
    if cfg is None or not cfg.enabled:
        return

    # Skip chunked prefill partial sends: we need the full K/V for compaction.
    if getattr(req, "is_chunked", 0) > 0:
        return

    try:
        result = compact_request_kv_in_pool(
            req=req,
            token_to_kv_pool=scheduler.token_to_kv_pool_allocator.get_kvcache(),
            req_to_token_pool=scheduler.req_to_token_pool,
            allocator=scheduler.token_to_kv_pool_allocator,
            model=scheduler.tp_worker.model_runner.model,
            tokenizer=scheduler.tokenizer,
            config=cfg,
            num_layers=scheduler.model_config.num_hidden_layers,
            start_layer=getattr(
                scheduler.token_to_kv_pool_allocator.get_kvcache(),
                "start_layer",
                0,
            ),
            sliding_layer_indices=_get_sliding_layer_indices(scheduler),
        )
    except Exception as exc:
        logger.exception(
            "KV compaction failed for req %s; falling back to uncompacted "
            "cache: %s",
            getattr(req, "rid", "?"),
            exc,
        )
        return

    if result is None:
        return

    new_slots, compacted_seqlen, original_seqlen = result

    # Align SGLang's own bookkeeping with the new (smaller) KV footprint so
    # that `send_kv_chunk` gathers exactly `compacted_seqlen` slots.
    req.fill_ids = req.fill_ids[:compacted_seqlen]
    req.start_send_idx = min(req.start_send_idx, compacted_seqlen)
    req.kv_allocated_len = compacted_seqlen
    req.kv_committed_len = compacted_seqlen

    # Publish (compacted, original) lengths through the disagg metadata
    # buffer so the decode worker can apply the correct RoPE offset.
    _publish_compaction_metadata(
        scheduler=scheduler,
        req=req,
        compacted_seqlen=compacted_seqlen,
        original_seqlen=original_seqlen,
    )


def _get_sliding_layer_indices(scheduler: Any) -> Optional[set]:
    """Return the set of layer ids that use sliding-window attention, if any."""
    cfg = getattr(scheduler, "model_config", None)
    if cfg is None:
        return None
    layer_types = getattr(cfg, "layer_types", None)
    if not layer_types:
        return None
    return {i for i, t in enumerate(layer_types) if t == "sliding_attention"}


def _publish_compaction_metadata(
    *,
    scheduler: Any,
    req: Any,
    compacted_seqlen: int,
    original_seqlen: int,
) -> None:
    """Stash compaction lengths on the disagg metadata buffer for the decoder.

    SGLang already has per-request metadata buffers (`disagg_metadata_buffers`)
    that are transmitted alongside the KV. We piggyback on them by stamping
    two extra ints. The decoder side reads them back in
    `DecodePreallocQueue._pre_alloc` -- see README.
    """
    buffers = getattr(scheduler, "disagg_metadata_buffers", None)
    if buffers is None:
        return

    set_compaction = getattr(buffers, "set_compaction_metadata", None)
    if set_compaction is not None:
        set_compaction(req, compacted_seqlen, original_seqlen)
        return

    # Fallback: attach on the req so a patched MetadataBuffers.set_buf reads it.
    req.kv_compacted_seqlen = compacted_seqlen
    req.kv_original_seqlen = original_seqlen
    req.kv_position_offset = original_seqlen - compacted_seqlen
