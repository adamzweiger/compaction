# SGLang Integration for Attention Matching

This directory wires [Attention Matching KV
compaction](https://arxiv.org/abs/2602.16284) into [SGLang](https://github.com/sgl-project/sglang).
The first-pass integration targets **disaggregated prefill/decode** (the
`--disaggregation-mode prefill` / `decode` deployment) and is structured so
that compaction happens entirely on the prefill worker before the KV cache
is shipped over NIXL (or Mooncake / Mori) to the decoder.

## What this gives you

When compaction is enabled:
1. The prefill worker runs a normal prefill pass.
2. Immediately before shipping the KV cache to the decoder, it runs
   Attention Matching compaction, replacing the request's pool slots with
   `t` compacted slots (where `t ≪ T`, the original prefill length).
3. The decoder allocates only `t` slots and receives the compacted cache
   over NIXL exactly as it would a normal cache.
4. Positional embeddings for the first decoded token land at position `T`
   (not `t`) so RoPE alignment with the compacted keys is preserved.

The compaction implementation itself (Attention Matching, highest-attention
key selection, NNLS β solve, C2 ridge solve) is reused verbatim from the
research codebase under `compaction/`. This directory is just the glue.

## Layout

```
integrations/sglang/
├── __init__.py
├── README.md              -- this file
├── config.py              -- CompactionConfig + CLI flag helper
├── compaction.py          -- core KV-pool read/compact/write hook
├── prefill_hook.py        -- high-level hook called from send_kv_chunk
└── sglang_patch.diff      -- SGLang-side source modifications
```

## Applying the integration

1. Install the compaction package on the same interpreter as SGLang (add
   the repo root to `PYTHONPATH`, or `pip install -e .` once a setup.py
   exists -- see TODO item 1):

       export PYTHONPATH=/path/to/compaction:$PYTHONPATH

2. Apply `sglang_patch.diff` to your SGLang checkout:

       cd /path/to/sglang
       git apply /path/to/compaction/integrations/sglang/sglang_patch.diff

   The patch makes five localized changes:

   | File | Change |
   | --- | --- |
   | `server_args.py` | Adds `enable_kv_compaction` + sibling flags; registers the CLI group via `add_compaction_cli_args`. |
   | `managers/scheduler.py` | Builds a `CompactionConfig` from `server_args` during scheduler init. |
   | `disaggregation/prefill.py` | Calls `compaction_prefill_hook(self, req)` at the top of `send_kv_chunk(..., last_chunk=True)`. |
   | `disaggregation/decode.py` | In `DecodePreallocQueue._pre_alloc`, uses `req.kv_compacted_seqlen` for the slot allocation when present. |
   | `model_executor/forward_batch_info.py` | Adds `kv_position_offset` to decode position ids so the new token's RoPE lands at the original absolute position. |

3. Launch the prefill and decode workers with matching flags:

   ```bash
   # Prefill worker
   python -m sglang.launch_server \
     --model-path Qwen/Qwen3-4B \
     --disaggregation-mode prefill \
     --disaggregation-transfer-backend nixl \
     --enable-kv-compaction \
     --kv-compaction-target-ratio 0.1 \
     --kv-compaction-method AM-HighestAttnKeys \
     --kv-compaction-budget-path head_budget_optimization/head_budgets/Qwen3-4B/optimized_agnostic.json

   # Decode worker
   python -m sglang.launch_server \
     --model-path Qwen/Qwen3-4B \
     --disaggregation-mode decode \
     --disaggregation-transfer-backend nixl \
     --enable-kv-compaction
   ```

   The decode worker only needs `--enable-kv-compaction` so it reads
   `kv_compacted_seqlen` / `kv_position_offset` from incoming requests; the
   actual compaction algorithm parameters are irrelevant on that side.

## Sequence-id correctness (the subtle part)

After compaction the KV pool stores `t` tokens of K/V, but the attention
computation for the next decoded token must still use RoPE at position
`T = original_seqlen`. The compacted keys already have RoPE baked in at
their *original* positions, so as long as the Q for the new token is
RoPE'd at position `T`, attention is well-defined.

The compaction repo handles this in `models/cache.py` via
`CompactedPrefixCache.rope_base = original_seq_len - max_compacted_len`.
In SGLang the equivalent knob is a per-request additive **position
offset** stored as `req.kv_position_offset = T - t`. The
`forward_batch_info.py` patch adds this offset to the decode positions so:

    position_id[i] = seq_lens[i] + kv_position_offset[i]
                   = compacted_seqlen + (T - compacted_seqlen)
                   = T

which is exactly the next-token position in the original (uncompacted)
sequence.

### Query generation vs. the SGLang model

Attention Matching needs a batch of representative query vectors to score
keys by attention mass. Several query methods in the research codebase run
the *HuggingFace* model (e.g. `repeat`, `self-study`, `context-prefill`).
SGLang's model is not a `transformers.PreTrainedModel` -- it uses SGLang's
own module format -- so those methods will not work out-of-the-box.

The default for this integration is therefore
`--kv-compaction-query-config random-vectors-no-qnorm`, which generates
queries from a Gaussian prior and does not touch the model at all. This is
the simplest option; the expected quality trade-off relative to
self-study-based queries is modest and documented in the paper.

If you need higher-quality queries, a follow-up task is to write an
SGLang-aware query generator that reuses the already-loaded weights via
`model_runner.model` (reading `q_norm` / attention weights directly from
SGLang's parameter layout).

### Things the first pass does *not* yet handle

* **Attention biases (`β`).** The compaction method returns a per-slot
  additive pre-softmax bias so attention over the compacted cache matches
  the attention over the original cache in expectation. For simplicity this
  integration drops `β` — matching the user's instruction in this first
  pass. Re-enabling it requires extending the attention kernel to consume
  an optional `(num_heads, t)` bias tensor broadcast onto the softmax
  logits.
* **Non-uniform head budgets when the pool is MHA.** The compaction method
  can produce per-layer-per-head budgets that differ in length. This
  integration pads each layer to the longest head length (same trade-off
  as the research codebase — see TODO item 4). AdaKV-style varlen packing
  is a future optimization.
* **Sliding-window layers.** Sliding attention layers are passed through
  uncompacted (`sliding_layer_indices` is derived from the model config
  and forwarded to the compaction method, which leaves those layers
  alone).
* **Chunked prefill mid-compaction.** We only compact on the *final*
  chunk (`last_chunk=True`). Chunked sends before the last one ship the
  uncompacted slots as today.
* **Non-disagg (single-node) deployments.** The hook is only wired into
  the disagg prefill path. Enabling it for the regular
  `process_batch_result_prefill` path is a straightforward follow-up: call
  `compaction_prefill_hook(self, req)` for each req once prefill
  finishes, before any decode batch can pick it up.

## Testing sketch

A concise way to validate the wiring is to:

1. Start a prefill+decode pair without compaction and record the decoded
   output for a long-context QA prompt.
2. Start the same pair with `--enable-kv-compaction
   --kv-compaction-target-ratio 1.0`. With ratio=1.0 the hook should
   short-circuit (`target >= original_seqlen`) and produce byte-identical
   decodes.
3. Start with `--kv-compaction-target-ratio 0.1`. Outputs should remain
   coherent (compare against the QA demo in `examples/qa_demo.py`, which
   exercises the same end-to-end behavior using HuggingFace generation).

See `examples/qa_demo.py` for a standalone sanity check of the compaction
algorithm itself, independent of SGLang.

## Follow-up work

* Wire compaction into the in-process (non-disagg) prefill path.
* Forward `β` biases through the attention kernel.
* Add `--enable-kv-compaction` support to the Dynamo-based disagg
  prefill/decode deployment (the file layout is nearly identical; the
  compaction core functions are directly reusable).
* Replace the padding of nonuniform head budgets with AdaKV varlen packing
  so the memory savings match the algorithmic savings.
