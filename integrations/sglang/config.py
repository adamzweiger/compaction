"""Configuration for SGLang Attention Matching compaction.

Adds a `CompactionConfig` and a helper for extending SGLang's argparse-based
`ServerArgs`. The goal is to keep all compaction-specific state in one place
so the SGLang-side patch stays small.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class CompactionConfig:
    """Runtime configuration for Attention Matching compaction inside SGLang.

    Attributes
    ----------
    enabled:
        Master switch. When False, the integration is a no-op.
    target_ratio:
        Fraction of the original prefilled sequence length to keep. For
        example, `target_ratio=0.1` compacts a 10k-token prefix to ~1k tokens.
        Ignored when `target_size` is set.
    target_size:
        Absolute target compacted length (in tokens). Takes precedence over
        `target_ratio` when set.
    method:
        Name of a compaction method registered in
        `compaction.compaction_methods.registry.get_compaction_method`.
        `AM-HighestAttnKeys` corresponds to Attention Matching with
        highest-attention key selection.
    algorithm_kwargs:
        Extra kwargs forwarded to the compaction method's constructor. If
        `budget_path` is set, it is injected here as
        `precomputed_budget_path`.
    budget_path:
        Optional path to a per-head budget JSON produced by
        `head_budget_optimization/`.
    query_config_name:
        Query config preset name (see `evaluation/configs/query_generation/`).
        `"repeat"` is a lightweight default that works without a warm vLLM.
    min_compact_tokens:
        Skip compaction when the prefill length is below this threshold. For
        short prompts compaction is pure overhead.
    preserve_tail_tokens:
        Number of most-recent tokens to leave untouched (passed through as
        `indices=range(0, seq_len - preserve_tail_tokens)` to the compaction
        method). Helpful to keep the immediate-prefix tokens intact so the
        first decoded token has well-formed local context.
    """

    enabled: bool = False
    target_ratio: float = 0.1
    target_size: Optional[int] = None
    method: str = "AM-HighestAttnKeys"
    algorithm_kwargs: Dict[str, Any] = field(default_factory=dict)
    budget_path: Optional[str] = None
    # Default to `random-vectors-no-qnorm`: the only query generator that
    # does not need to run the HuggingFace model. SGLang keeps the model in
    # its own non-HF format, so query methods that run `model(...)` (such as
    # `repeat`, `self-study`, `context-prefill`) would require a separate
    # HF-loaded copy. `random_vectors` with `scale_by_qnorm=False` sidesteps
    # the issue entirely and is a reasonable default for online serving.
    query_config_name: str = "random-vectors-no-qnorm"
    min_compact_tokens: int = 256
    preserve_tail_tokens: int = 0

    def resolve_target(self, seq_len: int) -> int:
        """Return the absolute target compacted length for a given prefix length.

        Never returns a value larger than `seq_len` (compaction is a one-way
        shrink), and never smaller than 1.
        """
        if self.target_size is not None:
            t = int(self.target_size)
        else:
            t = int(seq_len * self.target_ratio)
        return max(1, min(t, seq_len))

    def build_method_kwargs(self) -> Dict[str, Any]:
        kwargs = dict(self.algorithm_kwargs)
        if self.budget_path is not None and "precomputed_budget_path" not in kwargs:
            kwargs["precomputed_budget_path"] = self.budget_path
        return kwargs


def add_compaction_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register compaction CLI flags on an existing argparse parser.

    Call this from SGLang's `ServerArgs.add_cli_args(parser)` (see
    `integrations/sglang/README.md` for the exact patch).
    """
    group = parser.add_argument_group("KV compaction (Attention Matching)")
    group.add_argument(
        "--enable-kv-compaction",
        dest="enable_kv_compaction",
        action="store_true",
        default=False,
        help="Enable Attention Matching compaction of the prefill KV cache.",
    )
    group.add_argument(
        "--kv-compaction-target-ratio",
        dest="kv_compaction_target_ratio",
        type=float,
        default=0.1,
        help="Fraction of the prefill length to keep after compaction "
             "(default: 0.1).",
    )
    group.add_argument(
        "--kv-compaction-target-size",
        dest="kv_compaction_target_size",
        type=int,
        default=None,
        help="Absolute target compacted length (overrides target-ratio).",
    )
    group.add_argument(
        "--kv-compaction-method",
        dest="kv_compaction_method",
        type=str,
        default="AM-HighestAttnKeys",
        help="Compaction method name registered in "
             "compaction.compaction_methods.registry.get_compaction_method.",
    )
    group.add_argument(
        "--kv-compaction-algorithm-kwargs",
        dest="kv_compaction_algorithm_kwargs",
        type=str,
        default=None,
        help="Optional JSON string with extra kwargs forwarded to the "
             "compaction method's constructor.",
    )
    group.add_argument(
        "--kv-compaction-budget-path",
        dest="kv_compaction_budget_path",
        type=str,
        default=None,
        help="Path to a per-head budget JSON (see head_budget_optimization/).",
    )
    group.add_argument(
        "--kv-compaction-query-config",
        dest="kv_compaction_query_config",
        type=str,
        default="random-vectors-no-qnorm",
        help="Query generation preset name. Defaults to "
             "'random-vectors-no-qnorm' because that preset does not require "
             "running the HF model (SGLang's model is not HF-compatible).",
    )
    group.add_argument(
        "--kv-compaction-min-tokens",
        dest="kv_compaction_min_tokens",
        type=int,
        default=256,
        help="Skip compaction for sequences shorter than this length.",
    )
    group.add_argument(
        "--kv-compaction-preserve-tail",
        dest="kv_compaction_preserve_tail",
        type=int,
        default=0,
        help="Leave this many tail tokens uncompacted (default: 0).",
    )


def make_from_server_args(server_args: Any) -> CompactionConfig:
    """Build a `CompactionConfig` from a populated SGLang `ServerArgs` object.

    Accepts any object with the attribute names defined in
    `add_compaction_cli_args`; missing attributes fall back to defaults.
    """
    def _get(name: str, default: Any) -> Any:
        return getattr(server_args, name, default)

    algo_kwargs_raw = _get("kv_compaction_algorithm_kwargs", None)
    if isinstance(algo_kwargs_raw, str) and algo_kwargs_raw:
        algorithm_kwargs: Dict[str, Any] = json.loads(algo_kwargs_raw)
    elif isinstance(algo_kwargs_raw, dict):
        algorithm_kwargs = dict(algo_kwargs_raw)
    else:
        algorithm_kwargs = {}

    return CompactionConfig(
        enabled=bool(_get("enable_kv_compaction", False)),
        target_ratio=float(_get("kv_compaction_target_ratio", 0.1)),
        target_size=_get("kv_compaction_target_size", None),
        method=str(_get("kv_compaction_method", "AM-HighestAttnKeys")),
        algorithm_kwargs=algorithm_kwargs,
        budget_path=_get("kv_compaction_budget_path", None),
        query_config_name=str(
            _get("kv_compaction_query_config", "random-vectors-no-qnorm")
        ),
        min_compact_tokens=int(_get("kv_compaction_min_tokens", 256)),
        preserve_tail_tokens=int(_get("kv_compaction_preserve_tail", 0)),
    )
