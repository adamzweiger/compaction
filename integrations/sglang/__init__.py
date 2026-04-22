"""SGLang integration for Attention Matching KV cache compaction.

This package provides the glue code needed to run Attention Matching compaction
inside an SGLang prefill worker and hand the compacted KV cache off to a decode
worker (via the NIXL / disagg path or in-process).

Public entry points:
    CompactionConfig            -- configuration dataclass
    add_compaction_cli_args     -- extends ServerArgs' argparse
    compact_request_kv_in_pool  -- core hook that runs compaction and rewrites
                                   the KV pool slots for a request
    compaction_prefill_hook     -- high-level hook called from
                                   `Scheduler.send_kv_chunk`

See `README.md` for the required SGLang source modifications.
"""

from .config import CompactionConfig, add_compaction_cli_args, make_from_server_args
from .compaction import compact_request_kv_in_pool
from .prefill_hook import compaction_prefill_hook

__all__ = [
    "CompactionConfig",
    "add_compaction_cli_args",
    "make_from_server_args",
    "compact_request_kv_in_pool",
    "compaction_prefill_hook",
]
