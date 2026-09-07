import math
import unittest

import torch

from compaction.algorithms.highest_attention_keys import HighestAttentionKeysCompaction


class SourceBiasTests(unittest.TestCase):
    def test_compaction_preserves_mass_when_appending_a_key(self):
        algorithm = HighestAttentionKeysCompaction(nnls_iters=2)
        keys = torch.zeros(2, 2)
        values = torch.ones(2, 2)
        queries = torch.zeros(4, 2)

        for source_bias in (0.0, math.log(4.0)):
            with self.subTest(source_bias=source_bias):
                bias = torch.full((2,), source_bias)
                ck, cb, cv, _ = algorithm.compute_compacted_cache(
                    keys, values, queries, 1, attention_bias=bias
                )
                # Two identical keys must retain their combined attention mass.
                torch.testing.assert_close(cb.exp().sum(), bias.exp().sum())

                # Append a zero-valued key with unit mass. Local output alone
                # would not expose a lost uniform source bias.
                expected = torch.softmax(torch.cat([bias, torch.zeros(1)]), dim=0) @ torch.cat(
                    [values, torch.zeros(1, 2)]
                )
                scores = queries[:1] @ ck.T / math.sqrt(keys.shape[1]) + cb
                actual = torch.softmax(torch.cat([scores, torch.zeros(1, 1)], dim=1), dim=1) @ torch.cat(
                    [cv, torch.zeros(1, 2)]
                )
                torch.testing.assert_close(actual.squeeze(0), expected)


if __name__ == "__main__":
    unittest.main()
