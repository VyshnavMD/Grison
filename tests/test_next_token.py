"""Small CPU checks for Grison V2's autoregressive training contract."""

import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_v2 import GrisonV2, GrisonV2Config
from train_grison_mini import BlockBatchLoader, run_optimizer_update


class NextTokenTests(unittest.TestCase):
    def setUp(self):
        # Keep the production 3:1 query/KV head ratio on a tiny CPU model.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            self.model = GrisonV2(GrisonV2Config(
                vocab_size=16, block_size=4, n_layer=1, n_head=3,
                n_kv_head=1, n_embd=24, intermediate_size=64, dropout=0.0,
            )).cpu()

    @torch.no_grad()
    def test_future_tokens_cannot_change_earlier_logits(self):
        self.model.train()
        tokens = torch.tensor([[2, 4, 6, 8]])
        original, _ = self.model(tokens)
        for cut in range(1, tokens.size(1)):
            with self.subTest(cut=cut):
                changed = tokens.clone()
                changed[:, cut:] += 1
                actual, _ = self.model(changed)
                torch.testing.assert_close(actual[:, :cut], original[:, :cut], rtol=0, atol=0)

    def test_next_token_shift_exactly_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.bin"
            np.array([2, 4, 6, 8], dtype="<u2").tofile(path)
            ids = np.array([0])
            with closing(BlockBatchLoader(path, block_size=3, device="cpu")) as loader:
                inputs, targets = loader.get_batch(ids)
                self.assertEqual(inputs.tolist(), [[2, 4, 6]])
                self.assertEqual(targets.tolist(), [[4, 6, 8]])

                # Check the actual training loss too, in case a second shift
                # is introduced downstream of the loader.
                with torch.no_grad():
                    logits, _ = self.model(inputs)
                    expected = -logits.log_softmax(-1)[0, [0, 1, 2], [4, 6, 8]].mean()
                loss, _, _, count = run_optimizer_update(
                    self.model, torch.optim.SGD(self.model.parameters(), lr=0.0),
                    loader, ids, microbatch=1, lr=0.0, grad_clip=1.0,
                    use_bf16=False, device="cpu", loss_only=True,
                )
                self.assertEqual(count, 3)
                torch.testing.assert_close(loss, expected)
