"""NPU watermark state uses the PyTorch fallbacks instead of CUDA kernels."""

import unittest
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from torch_npu.contrib import transfer_to_npu  # noqa: F401

# triton>=3.6 picks its backend through CudaDriver.is_active(), which becomes
# active as soon as torch.cuda.is_available() is True. transfer_to_npu maps
# torch.cuda onto NPU, so both the Ascend and the NVIDIA driver look active.
# torch_npu<=2.10 shipped this same patch inside transfer_to_npu.
try:
    from triton.backends.nvidia.driver import CudaDriver

    CudaDriver.is_active = staticmethod(lambda: False)
except ImportError:
    pass

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.watermarking.config import parse_watermark_key
from sglang.srt.sampling.watermarking.gumbel.state import WatermarkState
from sglang.srt.sampling.watermarking.synthid.algorithm import SynthIDConfig
from sglang.srt.sampling.watermarking.synthid.watermark import SynthIDWatermark
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.synthid_utils import assert_synthid_state_equal, synthid_state
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")

_DEVICE = "npu"
_KEY = parse_watermark_key("0123456789abcdef")


class TestNpuGumbelWatermark(CustomTestCase):
    def test_force_and_append_use_torch_fallback(self):
        state = WatermarkState(
            max_num_reqs=2,
            context_window=2,
            max_contexts_per_req=8,
            vocab_size=64,
            device=_DEVICE,
        )
        self.assertEqual(state.partial_scores_buffer.numel(), 0)

        req_pool_indices = torch.tensor([0, 1], dtype=torch.int64, device=_DEVICE)
        state.init_from_prompt(req_pool_indices, [[10, 11], [20, 21]])
        sampling_info = SimpleNamespace(
            temperatures=torch.ones((2, 1), device=_DEVICE),
            top_ks=torch.tensor([64, 1], dtype=torch.int32, device=_DEVICE),
            top_ps=torch.ones(2, device=_DEVICE),
            min_ps=torch.zeros(2, device=_DEVICE),
            facts=SamplingFacts(max_top_k=64),
        )
        keys = torch.tensor([_KEY, _KEY], dtype=torch.int64, device=_DEVICE)
        context_windows = torch.tensor([2, 2], dtype=torch.int32, device=_DEVICE)
        enabled = torch.tensor([True, False], dtype=torch.bool, device=_DEVICE)
        logits = torch.zeros((2, 64), device=_DEVICE)

        state.force(
            logits, req_pool_indices, sampling_info, keys, context_windows, enabled
        )
        self.assertEqual(int(torch.isfinite(logits[0]).sum()), 1)
        self.assertTrue(torch.equal(logits[1], torch.zeros(64, device=_DEVICE)))
        self.assertEqual(state.num_watermarked_contexts.tolist(), [1, 0])

        state.append(
            req_pool_indices[:1], torch.tensor([12], dtype=torch.int32, device=_DEVICE)
        )
        contexts, lengths = state.contexts_tail(
            req_pool_indices[:1], context_windows[:1]
        )
        self.assertEqual(lengths.tolist(), [2])
        self.assertEqual(contexts[0].tolist(), [11, 12])

    def test_speculative_tree_uses_torch_fallback(self):
        vocab_size = 257
        draft_token_num = 4
        state = WatermarkState(
            max_num_reqs=4,
            context_window=4,
            max_contexts_per_req=16,
            vocab_size=vocab_size,
            device=_DEVICE,
        )
        req_pool_indices = torch.tensor([1], dtype=torch.int32, device=_DEVICE)
        state.init_from_prompt(req_pool_indices, [[10, 11, 12, 13]])

        draft_tokens = torch.tensor([30, 31, 31, 33], dtype=torch.int32, device=_DEVICE)
        positions = torch.tensor([6, 7, 7, 8], dtype=torch.int64, device=_DEVICE)
        tree_rows = (
            (True, False, False, False),
            (True, True, False, False),
            (True, False, True, False),
            (True, True, False, True),
        )
        custom_mask = torch.tensor(
            [value for row in tree_rows for value in (True,) * 6 + row],
            dtype=torch.bool,
            device=_DEVICE,
        )
        sampling_info = SimpleNamespace(
            temperatures=torch.ones((1, 1), device=_DEVICE),
            top_ks=torch.tensor([64], dtype=torch.int32, device=_DEVICE),
            top_ps=torch.ones(1, device=_DEVICE),
            min_ps=torch.zeros(1, device=_DEVICE),
            facts=SamplingFacts(max_top_k=64),
        )
        logits = torch.zeros((draft_token_num, vocab_size), device=_DEVICE)

        hashes, selected = state.force_speculative_from_tree(
            logits=logits,
            req_pool_indices=req_pool_indices,
            draft_tokens=draft_tokens,
            custom_mask=custom_mask,
            positions=positions,
            sampling_info=sampling_info,
            draft_token_num=draft_token_num,
            full_mask=True,
            keys=torch.tensor([_KEY], dtype=torch.int64, device=_DEVICE),
            context_windows=torch.tensor([4], dtype=torch.int32, device=_DEVICE),
            watermark_enabled=torch.tensor([True], dtype=torch.bool, device=_DEVICE),
        )

        # Rows 1 and 2 share a context, so repeated-context admission leaves row 2 alone.
        self.assertEqual(selected.tolist(), [True, True, False, True])
        self.assertEqual(hashes[1].item(), hashes[2].item())
        self.assertEqual(
            torch.isfinite(logits).sum(dim=1).tolist(),
            [1, 1, vocab_size, 1],
        )

    def test_speculative_commit_uses_torch_fallback(self):
        def make_state(device):
            state = WatermarkState(
                max_num_reqs=2,
                context_window=4,
                max_contexts_per_req=2,
                device=device,
            )
            req_pool_indices = torch.tensor([0], dtype=torch.int32, device=device)
            state.init_from_prompt(req_pool_indices, [[10, 11, 12, 13]])
            return state, req_pool_indices

        npu_state, npu_req = make_state(_DEVICE)
        cpu_state, cpu_req = make_state("cpu")
        context_hashes = torch.tensor([100, 101, 102, 103], dtype=torch.int64)
        selected = torch.tensor([True, False, True, True], dtype=torch.bool)
        accept_index = torch.tensor([[0, 1, 2, -1]], dtype=torch.int64)
        accept_lens = torch.tensor([3], dtype=torch.int32)
        accept_tokens = torch.tensor([[14, 15, 16, 0]], dtype=torch.int32)

        npu_state.record_speculative(
            npu_req,
            context_hashes.to(_DEVICE),
            selected.to(_DEVICE),
            accept_index.to(_DEVICE),
            accept_lens.to(_DEVICE),
        )
        cpu_state.record_speculative(
            cpu_req, context_hashes, selected, accept_index, accept_lens
        )
        npu_state.append_speculative(
            npu_req, accept_tokens.to(_DEVICE), accept_lens.to(_DEVICE)
        )
        cpu_state.append_speculative(cpu_req, accept_tokens, accept_lens)

        self.assertEqual(npu_state.num_watermarked_contexts.tolist(), [2, 0])
        self.assertTrue(
            torch.equal(
                npu_state.watermarked_context_hashes[:1, :2].cpu(),
                cpu_state.watermarked_context_hashes[:1, :2].cpu(),
            )
        )
        npu_contexts, npu_lengths = npu_state.contexts_tail(npu_req)
        cpu_contexts, cpu_lengths = cpu_state.contexts_tail(cpu_req)
        self.assertTrue(torch.equal(npu_contexts.cpu(), cpu_contexts.cpu()))
        self.assertTrue(torch.equal(npu_lengths.cpu(), cpu_lengths.cpu()))
        self.assertEqual(npu_contexts.cpu().tolist(), [[13, 14, 15, 16]])


class TestNpuSynthIDWatermark(CustomTestCase):
    def test_apply_commit_and_project_use_torch_fallback(self):
        config = SynthIDConfig(
            keys=(1, 2, 3), ngram_len=3, num_candidates=6, context_history_size=4
        )
        npu_watermark = SynthIDWatermark(config, 4, _DEVICE)
        cpu_watermark = SynthIDWatermark(config, 4, "cpu")
        self.assertFalse(npu_watermark.state.use_triton)

        replay = [[], [3, 4, 3]]
        npu_slots = torch.tensor([1, 2], device=_DEVICE)
        cpu_slots = torch.tensor([1, 2])
        npu_watermark.state.seed(npu_slots, replay)
        cpu_watermark.state.seed(cpu_slots, replay)

        torch.manual_seed(0)
        logits = torch.randn(2, 16)
        temperatures = torch.tensor([[0.7], [1.3]])
        expected = logits.clone()
        cpu_watermark.apply(expected, temperatures, cpu_slots)
        actual = logits.to(_DEVICE)
        npu_watermark.apply(actual, temperatures.to(_DEVICE), npu_slots)

        assert_synthid_state_equal(
            synthid_state(npu_watermark.state), synthid_state(cpu_watermark.state)
        )
        torch.testing.assert_close(
            torch.softmax(actual.cpu() / temperatures, dim=-1),
            torch.softmax(expected / temperatures, dim=-1),
            rtol=1e-4,
            atol=1e-5,
        )

        tokens = torch.tensor([7, 9])
        npu_watermark.state.commit(npu_slots, tokens.to(_DEVICE))
        cpu_watermark.state.commit(cpu_slots, tokens)
        verify_tokens = torch.tensor([[7, 8, 9], [9, 1, 2]], dtype=torch.int32)
        npu_hashes, npu_mask = npu_watermark.state.project(
            npu_slots, verify_tokens.to(_DEVICE)
        )
        cpu_hashes, cpu_mask = cpu_watermark.state.project(cpu_slots, verify_tokens)
        self.assertEqual(npu_hashes.cpu().tolist(), cpu_hashes.tolist())
        self.assertEqual(npu_mask.cpu().tolist(), cpu_mask.tolist())
        assert_synthid_state_equal(
            synthid_state(npu_watermark.state), synthid_state(cpu_watermark.state)
        )


if __name__ == "__main__":
    unittest.main()
