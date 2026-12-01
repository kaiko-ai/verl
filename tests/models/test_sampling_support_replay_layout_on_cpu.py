# Copyright 2026 kaiko.ai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Sampling-mask replay must pair hidden rows with label-order rows when the fused kernel transposes."""

import pytest
import torch
from megatron.core import parallel_state
from megatron.core.tensor_parallel import mappings

from verl.models.mcore import model_forward_fused as mff
from verl.utils.sampling_support import EMPTY_SLOT, ID_OFFSET


@pytest.fixture
def single_tp_rank(monkeypatch):
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mappings, "reduce_from_tensor_model_parallel_region", lambda x: x)


def _support_with_labels(labels, vocab, k, gen):
    batch, seq = labels.shape
    support = torch.full((batch, seq, k), EMPTY_SLOT, dtype=torch.int32)
    for b in range(batch):
        for t in range(seq):
            if (b + t) % 4 == 3:
                continue
            others = [v for v in torch.randperm(vocab, generator=gen).tolist() if v != int(labels[b, t])]
            row = [int(labels[b, t])] + others[: 1 + (b + t) % (k - 1)]
            support[b, t, : len(row)] = torch.tensor(row) + ID_OFFSET
    return support


def test_replay_pairs_transposed_hidden_with_label_order_rows(single_tp_rank):
    seq, batch, hidden_size, vocab, k, temperature = 6, 2, 8, 16, 4, 0.7
    gen = torch.Generator().manual_seed(0)
    hidden = torch.randn(seq, batch, hidden_size, generator=gen)
    weight = torch.randn(vocab, hidden_size, generator=gen)
    labels = torch.randint(0, vocab, (batch, seq), generator=gen)
    support = _support_with_labels(labels, vocab, k, gen)
    kernel_log_probs = torch.full((batch, seq), -123.0)

    replayed = mff._replay_sampling_support(
        kernel_log_probs, hidden, weight, labels, support, temperature, transpose_output=True
    )

    logits = torch.einsum("sbh,vh->bsv", hidden, weight) / temperature
    valid = support != EMPTY_SLOT
    supported = valid.any(-1)
    ids = (support.long() - ID_OFFSET).clamp(min=0)
    in_support = torch.zeros(logits.shape, dtype=torch.long).scatter_add_(-1, ids, valid.long()) > 0
    ref = torch.log_softmax(logits.masked_fill(~in_support, float("-inf")), -1)
    ref = ref.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(replayed, torch.where(supported, ref, kernel_log_probs))
