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
"""`PatchMap` on a model whose loader moves checkpoint bytes the ways vLLM's loaders and post-load steps do."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_SOURCE = Path(__file__).parents[3] / "verl/workers/rollout/vllm_rollout/patch_sync.py"
_ENGRAM = "layers.0.engram.embed_tokens.weight"


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        for name, size in {"plain": 16, "inter": 24, "dup": 20, "part": 8, "unloaded": 8, "long": 600}.items():
            self.register_buffer(name, torch.zeros(size, dtype=torch.uint8))
        self.register_buffer("cast", torch.zeros(4))
        table = torch.nn.Module()
        table.weight = torch.nn.Parameter(torch.zeros(8, dtype=torch.uint8), requires_grad=False)
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].engram = torch.nn.Module()
        self.layers[0].engram.embed_tokens = table

    def load(self, name: str, tensor: torch.Tensor) -> None:
        data = tensor.contiguous().view(-1).view(torch.uint8)
        if name == "a":
            self.plain.copy_(data)
        elif name in ("b0", "b1"):  # two tensors interleaved in one storage
            self.inter[int(name[1]) :: 2] = data
        elif name == "c":  # every byte twice
            self.dup.copy_(data.repeat_interleave(2))
        elif name == "d":  # converted
            self.cast.copy_(tensor.float().nan_to_num().tanh())
        elif name == "e":  # written in part
            self.part[:4] = data[:4]
        elif name == "h":  # long enough for a second digit of the positions
            self.long.copy_(data)
        elif name == "g":
            self.layers[0].engram.embed_tokens.weight.copy_(data)


class _Ext:
    device = torch.device("cpu")

    def __init__(self):
        self.model = _Model()
        self.model_runner = SimpleNamespace(model=self.model)

    def _iter_all_models(self):
        return [self.model]

    def _iter_all_models_with_config(self):
        return [(self.model, None)]

    def _update_weights(self, weights, peft_config, base_sync_done):
        for name, tensor in weights:
            self.model.load(name, tensor)


def _named_tensors(model):
    yield from model.named_parameters()
    yield from model.named_buffers()


@pytest.fixture
def patch_sync(monkeypatch):
    reload = ModuleType("reload")
    reload.start_reload = lambda model: None
    reload.finish_reload = lambda model, model_config, device: None
    direct = ModuleType("direct")
    direct.loadable_tensors = _named_tensors
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload", reload)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload.direct", direct)
    spec = importlib.util.spec_from_file_location("patch_sync", _SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tensors(patch_sync):
    f16, u8 = torch.float16, torch.uint8
    stored = [("a", 8, f16), ("b0", 12, u8), ("b1", 12, u8), ("c", 10, u8), ("d", 4, f16), ("e", 8, u8)]
    stored += [("f", 6, u8), ("g", 8, u8), ("h", 600, u8)]  # f reaches no tensor of the model
    return [patch_sync.Stored(name, (size,), dtype) for name, size, dtype in stored]


def test_patch_map_targets_follow_the_loader(patch_sync):
    ext = _Ext()
    targets = patch_sync.PatchMap(ext, _tensors(patch_sync), skip=lambda name: name == _ENGRAM).targets

    assert set(targets) == {"a", "b0", "b1", "c", "h"}
    assert (targets["h"].base, targets["h"].pattern) == (0, None)
    assert (targets["a"].base, targets["a"].pattern, targets["a"].nbytes) == (0, None, 16)
    assert (targets["b0"].base, targets["b1"].base) == (0, 1)
    assert targets["b0"].pattern is targets["b1"].pattern
    assert targets["c"].pattern.tolist() == [[2 * i, 2 * i + 1] for i in range(10)]


def test_patches_and_a_reload_leave_the_same_bytes(patch_sync):
    ext = _Ext()
    patch_map = patch_sync.PatchMap(ext, _tensors(patch_sync), skip=lambda name: name == _ENGRAM)
    model = ext.model
    weights = {
        "a": torch.arange(8, dtype=torch.float16),
        "b0": torch.arange(12, dtype=torch.uint8),
        "b1": torch.arange(100, 112, dtype=torch.uint8),
        "c": torch.arange(50, 60, dtype=torch.uint8),
    }
    for name, tensor in weights.items():
        model.load(name, tensor)
    patches = {
        "a": (None, weights["a"] + 1),
        "b1": (torch.tensor([3, 11]), torch.tensor([7, 9], dtype=torch.uint8)),
        "c": (torch.tensor([0, 4]), torch.tensor([1, 2], dtype=torch.uint8)),
    }

    for name, (index, values) in patches.items():
        patch_map.apply(name, values, index)
        if index is None:
            weights[name] = values
        else:
            weights[name][index] = values
    patched = patch_map.digest()
    for name, tensor in weights.items():
        model.load(name, tensor)

    assert patch_map.differing(patched) == {}
    patch_map.apply("c", torch.tensor([9], dtype=torch.uint8), torch.tensor([4]))
    model.unloaded[0] = 1
    assert patch_map.differing(patched) == {"c": 2, "": 1}
    assert model.layers[0].engram.embed_tokens.weight.untyped_storage().data_ptr() not in patch_map.storages
    patch_map.apply("f", torch.ones(6, dtype=torch.uint8))  # dropped, as by the loader
    assert patch_map.differing(patched) == {"c": 2, "": 1}
    with pytest.raises(KeyError):
        patch_map.apply("e", torch.zeros(8, dtype=torch.uint8))


def test_a_patch_index_past_its_tensor_raises(patch_sync):
    patch_map = patch_sync.PatchMap(_Ext(), _tensors(patch_sync), skip=lambda name: name == _ENGRAM)
    storage = torch.zeros(32, dtype=torch.uint8)  # the 16 bytes of "a", then a neighbour
    patch_map.targets["a"] = patch_sync.Target(storage, 0, None, 16)

    with pytest.raises(IndexError):
        patch_map.apply("a", torch.ones(1, dtype=torch.float16), torch.tensor([8]))

    assert not storage.any()
