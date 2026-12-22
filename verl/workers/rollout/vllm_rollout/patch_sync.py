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
"""Weight patches written in place into a vLLM model that runs under direct reload.

A patch names a checkpoint tensor, flat indices into it and their new stored values. vLLM keeps the weights
in the layout its kernels read, which its loaders and post-load processing produce from the checkpoint, so
`PatchMap` first learns where every checkpoint byte ends up: it reloads the model with tensors whose bytes
spell their own position and reads the result back. The map knows nothing of the model or its kernels. A
checkpoint tensor whose bytes are converted on the way, or reach no kernel tensor, gets no entry and cannot be
patched.

A patch travels in the weight stream as two entries, `<name>@patch_index` and `<name>@patch_values`; a tensor
replaced whole has only the second."""

import glob
import hashlib
import logging
import math
import os
from typing import Any, NamedTuple

import torch

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

INDEX, VALUES = "@patch_index", "@patch_values"
# Set by the rollout server for its vLLM workers when rollout.patch_sync is on.
PATCH_SYNC_ENV = "VERL_VLLM_PATCH_SYNC"
_CHUNK_BYTES = 1 << 30


class Target(NamedTuple):
    """Where the bytes of one checkpoint tensor live: byte `i` at `base + pattern[i]` of `storage`, once per
    column of `pattern`; `pattern` None is the identity."""

    storage: torch.Tensor  # byte view
    base: int
    pattern: torch.Tensor | None
    nbytes: int


class Stored(NamedTuple):
    """A checkpoint tensor, without its values."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


def checkpoint_tensors(model_path: str) -> list[Stored]:
    """The tensors of a safetensors checkpoint, read from the file headers."""
    from safetensors import safe_open

    tensors = []
    for file in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        with safe_open(file, "pt") as f:
            for name in f.keys():
                stored = f.get_slice(name)
                tensors.append(Stored(name, tuple(stored.get_shape()), stored[:0].dtype))
    return tensors


def _storages(model: torch.nn.Module) -> dict[int, torch.Tensor]:
    """A byte view of every storage the model's loaded tensors use, by address."""
    from vllm.model_executor.model_loader.reload.direct import loadable_tensors

    views = {}
    for _, tensor in loadable_tensors(model):
        storage = tensor.untyped_storage()
        if storage.nbytes() and storage.data_ptr() not in views:
            views[storage.data_ptr()] = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(storage)
    return views


class PatchMap:
    """The map from checkpoint bytes to the storage bytes of `ext`'s model. Built before the first weight sync,
    while the model holds no weights worth keeping: the passes overwrite them."""

    def __init__(self, ext: Any, tensors: list[Stored]):
        self.ext, self.model = ext, ext.model_runner.model
        self.bounds = torch.tensor([0] + [t.nbytes for t in tensors]).cumsum(0)
        total = int(self.bounds[-1])
        digits = max(1, (total.bit_length() + 7) // 8)

        # One base-256 digit of each byte's position per pass; a last pass with the lowest digit inverted
        # tells a byte that was moved from one that was computed or left over.
        source: dict[int, torch.Tensor] = {}
        for digit in range(digits):
            for ptr, read in self._load(tensors, lambda ids, d=digit: (ids >> (8 * d)) & 255).items():
                source[ptr] = source.get(ptr, 0) + (read.long() << (8 * digit))
        inverted = self._load(tensors, lambda ids: 255 - (ids & 255))
        self.storages = _storages(self.model)
        if self.storages.keys() != source.keys():
            raise RuntimeError("patch map: the model's storages moved between two reloads")

        self.targets: dict[str, Target] = {}
        patterns: dict[tuple, torch.Tensor] = {}
        for ptr, storage in self.storages.items():
            src = source[ptr]
            moved = (inverted[ptr].long() == 255 - (src & 255)) & (src < total)
            dst, src = moved.nonzero().squeeze(1), src[moved]
            order = src.argsort(stable=True)
            src, dst = src[order], dst[order]
            cuts = torch.searchsorted(src, self.bounds.to(src.device)).tolist()
            for tensor, start, end, offset in zip(tensors, cuts[:-1], cuts[1:], self.bounds[:-1].tolist(), strict=True):
                if end > start:
                    self._add(tensor, storage, src[start:end] - offset, dst[start:end], patterns)
        self.targets = {name: target for name, target in self.targets.items() if target is not None}
        logger.warning(
            f"patch map: {len(self.targets)} of {len(tensors)} checkpoint tensors ({total} bytes) can be "
            f"patched, {sum(t.pattern is not None for t in self.targets.values())} of them through "
            f"{len(patterns)} tables, after {digits + 1} passes"
        )

    def _load(self, tensors, code) -> dict[int, torch.Tensor]:
        """Reload the model with every tensor's bytes set to `code` of their position; the storage bytes after."""
        from vllm.model_executor.model_loader.reload import finish_reload, start_reload

        ext = self.ext
        for model in ext._iter_all_models():
            start_reload(model)
        chunk, chunk_bytes = [], 0
        for tensor, offset in zip(tensors, self.bounds[:-1].tolist(), strict=True):
            ids = torch.arange(offset, offset + tensor.nbytes, device=ext.device)
            chunk.append((tensor.name, code(ids).to(torch.uint8).view(tensor.dtype).view(tensor.shape)))
            chunk_bytes += tensor.nbytes
            if chunk_bytes >= _CHUNK_BYTES:
                ext._update_weights(chunk, peft_config=None, base_sync_done=False)
                chunk, chunk_bytes = [], 0
        ext._update_weights(chunk, peft_config=None, base_sync_done=False)
        for model, model_config in ext._iter_all_models_with_config():
            finish_reload(model, model_config, ext.device)
        return {ptr: view.clone() for ptr, view in _storages(self.model).items()}

    def _add(self, tensor: Stored, storage, src, dst, patterns) -> None:
        """Record the target of one checkpoint tensor; None if only part of it moved or it moved to two storages."""
        name, nbytes = tensor.name, tensor.nbytes
        copies = src.numel() // nbytes
        whole = src.numel() == copies * nbytes and bool((torch.bincount(src, minlength=nbytes) == copies).all())
        if not whole or name in self.targets:
            self.targets[name] = None
            return
        base = int(dst.min())
        pattern = (dst - base).view(nbytes, copies)
        if copies == 1 and torch.equal(pattern[:, 0], torch.arange(nbytes, device=dst.device)):
            pattern = None
        else:  # tensors of one shape share a table
            key = (nbytes, copies, hashlib.blake2b(pattern.cpu().numpy().tobytes()).digest())
            pattern = patterns.setdefault(key, pattern)
        self.targets[name] = Target(storage, base, pattern, nbytes)

    def check(self) -> None:
        """Raise if a reload since the map was built moved a storage the map writes to."""
        if _storages(self.model).keys() != self.storages.keys():
            raise RuntimeError("patch map: the model's storages moved since the map was built")

    @torch.no_grad()
    def apply(self, name: str, values: torch.Tensor, index: torch.Tensor | None = None) -> None:
        """Write the stored `values` of a checkpoint tensor at its flat `index`, or all of it."""
        target = self.targets.get(name)
        if target is None:
            raise KeyError(f"patch map: {name} cannot be patched in place")
        device, item = target.storage.device, values.element_size()
        data = values.to(device).contiguous().view(-1).view(torch.uint8)
        if index is None:
            src = torch.arange(target.nbytes, device=device)
        else:
            src = (index.to(device).long()[:, None] * item + torch.arange(item, device=device)).view(-1)
        if src.numel() != data.numel():
            raise ValueError(f"patch map: {name} got {data.numel()} bytes for {src.numel()}")
        if target.pattern is None:
            target.storage[target.base + src] = data
        else:
            dst = target.pattern[src]
            target.storage[(target.base + dst).view(-1)] = data[:, None].expand_as(dst).reshape(-1)

    def digest(self) -> dict[int, torch.Tensor]:
        """A copy of every storage byte, to compare two ways of reaching the same weights."""
        return {ptr: view.clone() for ptr, view in self.storages.items()}

    def differing(self, before: dict[int, torch.Tensor]) -> dict[str, int]:
        """The storage bytes that differ from a `digest`, counted per checkpoint tensor; "" counts the bytes
        no patchable tensor owns."""
        differs = {ptr: view != before[ptr] for ptr, view in self.storages.items()}
        counts = {"": sum(int(d.sum()) for d in differs.values())}
        for name, target in self.targets.items():
            differ = differs[target.storage.data_ptr()]
            if target.pattern is None:
                count = int(differ[target.base : target.base + target.nbytes].sum())
            else:
                count = int(differ[target.base + target.pattern].sum())
            if count:
                counts[name] = count
                counts[""] -= count
        return {name: count for name, count in counts.items() if count}
