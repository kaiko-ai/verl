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
import logging
import math
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from typing import Any, NamedTuple

import torch

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

INDEX, VALUES = "@patch_index", "@patch_values"
# Set by the rollout server for its vLLM workers when rollout.patch_sync is on.
PATCH_SYNC_ENV = "VERL_VLLM_PATCH_SYNC"
_CHUNK_BYTES = 1 << 30
# Positions coded at a time: an int64 each.
_SLICE = 64 << 20
# Storage bytes decoded at a time: small, so that the int64 temporaries of a step are reused.
_STEP = 1 << 21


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


def _storages(model: torch.nn.Module, skip: Callable[[str], bool]) -> dict[int, torch.Tensor]:
    """A byte view of every storage the model's loaded tensors use, by address, but for the tensors named by
    `skip`."""
    from vllm.model_executor.model_loader.reload.direct import loadable_tensors

    views = {}
    for name, tensor in loadable_tensors(model):
        storage = tensor.untyped_storage()
        if storage.nbytes() and storage.data_ptr() not in views and not skip(name):
            views[storage.data_ptr()] = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(storage)
    return views


def _packed(read: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Bytes as (values, run lengths) when that is smaller: a high digit of a position is the same over long
    runs of copied bytes."""
    values, counts = torch.unique_consecutive(read, return_counts=True)
    return (values, counts) if values.nbytes + counts.nbytes < read.nbytes else read


def _unpacked(snapshot: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    return torch.repeat_interleave(*snapshot) if isinstance(snapshot, tuple) else snapshot


def _nbytes(snapshot: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> int:
    return sum(t.nbytes for t in snapshot) if isinstance(snapshot, tuple) else snapshot.nbytes


def _positions(digits: list[torch.Tensor], inverted: torch.Tensor, total: int, start: int, end: int) -> torch.Tensor:
    """The checkpoint position of the bytes [start, end) of a storage; -1 for a byte that was computed or left
    over, which the pass with the inverted digit tells from one that was moved."""
    src = torch.zeros(end - start, dtype=torch.long)
    for digit, read in enumerate(digits):
        src += read[start:end].long() << (8 * digit)
    src[(inverted[start:end] != 255 - (src & 255)) | (src >= total)] = -1
    return src


class PatchMap:
    """The map from checkpoint bytes to the storage bytes of `ext`'s model, but for the storages of the tensors
    named by `skip`. Built before the first weight sync, while the model holds no weights worth keeping: the
    passes overwrite them. The build keeps what it reads in host memory, one byte per storage byte and pass at
    most, and decodes one storage at a time."""

    def __init__(self, ext: Any, tensors: list[Stored], skip: Callable[[str], bool] = lambda name: False):
        self.ext, self.model, self.skip = ext, ext.model_runner.model, skip
        self.bounds = torch.tensor([0] + [t.nbytes for t in tensors]).cumsum(0)
        total = int(self.bounds[-1])
        digits = max(1, (total.bit_length() + 7) // 8)
        cuda = ext.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(ext.device)
            allocated = torch.cuda.memory_allocated(ext.device)
        started = [time.monotonic()]

        # One base-256 digit of each byte's position per pass; a last pass with the lowest digit inverted
        # tells a byte that was moved from one that was computed or left over.
        passes = []
        for digit in range(digits):
            passes.append(self._load(tensors, lambda ids, d=digit: (ids >> (8 * d)) & 255, pack=digit > 0))
            started.append(time.monotonic())
        inverted = self._load(tensors, lambda ids: 255 - (ids & 255))
        started.append(time.monotonic())
        self.storages = _storages(self.model, skip)
        if any(read.keys() != self.storages.keys() for read in passes):
            raise RuntimeError("patch map: the model's storages moved between two reloads")
        raw = (digits + 1) * sum(view.nbytes for view in self.storages.values())
        held = sum(_nbytes(snapshot) for read in [*passes, inverted] for snapshot in read.values())

        self.targets: dict[str, Target] = {}
        patterns: dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        threads = torch.get_num_threads()
        torch.set_num_threads(max(threads, (os.cpu_count() or 1) // 16))
        sizes = self.bounds.diff()
        for ptr, storage in self.storages.items():
            read, flipped = [_unpacked(read.pop(ptr)) for read in passes], inverted.pop(ptr)
            steps = [(start, min(start + _STEP, storage.numel())) for start in range(0, storage.numel(), _STEP)]

            def moved(start: int, end: int, read=read, flipped=flipped):
                """(checkpoint position, tensor, storage byte) of the bytes of a step that were moved."""
                src = _positions(read, flipped, total, start, end)
                keep = src >= 0
                src, dst = src[keep], torch.arange(start, end)[keep]
                if not src.numel():
                    return src, src, dst
                # A step holds bytes of few tensors: only their bounds are searched.
                low, high = (int(torch.searchsorted(self.bounds, edge, right=True)) for edge in (src.min(), src.max()))
                return src, low - 1 + torch.bucketize(src, self.bounds[low:high], right=True), dst

            count = torch.zeros(len(tensors), dtype=torch.long)
            for step in steps:
                count += torch.bincount(moved(*step)[1], minlength=len(tensors))
            first = count.cumsum(0) - count
            # Whole tensors, each byte once, are put in order by counting: a sort of a large storage is far
            # slower.
            placed = torch.full((int(count.sum()),), -1)
            if bool(((count == 0) | (count == sizes)).all()):
                for step in steps:
                    src, owner, dst = moved(*step)
                    placed[first[owner] + src - self.bounds[owner]] = dst
            if bool((placed >= 0).all()):
                for i in count.nonzero().squeeze(1).tolist():
                    self._add(tensors[i], storage, placed[first[i] : first[i] + count[i]], 1, patterns)
                continue
            src, _, dst = (torch.cat(parts) for parts in zip(*(moved(*step) for step in steps), strict=True))
            order = src.argsort(stable=True)
            src, dst = src[order], dst[order]
            for i in count.nonzero().squeeze(1).tolist():
                piece = slice(int(first[i]), int(first[i] + count[i]))
                copies = int(count[i] // sizes[i])
                whole = count[i] == copies * sizes[i] and bool(
                    (torch.bincount(src[piece] - self.bounds[i], minlength=int(sizes[i])) == copies).all()
                )
                self._add(tensors[i], storage, dst[piece] if whole else None, copies, patterns)
        torch.set_num_threads(threads)
        started.append(time.monotonic())
        # A tensor that reaches no storage is one the loaders drop, such as another rank's experts.
        self.dropped = {t.name for t in tensors} - self.targets.keys()
        unpatchable = [name for name, target in self.targets.items() if target is None]
        self.targets = {name: target for name, target in self.targets.items() if target is not None}
        left, dropped = (
            dict(Counter(re.sub(r"\d+", "N", name) for name in names)) for names in (unpatchable, self.dropped)
        )
        peak = torch.cuda.max_memory_allocated(ext.device) - allocated if cuda else 0
        logger.warning(
            f"patch map: {len(self.targets)} of {len(tensors)} checkpoint tensors ({total} bytes) can be "
            f"patched, {sum(t.pattern is not None for t in self.targets.values())} of them through "
            f"{sum(map(len, patterns.values()))} tables, after {digits + 1} passes of "
            f"{[round(end - start, 1) for start, end in zip(started, started[1:-1], strict=False)]} s and "
            f"{round(started[-1] - started[-2], 1)} s of decoding; the build "
            f"held {held} bytes of the {raw} read from {len(self.storages)} storages and at most {peak} bytes "
            f"on {ext.device}; not patchable: {left}; dropped by the loaders: {dropped}"
        )

    def _load(self, tensors, code, pack: bool = False) -> dict:
        """Reload the model with every tensor's bytes set to `code` of their position; the storage bytes after,
        in host memory."""
        from vllm.model_executor.model_loader.reload import finish_reload, start_reload

        ext = self.ext
        for model in ext._iter_all_models():
            start_reload(model)
        chunk, chunk_bytes = [], 0
        for tensor, offset in zip(tensors, self.bounds[:-1].tolist(), strict=True):
            data = torch.empty(tensor.nbytes, dtype=torch.uint8, device=ext.device)
            for start in range(0, tensor.nbytes, _SLICE):
                ids = torch.arange(offset + start, offset + min(start + _SLICE, tensor.nbytes), device=ext.device)
                data[start : start + ids.numel()] = code(ids).to(torch.uint8)
            chunk.append((tensor.name, data.view(tensor.dtype).view(tensor.shape)))
            chunk_bytes += tensor.nbytes
            if chunk_bytes >= _CHUNK_BYTES:
                ext._update_weights(chunk, peft_config=None, base_sync_done=False)
                chunk, chunk_bytes = [], 0
        ext._update_weights(chunk, peft_config=None, base_sync_done=False)
        for model, model_config in ext._iter_all_models_with_config():
            finish_reload(model, model_config, ext.device)
        read = {ptr: view.to("cpu", copy=True) for ptr, view in _storages(self.model, self.skip).items()}
        return {ptr: _packed(view) for ptr, view in read.items()} if pack else read

    def _add(self, tensor: Stored, storage, dst: torch.Tensor | None, copies: int, patterns) -> None:
        """Record the target of one checkpoint tensor from the storage bytes its bytes moved to, in its own
        order, `copies` of each; None if only part of it moved (`dst` None) or it moved to two storages."""
        name, nbytes = tensor.name, tensor.nbytes
        if dst is None or name in self.targets:
            self.targets[name] = None
            return
        base = int(dst.min())
        pattern = (dst - base).view(nbytes, copies)
        if copies == 1 and torch.equal(pattern[:, 0], torch.arange(nbytes)):
            pattern = None
        else:  # tensors of one shape share a table
            tables = patterns.setdefault((storage.device, nbytes, copies), [])
            shared = next((on_device for host, on_device in tables if torch.equal(host, pattern)), None)
            if shared is None:
                shared = pattern.to(storage.device)
                tables.append((pattern, shared))
            pattern = shared
        self.targets[name] = Target(storage, base, pattern, nbytes)

    def check(self) -> None:
        """Raise if a reload since the map was built moved a storage the map writes to."""
        if _storages(self.model, self.skip).keys() != self.storages.keys():
            raise RuntimeError("patch map: the model's storages moved since the map was built")

    @torch.no_grad()
    def apply(self, name: str, values: torch.Tensor, index: torch.Tensor | None = None) -> None:
        """Write the stored `values` of a checkpoint tensor at its flat `index`, or all of it; nothing for a
        tensor the loaders drop."""
        if name in self.dropped:
            return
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
            # A view of the tensor's own bytes: an index past them raises and cannot reach its neighbour.
            target.storage.narrow(0, target.base, target.nbytes)[src] = data
        else:
            dst = target.pattern[src]
            target.storage[(target.base + dst).view(-1)] = data[:, None].expand_as(dst).reshape(-1)

    def digest(self) -> dict[int, torch.Tensor]:
        """A copy of every storage byte in host memory, to compare two ways of reaching the same weights."""
        return {ptr: view.to("cpu", copy=True) for ptr, view in self.storages.items()}

    def differing(self, before: dict[int, torch.Tensor]) -> dict[str, int]:
        """The storage bytes that differ from a `digest`, counted per checkpoint tensor; "" counts the bytes
        no patchable tensor owns."""
        owned: dict[int, list[tuple[str, Target]]] = {}
        for name, target in self.targets.items():
            owned.setdefault(target.storage.data_ptr(), []).append((name, target))
        counts = {"": 0}
        for ptr, view in self.storages.items():
            differ = view != before[ptr].to(view.device)
            counts[""] += int(differ.sum())
            for name, target in owned.get(ptr, []) if differ.any() else []:
                if target.pattern is None:
                    count = int(differ[target.base : target.base + target.nbytes].sum())
                else:
                    count = int(differ[target.base + target.pattern].sum())
                if count:
                    counts[name] = count
                    counts[""] -= count
        return {name: count for name, count in counts.items() if count}
