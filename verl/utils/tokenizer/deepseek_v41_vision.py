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
"""Image preprocessing for DeepSeek-V4.1 vision checkpoints.

The checkpoint ships no Hugging Face processor (its repository has the image transform as plain
functions), so :class:`DeepSeekV41Processor` stands in for one. The image math is a port of vLLM's
``vllm/models/deepseek_v41/common/mm_preprocess.py``, itself ported from the model repository's
``image_processor.py``, so span lengths match what vLLM expands each placeholder to.

Each ``<｜deepseek_image｜>`` in a prompt becomes
``[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]``. Every position
of the span carries the placeholder's token id; the roles are the out-of-band ``types`` tensor.
"""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Callable
from io import BytesIO
from typing import Any

IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"
# Role codes of the per-image ``types`` tensor, not token ids: every span position carries the
# placeholder's token id. Same values as the reference ``image_processor.py``
# (https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/image_processor.py).
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int) -> tuple[int, int]:
    """Token grid the aligner produces from a patch grid of this pixel size."""
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    """Span length of one image: a newline per row plus the start and end delimiters."""
    return n_llm_h * (n_llm_w + 1) + 2


def solve_resize_ratio(
    height: float, width: float, patch_size: int, downsample_ratio: int, max_n_token: int
) -> tuple[int, int]:
    """Largest aspect-preserving pixel size whose token grid fits in ``max_n_token``."""
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:  # very tall: collapse to a single column
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:  # very wide: collapse to a single row
        return cell, (max_n_token - 3) * cell
    beta = min(
        math.floor(max_w_float) * cell / width,
        math.floor(max_h_float) * cell / height,
    )
    return (
        math.floor(height * beta / patch_size) * patch_size,
        math.floor(width * beta / patch_size) * patch_size,
    )


def safe_resize(
    height: float,
    width: float,
    best_height: int,
    best_width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int, int, int]:
    """Shrink the pixel size until the image costs at most ``max_n_token`` tokens."""
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def image_token_types(n_llm_h: int, n_llm_w: int):
    """Reading-order span roles: one IMAGE_NEW_LINE per row."""
    import torch

    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)


def load_image(image: Any):
    """Return ``image`` as a PIL image.

    Accepts a PIL image, raw bytes, a ``{"bytes": ...}`` or ``{"image": ...}`` dict, a local path
    (optionally ``file://``) or a base64 ``data:`` URI. Remote URLs must be resolved by the caller,
    so that the image sized here is the one the rollout backend receives.
    """
    from PIL import Image

    if isinstance(image, Image.Image):
        return image
    if isinstance(image, dict):
        if image.get("bytes") is not None:
            return Image.open(BytesIO(image["bytes"]))
        if image.get("image") is not None:
            return load_image(image["image"])
        raise ValueError(f"DeepSeek-V4.1 image dict has neither 'bytes' nor 'image': {sorted(image)}")
    if isinstance(image, bytes | bytearray):
        return Image.open(BytesIO(image))
    if isinstance(image, str):
        if image.startswith("data:"):
            _, _, payload = image.partition(",")
            return Image.open(BytesIO(base64.b64decode(payload)))
        if image.startswith(("http://", "https://")):
            raise ValueError("DeepSeek-V4.1 images must be resolved before tokenization; got a remote URL")
        return Image.open(image.removeprefix("file://"))
    raise TypeError(f"Unsupported DeepSeek-V4.1 image type: {type(image).__name__}")


class DeepSeekV41ImageProcessor:
    """Per-image transform; the PIL-input equivalent of the reference ``load_image``."""

    def __init__(
        self,
        *,
        patch_size: int = 14,
        downsample_ratio: int = 3,
        max_image_tokens: int = 1024,
        min_pixels: int = 295936,
        max_wh_ratio: float | None = None,
    ):
        self.patch_size = patch_size
        self.downsample_ratio = downsample_ratio
        self.max_image_tokens = max_image_tokens
        self.min_pixels = min_pixels
        self.max_wh_ratio = max_wh_ratio

    @classmethod
    def from_vision_config(cls, vision_config: dict[str, Any]) -> DeepSeekV41ImageProcessor:
        """Read the fields vLLM's ``DeepseekV41Config`` reads, with its defaults."""
        return cls(
            patch_size=vision_config.get("patch_size", 14),
            downsample_ratio=vision_config.get("downsample_ratio", 3),
            max_image_tokens=vision_config.get("max_image_tokens", 1024),
            min_pixels=vision_config.get("min_pixels", 295936),
            max_wh_ratio=vision_config.get("max_wh_ratio"),
        )

    def resize_plan(self, width: int, height: int) -> tuple[int, int, int, int]:
        """``(n_llm_h, n_llm_w, best_height, best_width)`` for an image of this size."""
        p = self.patch_size
        if self.max_wh_ratio is not None and width > height * self.max_wh_ratio:
            width = height * self.max_wh_ratio
        if 0 < width * height < self.min_pixels:
            ratio = (self.min_pixels / (width * height)) ** 0.5
            width = int(width * ratio)
            height = int(height * ratio)
        best_width = math.ceil(width / p) * p
        best_height = math.ceil(height / p) * p
        return safe_resize(height, width, best_height, best_width, p, self.downsample_ratio, self.max_image_tokens)

    def num_tokens(self, image: Any) -> int:
        """Span length the image expands to, from its size alone."""
        width, height = load_image(image).size
        n_llm_h, n_llm_w, _, _ = self.resize_plan(width, height)
        return num_image_tokens(n_llm_h, n_llm_w)

    def __call__(self, image: Any):
        """Return ``(patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w)``; patches are bf16 ``(n, 3, p, p)``."""
        import numpy as np
        import torch
        from PIL import ImageOps

        p = self.patch_size
        image = load_image(image).convert("RGB")
        n_llm_h, n_llm_w, best_height, best_width = self.resize_plan(*image.size)
        n_vit_h, n_vit_w = best_height // p, best_width // p
        if self.max_wh_ratio is not None and image.width >= self.max_wh_ratio * image.height:
            image = image.resize((best_width, best_height))
        else:
            # Gray padding as in the reference image_processor.py (via vLLM's load_image); it
            # normalizes to about 0 below.
            image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
        x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
        x = ((x - 0.5) / 0.5).to(torch.bfloat16)
        patches = x.reshape(3, n_vit_h, p, n_vit_w, p).permute(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, p, p)
        return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w


class DeepSeekV41Processor:
    """Minimal processor for DeepSeek-V4.1 vision checkpoints, for verl's multimodal plumbing.

    It exposes what the rollout and trainer code look up on a processor (``tokenizer``,
    ``image_processor``, ``image_token``/``image_token_id``) and returns vLLM's image fields:

    - ``patches``: ``(sum(n_vit_h * n_vit_w), 3, p, p)`` bf16 ViT patches.
    - ``vit_grid``: ``(num_images, 2)`` int64 ``[n_vit_h, n_vit_w]``.
    - ``llm_grid``: ``(num_images, 2)`` int64 ``[n_llm_h, n_llm_w]``.
    - ``types``: concatenated per-image span roles.

    ``text`` is ignored: prompts are rendered and expanded by
    :class:`verl.utils.tokenizer.deepseek_v41.DeepSeekV41ExpandedVLContinuousTokenBuilder`. The model has no
    chat template (``chat_template`` is None) and uses 1D positions (no ``get_rope_index``).
    """

    image_token = IMAGE_PLACEHOLDER

    @property
    def chat_template(self) -> None:
        return None

    @chat_template.setter
    def chat_template(self, value: Any) -> None:
        # HFModelConfig copies the tokenizer's template onto a processor that has none; this processor
        # renders no prompts, and callers read None as "has no apply_chat_template".
        del value

    def __init__(self, tokenizer: Any, image_processor: DeepSeekV41ImageProcessor, image_token_id: int | None = None):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        if image_token_id is None:
            image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        if image_token_id is None:
            raise ValueError(f"DeepSeek-V4.1 tokenizer has no {IMAGE_PLACEHOLDER!r} token")
        self.image_token_id = int(image_token_id)

    def save_pretrained(self, save_directory: str, **kwargs: Any) -> Any:
        """Save the tokenizer; the image settings are the model config's ``vision_config``."""
        return self.tokenizer.save_pretrained(save_directory, **kwargs)

    @classmethod
    def from_config_dict(cls, config: dict[str, Any], tokenizer: Any) -> DeepSeekV41Processor:
        return cls(
            tokenizer,
            DeepSeekV41ImageProcessor.from_vision_config(config.get("vision_config") or {}),
            image_token_id=config.get("image_token_id"),
        )

    def __call__(
        self,
        text: Any = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audio: list[Any] | None = None,
        return_tensors: str | None = "pt",
        **kwargs: Any,
    ):
        import torch
        from transformers import BatchFeature

        del text, return_tensors, kwargs
        if videos or audio:
            raise ValueError("DeepSeek-V4.1 supports image inputs only")
        patches_list, vit_grid, llm_grid_list, types_list = [], [], [], []
        for image in images or []:
            patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = self.image_processor(image)
            patches_list.append(patches)
            vit_grid.append((n_vit_h, n_vit_w))
            llm_grid_list.append((n_llm_h, n_llm_w))
            types_list.append(image_token_types(n_llm_h, n_llm_w))
        if not patches_list:
            return BatchFeature({})
        return BatchFeature(
            {
                "patches": torch.cat(patches_list),
                "vit_grid": torch.tensor(vit_grid, dtype=torch.int64),
                "llm_grid": torch.tensor(llm_grid_list, dtype=torch.int64),
                "types": torch.cat(types_list),
            }
        )


def is_deepseek_v41_vision_config(config: dict[str, Any]) -> bool:
    """Whether a raw ``config.json`` describes a DeepSeek-V4.1 checkpoint with a vision tower."""
    vision_config = config.get("vision_config") or {}
    return config.get("model_type") == "deepseek_v41" and vision_config.get("num_hidden_layers", 0) > 0


def load_deepseek_v41_processor(name_or_path: str, load_tokenizer: Callable[[], Any]) -> DeepSeekV41Processor | None:
    """Build the processor from ``name_or_path``'s ``config.json``, or None for other checkpoints.

    ``load_tokenizer`` is called only for a DeepSeek-V4.1 vision checkpoint.
    """
    from transformers.utils import cached_file

    config_file = cached_file(name_or_path, "config.json", _raise_exceptions_for_missing_entries=False)
    if config_file is None:
        return None
    with open(config_file, encoding="utf-8") as f:
        config = json.load(f)
    if not is_deepseek_v41_vision_config(config):
        return None
    return DeepSeekV41Processor.from_config_dict(config, load_tokenizer())
