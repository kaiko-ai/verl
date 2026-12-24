# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Builder-backed Megatron-Bridge models behind the provider calls the Megatron engine makes.

Megatron-Bridge builds some model families (DeepSeek-V4.1) only from a ``ModelConfig`` through
``AutoBridge.get_model``; they have no ``GPTModelProvider``.
"""

import math
from typing import Any

import torch

# HF ``model_type`` of the families that Megatron-Bridge builds only through ``AutoBridge.get_model``.
BUILDER_ONLY_MODEL_TYPES = frozenset({"deepseek_v41"})


def is_deepseek_v41(tf_config) -> bool:
    """Whether ``tf_config`` is the transformer config of Megatron-Bridge's DeepSeek-V4.1 model."""
    return hasattr(tf_config, "csa2_index_source_layers")


def deepseek_v41_min_local_rows(tf_config, *, dynamic: bool = False) -> int | None:
    """Rows a context-parallel rank must hold for the DeepSeek-V4.1 model; ``None`` when no minimum applies.

    Every layer of a rank reads the last rows of the rank before it: the tokens its attention window and its
    n-gram reach back to, extended to the start of a compressed position. Megatron-Bridge's ``DocumentLayout``
    rejects a rank that holds fewer rows than that, so THD packing pads short batches up to it.

    With one static context-parallel rank nothing is read from another rank and the packing stays as it is.
    ``dynamic`` asks for the minimum whatever the static size, since a dynamic group sets its own size and its
    padding mask has to match the packing of the forward pass.
    """
    if not is_deepseek_v41(tf_config):
        return None
    if not dynamic and getattr(tf_config, "context_parallel_size", 1) <= 1:
        return None
    # Keep in step with Megatron-Bridge: the reach and alignment DeepSeekV41Stack passes to DocumentLayout,
    # which needs reach + alignment - 1 rows.
    ngram = tf_config.engram_max_ngram_size if getattr(tf_config, "engram_layers", None) else 1
    reach = max(tf_config.csa_window_size, ngram) - 1
    alignment = math.lcm(*(ratio for ratio in tf_config.csa_compress_ratios or [] if ratio))
    return reach + alignment - 1 or None


def inner_layer(layer):
    """The Megatron-Core transformer layer of a decoder layer.

    DeepSeek-V4.1 nests it under ``inner_layer``, inside the layer's hyper connection; other models' decoder
    layers are the transformer layer itself.
    """
    return getattr(layer, "inner_layer", layer)


def freeze_nested_moe_router(model):
    """``freeze_moe_router`` for decoder layers that nest their transformer layer under ``inner_layer``."""
    # Keep in step with ``freeze_moe_router`` (Megatron-Bridge's train_utils, through verl.models.mcore.bridge):
    # the same router and shared-expert gate parameters.
    chunks = model if isinstance(model, list) else [model]
    for chunk in chunks:
        for layer in getattr(getattr(chunk, "decoder", None), "layers", None) or []:
            mlp = getattr(inner_layer(layer), "mlp", None)
            for module, names in (
                (getattr(mlp, "router", None), ("weight", "bias")),
                (getattr(mlp, "shared_experts", None), ("gate_weight", "gate_bias")),
            ):
                for name in names:
                    parameter = getattr(module, name, None)
                    if parameter is not None:
                        parameter.requires_grad = False
    return chunks


def freeze_expert_layers(blocks):
    """A hook that freezes the routed experts of the given blocks, counted as the checkpoint counts its layers.

    A frozen expert keeps its weight but gets no gradient and no optimizer state.
    """
    blocks = set(blocks)

    def hook(model):
        chunks = model if isinstance(model, list) else [model]
        for chunk in chunks:
            for layer in getattr(getattr(chunk, "decoder", None), "layers", None) or []:
                # DeepSeek-V4.1 builds a block as two decoder layers: attention, then MoE.
                per_block = 2 if hasattr(layer, "inner_layer") else 1
                experts = getattr(getattr(inner_layer(layer), "mlp", None), "experts", None)
                if experts is not None and (layer.layer_number - 1) // per_block in blocks:
                    experts.requires_grad_(False)
        return chunks

    return hook


class BuilderModelProvider:
    """A builder-backed model's ``ModelConfig``, with the provider methods the engine calls.

    Attribute reads and writes go to the model config, which routes transformer fields to its nested
    transformer config and rejects names that neither declares.
    """

    def __init__(self, bridge):
        object.__setattr__(self, "_bridge", bridge)
        object.__setattr__(self, "model_config", bridge.get_model_config())

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model_config, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.model_config, name, value)

    def apply_overrides_and_finalize(self, dtype: torch.dtype | None = None, overrides: dict | None = None):
        if dtype is not None:
            self.params_dtype = dtype
            self.fp16 = dtype == torch.float16
            self.bf16 = dtype == torch.bfloat16
        for name, value in (overrides or {}).items():
            setattr(self, name, value)
        self.model_config.finalize()
        return self

    def register_pre_wrap_hook(self, hook) -> None:
        def keep_model_list(model):
            result = hook(model)
            return model if result is None else result

        self.model_config.pre_wrap_hooks.append(keep_model_list)

    def provide_distributed_model(self, *, fp16=None, bf16=None, **kwargs):
        """Build the model stages with random weights; the engine loads the checkpoint afterwards."""
        del fp16, bf16  # the transformer config carries them
        return self._bridge.get_model(self.model_config, load_weights=False, **kwargs)
