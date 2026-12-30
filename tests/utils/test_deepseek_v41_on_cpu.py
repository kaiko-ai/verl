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
"""DeepSeek-V4.1 prompt encoding, Continuous Token builder and tool parser.

The expected prompts were rendered with vLLM v0.34.0's ``vllm/tokenizers/deepseek_v41_encoding.py``.
"""

import asyncio
import json

import pytest
from PIL import Image

from verl.experimental.agent_loop.tool_parser import DeepSeekV41ToolParser, ToolParser
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder
from verl.utils.tokenizer.deepseek_v41 import (
    EOS_TOKEN,
    DeepSeekV41ContinuousTokenBuilder,
    DeepSeekV41ExpandedVLContinuousTokenBuilder,
)
from verl.utils.tokenizer.deepseek_v41_vision import (
    IMAGE_PLACEHOLDER,
    DeepSeekV41ImageProcessor,
    DeepSeekV41Processor,
    load_deepseek_v41_processor,
)
from verl.workers.rollout.utils import dedup_image_tokens

BOS = "<｜begin▁of▁sentence｜>"
EFFORT_75 = "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
TOOL_TURN = (
    '<｜Assistant｜></think>ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="search">\n'
    '<｜DSML｜ parameter name="q" string="true">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
    '<｜DSML｜ invoke name="calc">\n<｜DSML｜ parameter name="x" string="false">3</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
)


class _CharTokenizer:
    """One token per character, with the EOS marker as a single token."""

    eos_id = 0

    def encode(self, text, add_special_tokens=False):
        ids, index = [], 0
        while index < len(text):
            if text.startswith(EOS_TOKEN, index):
                ids.append(self.eos_id)
                index += len(EOS_TOKEN)
            else:
                ids.append(ord(text[index]))
                index += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join(EOS_TOKEN if i == self.eos_id else chr(i) for i in ids)

    def convert_tokens_to_ids(self, token):
        return self.eos_id if token == EOS_TOKEN else None

    def get_vocab(self):
        return {EOS_TOKEN: self.eos_id}


def _builder(**chat_template_kwargs) -> DeepSeekV41ContinuousTokenBuilder:
    return DeepSeekV41ContinuousTokenBuilder(_CharTokenizer(), chat_template_kwargs=chat_template_kwargs)


def _call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _tool_conversation():
    return [
        {"role": "user", "content": "w?"},
        {
            "role": "assistant",
            "content": "ok",
            "tool_calls": [_call("c1", "search", {"q": "x"}), _call("c2", "calc", '{"x": 3}')],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "3"},
        {"role": "tool", "tool_call_id": "c1", "content": "found"},
    ]


def test_initial_prompt_defaults_to_thinking_with_high_effort():
    builder = _builder()
    prompt = builder.tokenizer.decode(builder.build_initial_tokens([{"role": "user", "content": "hi"}]))
    assert prompt == f"{BOS}<｜System｜>{EFFORT_75}<｜User｜>hi<｜Assistant｜><think>"


def test_initial_prompt_chat_mode_has_no_effort_line():
    builder = _builder(enable_thinking=False)
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]
    assert builder.tokenizer.decode(builder.build_initial_tokens(messages)) == (
        f"{BOS}<｜System｜>S<｜User｜>hi<｜Assistant｜></think>"
    )


def test_reasoning_effort_none_turns_thinking_off():
    builder = _builder(reasoning_effort="none")
    prompt = builder.tokenizer.decode(builder.build_initial_tokens([{"role": "user", "content": "hi"}]))
    assert prompt == f"{BOS}<｜User｜>hi<｜Assistant｜></think>"


def test_invalid_reasoning_effort_is_rejected_at_construction():
    with pytest.raises(ValueError, match="reasoning effort"):
        _builder(reasoning_effort="medium")


def test_tool_results_are_sorted_by_call_order_in_one_user_turn():
    builder = _builder(enable_thinking=False)
    prompt = builder.tokenizer.decode(builder.build_initial_tokens(_tool_conversation()))
    assert prompt == (
        f"{BOS}<｜User｜>w?{TOOL_TURN}<｜User｜><tool_result>found</tool_result>\n\n"
        "<tool_result>3</tool_result><｜Assistant｜></think>"
    )


def test_tools_go_into_a_leading_system_message():
    builder = _builder(enable_thinking=False)
    tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    prompt = builder.tokenizer.decode(builder.build_initial_tokens([{"role": "user", "content": "hi"}], tools=tools))
    assert prompt.startswith(
        f"{BOS}<｜System｜>\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question. "
        'You can invoke tools by writing a "<｜DSML｜ calls>" block'
    )
    assert prompt.endswith(
        '{"name": "search", "parameters": {"type": "object"}}\n\n'
        "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
        "<｜User｜>hi<｜Assistant｜></think>"
    )


def test_merge_after_tool_call_matches_single_pass_and_inserts_missing_eos():
    builder = _builder(enable_thinking=False)
    messages = _tool_conversation()
    expected = builder.build_initial_tokens(messages)
    # The runtime stream stopped generating right before EOS.
    runtime = (
        builder.build_initial_tokens(messages[:1])
        + builder.tokenizer.encode(TOOL_TURN)[len("<｜Assistant｜></think>") : -1]
    )

    result = builder.merge_context_tokens(messages[:2], messages, runtime)

    assert result.token_ids == expected
    assert result.inserted_token_ids == [builder.tokenizer.eos_id]


def test_mid_conversation_system_message_is_answered_like_a_user_turn():
    builder = _builder(reasoning_effort=30, drop_thinking=False)
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b", "reasoning_content": "r"},
        {"role": "system", "content": "rule"},
    ]
    expected = (
        f"{BOS}<｜System｜>Reasoning Effort: 30 (range 1-100, the higher the value, the more thorough the reasoning)"
        "\n\n<｜User｜>a<｜Assistant｜><think>r</think>b<｜end▁of▁sentence｜><｜System｜>rule<｜Assistant｜><think>"
    )
    assert builder.tokenizer.decode(builder.build_initial_tokens(messages)) == expected

    runtime = builder.build_initial_tokens(messages[:1]) + builder.tokenizer.encode(f"r</think>b{EOS_TOKEN}")
    merged = builder.merge_context_tokens(messages[:2], messages, runtime)
    assert builder.tokenizer.decode(merged.token_ids) == expected


def test_append_to_a_user_turn_is_rejected():
    builder = _builder(enable_thinking=False)
    messages = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
    with pytest.raises(ValueError, match="cannot append"):
        builder.tokenize_context_incremental_messages(messages[:1], messages)


def test_image_content_is_rejected():
    builder = _builder()
    message = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
    with pytest.raises(ValueError, match="text content only"):
        builder.build_initial_tokens([message])


IMAGE_ID = 129264


class _VLCharTokenizer(_CharTokenizer):
    """``_CharTokenizer`` with ``<｜deepseek_image｜>`` as the single token 129264."""

    def encode(self, text, add_special_tokens=False):
        ids = []
        for index, piece in enumerate(text.split(IMAGE_PLACEHOLDER)):
            if index:
                ids.append(IMAGE_ID)
            ids.extend(super().encode(piece))
        return ids

    def decode(self, ids, skip_special_tokens=False):
        decode = super().decode
        return "".join(IMAGE_PLACEHOLDER if i == IMAGE_ID else decode([i]) for i in ids)

    def convert_tokens_to_ids(self, token):
        return IMAGE_ID if token == IMAGE_PLACEHOLDER else super().convert_tokens_to_ids(token)


def _processor() -> DeepSeekV41Processor:
    return DeepSeekV41Processor(_VLCharTokenizer(), DeepSeekV41ImageProcessor())


def _vl_builder(**chat_template_kwargs) -> DeepSeekV41ExpandedVLContinuousTokenBuilder:
    return DeepSeekV41ExpandedVLContinuousTokenBuilder(
        _VLCharTokenizer(), _processor(), chat_template_kwargs=chat_template_kwargs
    )


def _image(width=420, height=420):
    return Image.new("RGB", (width, height), color=(10, 20, 30))


def _collapse(ids):
    return [i for n, i in enumerate(ids) if not (i == IMAGE_ID and n and ids[n - 1] == IMAGE_ID)]


def test_image_span_length_follows_vllm_resize():
    # 420x420 is upscaled to min_pixels (543x543), padded to 546x546: a 39x39 ViT grid pooled 3x to
    # 13x13, plus a newline per row and the two delimiters.
    assert DeepSeekV41ImageProcessor().num_tokens(_image()) == 13 * 14 + 2
    # A large image is shrunk to fit max_image_tokens.
    assert DeepSeekV41ImageProcessor().num_tokens(_image(4000, 3000)) <= 1024


def test_processor_returns_vllm_image_fields():
    out = _processor()(images=[_image()])
    assert out["patches"].shape == (39 * 39, 3, 14, 14)
    assert out["vit_grid"].tolist() == [[39, 39]]
    assert out["llm_grid"].tolist() == [[13, 13]]
    assert out["types"].shape == (13 * 14 + 2,)


def test_vl_initial_prompt_expands_each_image_placeholder():
    builder = _vl_builder(enable_thinking=False)
    message = {"role": "user", "content": [{"type": "text", "text": "what?"}, {"type": "image_url"}]}

    ids = builder.build_initial_tokens([message], images=[_image()])

    assert ids.count(IMAGE_ID) == 13 * 14 + 2
    assert builder.tokenizer.decode(_collapse(ids)) == (
        f"{BOS}<｜User｜>what?\n\n{IMAGE_PLACEHOLDER}<｜Assistant｜></think>"
    )


def test_vl_tool_image_append_matches_single_pass():
    builder = _vl_builder(enable_thinking=False)
    image = _image(300, 600)
    messages = [
        {"role": "user", "content": "w?"},
        {"role": "assistant", "content": "ok", "tool_calls": [_call("c1", "search", {"q": "x"})]},
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": [{"type": "text", "text": "found"}, {"type": "image", "image": image}],
        },
    ]
    expected = builder.build_initial_tokens(messages, images=[image])
    turn = (
        '<｜Assistant｜></think>ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="search">\n'
        '<｜DSML｜ parameter name="q" string="true">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
        f"</｜DSML｜ calls>{EOS_TOKEN}"
    )
    runtime = (
        builder.build_initial_tokens(messages[:1]) + builder.tokenizer.encode(turn)[len("<｜Assistant｜></think>") :]
    )

    merged = builder.merge_context_tokens(messages[:2], messages, runtime)

    assert merged.token_ids == expected
    assert expected.count(IMAGE_ID) == builder.processor.image_processor.num_tokens(image)


def test_vl_rejects_images_reordered_by_tool_sorting():
    builder = _vl_builder(enable_thinking=False)
    first, second = _image(), _image(600, 300)
    messages = [
        {"role": "user", "content": "w?"},
        {"role": "assistant", "content": "", "tool_calls": [_call("c1", "a", {}), _call("c2", "b", {})]},
        {"role": "tool", "tool_call_id": "c2", "content": [{"type": "image", "image": first}]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image", "image": second}]},
    ]
    with pytest.raises(ValueError, match=r"order \[1, 0\]"):
        builder.build_initial_tokens(messages, images=[first, second])


def test_vl_rejects_image_count_mismatch_and_placeholder_text():
    builder = _vl_builder()
    message = {"role": "user", "content": [{"type": "image_url"}]}
    with pytest.raises(ValueError, match="order"):
        builder.build_initial_tokens([message], images=[_image(), _image()])
    with pytest.raises(ValueError, match="image token"):
        builder.build_initial_tokens([{"role": "user", "content": f"x{IMAGE_PLACEHOLDER}"}])


def test_wiring_selects_vl_builder_only_with_a_processor():
    tokenizer = _VLCharTokenizer()
    text = create_continuous_token_builder(tokenizer, hf_model_type="deepseek_v41")
    vl = create_continuous_token_builder(tokenizer, hf_model_type="deepseek_v41", processor=_processor())
    assert type(text) is DeepSeekV41ContinuousTokenBuilder
    assert type(vl) is DeepSeekV41ExpandedVLContinuousTokenBuilder


def test_dedup_collapses_each_image_span_to_one_placeholder():
    builder = _vl_builder(enable_thinking=False)
    message = {"role": "user", "content": [{"type": "image_url"}, {"type": "image_url"}]}
    ids = builder.build_initial_tokens([message], images=[_image(), _image(600, 300)])

    assert dedup_image_tokens(ids, builder.processor) == _collapse(ids)
    assert _collapse(ids).count(IMAGE_ID) == 2


@pytest.mark.parametrize(("vision_layers", "loads"), [(2, True), (0, False)])
def test_processor_loads_only_for_vision_checkpoints(tmp_path, vision_layers, loads):
    config = {
        "model_type": "deepseek_v41",
        "image_token_id": IMAGE_ID,
        "vision_config": {"num_hidden_layers": vision_layers, "max_image_tokens": 512},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))

    processor = load_deepseek_v41_processor(str(tmp_path), _VLCharTokenizer)

    assert (processor is not None) == loads
    if loads:
        assert processor.image_token_id == IMAGE_ID
        assert processor.image_processor.max_image_tokens == 512


class _DecodeTokenizer:
    pad_token = None

    def decode(self, ids, skip_special_tokens=False):
        return ids


def test_deepseek_v41_tool_parser_reads_spaced_dsml():
    parser = ToolParser.get_tool_parser("deepseek_v41", _DecodeTokenizer())
    assert isinstance(parser, DeepSeekV41ToolParser)
    text = "r</think>ok" + TOOL_TURN.removeprefix("<｜Assistant｜></think>ok")

    content, calls = asyncio.run(parser.extract_tool_calls(text))

    assert content == "ok"
    assert [(call.name, call.arguments) for call in calls] == [("search", '{"q": "x"}'), ("calc", '{"x": 3}')]


def _v41_tf_config(**overrides):
    from types import SimpleNamespace

    fields = dict(
        csa2_index_source_layers=[0],
        context_parallel_size=4,
        csa_window_size=128,
        csa_compress_ratios=[4, 0, 16, 0, 0, 0],
        engram_layers=[2],
        engram_max_ngram_size=4,
    )
    return SimpleNamespace(**{**fields, **overrides})


def test_min_local_rows_is_the_halo_a_context_parallel_rank_sends():
    from verl.utils.megatron.builder_provider import deepseek_v41_min_local_rows

    # reach = max(window, n-gram) - 1 = 127; alignment = lcm(4, 16) = 16
    assert deepseek_v41_min_local_rows(_v41_tf_config()) == 127 + 16 - 1
    # without Engram layers the n-gram does not count
    assert deepseek_v41_min_local_rows(_v41_tf_config(csa_window_size=2, engram_layers=None)) == 1 + 16 - 1
    assert deepseek_v41_min_local_rows(_v41_tf_config(csa_window_size=2, engram_max_ngram_size=6)) == 5 + 16 - 1


def test_min_local_rows_applies_only_with_context_parallelism_on_v41():
    from types import SimpleNamespace

    from verl.utils.megatron.builder_provider import deepseek_v41_min_local_rows

    one_rank = _v41_tf_config(context_parallel_size=1)
    assert deepseek_v41_min_local_rows(one_rank) is None
    assert deepseek_v41_min_local_rows(one_rank, dynamic=True) == 142
    other_model = SimpleNamespace(context_parallel_size=4, csa_window_size=128)
    assert deepseek_v41_min_local_rows(other_model, dynamic=True) is None
