# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Prompt encoding and Continuous Token support for DeepSeek-V4.1.

V4.1 changes the V4 prompt format (:mod:`verl.utils.tokenizer.deepseek`) in four ways: DSML tags
carry a leading space (``<｜DSML｜ calls>``, ``<｜DSML｜ invoke>``, ``<｜DSML｜ parameter>``), the
reasoning effort is a numeric budget rendered after a leading ``<｜System｜>`` token, system
messages may appear mid-conversation (``<｜System｜>``, answered like a user turn), and tool results
are sorted by the order of the calls they answer.

:func:`encode_messages` is a port of vLLM's ``vllm/tokenizers/deepseek_v41_encoding.py`` (v0.34.0),
itself adapted from ``encoding/encoding.py`` in the DeepSeek-V4.1 model repository, and
:meth:`DeepSeekV41ContinuousTokenBuilder._normalize` ports the request handling of vLLM's
``deepseek_v41.py`` tokenizer (defaults: thinking on, effort ``"high"``; tools go into the first
system message). :class:`DeepSeekV41ContinuousTokenBuilder` is text only and rejects image content;
:class:`DeepSeekV41ExpandedVLContinuousTokenBuilder` renders each image as ``<｜deepseek_image｜>``, as
vLLM does, and expands it into the image's full token span. The matching decoder is
:class:`verl.experimental.agent_loop.tool_parser.DeepSeekV41ToolParser`.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Optional

from .continuous_token import VLContinuousTokenMixin
from .deepseek import DeepSeekV4ContinuousTokenBuilder
from .deepseek_v41_vision import IMAGE_PLACEHOLDER
from .tokenizer import normalize_token_ids

BOS_TOKEN = "<｜begin▁of▁sentence｜>"
EOS_TOKEN = "<｜end▁of▁sentence｜>"
SYSTEM_TOKEN = "<｜System｜>"
USER_TOKEN = "<｜User｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
LATEST_REMINDER_TOKEN = "<｜latest_reminder｜>"
THINK_START_TOKEN = "<think>"
THINK_END_TOKEN = "</think>"
DSML_TOKEN = "｜DSML｜"

TOOL_CALLS_TAG = f"{DSML_TOKEN} calls"
INVOKE_TAG = f"{DSML_TOKEN} invoke"
PARAMETER_TAG = f"{DSML_TOKEN} parameter"

TASK_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}

REASONING_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)
REASONING_EFFORT_BUDGETS: dict[str, int] = {"low": 50, "high": 75, "xhigh": 75, "max": 100}
DEFAULT_REASONING_EFFORT = "high"

TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by \
writing a "<{calls}>" block like the following:

<{calls}>
<{invoke} name="$TOOL_NAME">
<{parameter} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{parameter}>
...
</{invoke}>
<{invoke} name="$TOOL_NAME2">
...
</{invoke}>
</{calls}>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, \
booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {think_start}), you MUST output your complete reasoning \
inside {think_start}...{think_end} BEFORE any tool calls or final response.

Otherwise, output directly after {think_end} with tool calls or final response.

### Available Tool Schemas

{schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""

RESPONSE_FORMAT_TEMPLATE = "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"

_ROLES = ("system", "developer", "user", "assistant", "tool", "latest_reminder")
_TEXT_PART_TYPES = ("text", "input_text", "output_text")
# vLLM's image part types plus verl's ``image`` blocks; ``image_embeds`` has no image to size.
_IMAGE_PART_TYPES = ("image", "image_url", "input_image", "image_pil")
# Each message's source image indices, in placeholder order; set by ``_normalize``.
_IMAGE_INDICES = "_image_indices"


def _to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return json.dumps(value, ensure_ascii=True)


def render_tools(tools: list[dict[str, Any]]) -> str:
    """Render OpenAI-format tool schemas into the V4.1 tool prompt."""
    return TOOLS_TEMPLATE.format(
        calls=TOOL_CALLS_TAG,
        invoke=INVOKE_TAG,
        parameter=PARAMETER_TAG,
        think_start=THINK_START_TOKEN,
        think_end=THINK_END_TOKEN,
        schemas="\n".join(_to_json(tool["function"]) for tool in tools),
    )


def _render_arguments(arguments: Any) -> str:
    original = arguments
    if not isinstance(arguments, dict):
        # Tolerates JSON strings, including double-encoded ones, as the reference encoder does.
        for _ in range(2):
            if not isinstance(arguments, str):
                break
            try:
                arguments = json.loads(arguments)
            except Exception:
                break
        if not isinstance(arguments, dict):
            arguments = {"arguments": original}
    return "\n".join(
        f'<{PARAMETER_TAG} name="{key}" string="{"true" if isinstance(value, str) else "false"}">'
        f"{value if isinstance(value, str) else _to_json(value)}</{PARAMETER_TAG}>"
        for key, value in arguments.items()
    )


def _render_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    calls = "\n".join(
        f'<{INVOKE_TAG} name="{call["function"]["name"]}">\n'
        f"{_render_arguments(call['function']['arguments'])}\n</{INVOKE_TAG}>"
        for call in tool_calls
    )
    return f"\n\n<{TOOL_CALLS_TAG}>\n{calls}\n</{TOOL_CALLS_TAG}>"


def _render_reasoning_effort(index: int, thinking: bool, effort: str | int | None) -> str:
    effort = DEFAULT_REASONING_EFFORT if effort is None else effort
    if not ((type(effort) is int and 1 <= effort <= 100) or effort in REASONING_EFFORT_BUDGETS):
        raise ValueError(
            f"Invalid DeepSeek-V4.1 reasoning effort {effort!r}: expected an int in [1, 100] or one of "
            f"{list(REASONING_EFFORT_BUDGETS)}"
        )
    if index != 0 or not thinking:
        return ""
    budget = REASONING_EFFORT_BUDGETS[effort] if isinstance(effort, str) else effort
    return REASONING_EFFORT_TEMPLATE.format(budget=budget)


def _merge_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold tool results and consecutive user messages into user messages with ``content_blocks``."""
    merged: list[dict[str, Any]] = []
    for message in messages:
        message = copy.deepcopy(message)
        role = message.get("role")
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.get("tool_call_id", ""),
                "content": message.get("content", ""),
                _IMAGE_INDICES: message.get(_IMAGE_INDICES, []),
            }
            if merged and merged[-1].get("role") == "user" and "content_blocks" in merged[-1]:
                merged[-1]["content_blocks"].append(block)
            else:
                merged.append({"role": "user", "content_blocks": [block]})
        elif role == "user":
            blocks = message.get("content_blocks")
            if blocks is None:
                blocks = [
                    {
                        "type": "text",
                        "text": message.get("content", ""),
                        _IMAGE_INDICES: message.get(_IMAGE_INDICES, []),
                    }
                ]
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
                and merged[-1].get("task") is None
            ):
                merged[-1]["content_blocks"].extend(blocks)
            else:
                message["content_blocks"] = blocks
                merged.append(message)
        else:
            merged.append(message)
    return merged


def _sort_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order each user message's tool results like the calls of the preceding assistant message."""
    call_order: dict[str, int] = {}
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            call_order = {}
            for index, call in enumerate(message["tool_calls"]):
                call_id = call.get("id") or call.get("function", {}).get("id", "")
                if call_id:
                    call_order[call_id] = index
        elif message.get("role") == "user" and message.get("content_blocks"):
            results = [block for block in message["content_blocks"] if block.get("type") == "tool_result"]
            if len(results) > 1 and call_order:
                ordered = iter(sorted(results, key=lambda block: call_order.get(block.get("tool_use_id", ""), 0)))
                message["content_blocks"] = [
                    next(ordered) if block.get("type") == "tool_result" else block
                    for block in message["content_blocks"]
                ]
    return messages


def _last_user_index(messages: list[dict[str, Any]]) -> int:
    """Index of the last user turn; mid-conversation system messages count, tool-result-only ones do not."""
    for index in range(len(messages) - 1, -1, -1):
        role = messages[index].get("role")
        if role in ("user", "developer") or (role == "system" and index > 0):
            blocks = messages[index].get("content_blocks")
            if blocks and not any(block.get("type") in ("text", "image", "image_url") for block in blocks):
                continue
            return index
    return -1


def _drop_thinking_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop reasoning from assistant turns, and developer messages, before the last user turn."""
    last_user = _last_user_index(messages)
    kept = []
    for index, message in enumerate(messages):
        role = message.get("role")
        if role in ("user", "system", "tool", "latest_reminder", "direct_search_results") or index >= last_user:
            kept.append(message)
        elif role == "assistant":
            message = copy.copy(message)
            message.pop("reasoning_content", None)
            kept.append(message)
    return kept


def _render_user_blocks(blocks: list[dict[str, Any]]) -> str:
    parts = []
    for block in blocks:
        block_type = block.get("type")
        if block_type == "text":
            parts.append(block.get("text", ""))
        elif block_type == "tool_result":
            content = block.get("content", "")
            if isinstance(content, list):
                content = "\n\n".join(
                    part.get("text", "") if part.get("type") == "text" else f"[Unsupported {part.get('type')}]"
                    for part in content
                )
            parts.append(f"<tool_result>{content}</tool_result>")
        else:
            parts.append(f"[Unsupported {block_type}]")
    return "\n\n".join(parts)


def _render_message(
    index: int,
    messages: list[dict[str, Any]],
    *,
    thinking: bool,
    drop_thinking: bool,
    reasoning_effort: str | int | None,
    add_generation_prompt: bool,
) -> str:
    message = messages[index]
    role = message.get("role")
    content = message.get("content")
    last_user = _last_user_index(messages)

    effort_prompt = _render_reasoning_effort(index, thinking, reasoning_effort)
    prompt = SYSTEM_TOKEN if index == 0 and (effort_prompt or role == "system") else ""
    prompt += effort_prompt

    if role in ("system", "developer"):
        if role == "developer":
            if not content:
                raise ValueError(f"DeepSeek-V4.1 developer message needs content: {message}")
            prompt += USER_TOKEN
        elif index > 0:
            prompt += SYSTEM_TOKEN
        prompt += content or ""
        if message.get("tools"):
            prompt += "\n\n" + render_tools(message["tools"])
        if message.get("response_format"):
            prompt += "\n\n" + RESPONSE_FORMAT_TEMPLATE.format(schema=_to_json(message["response_format"]))
    elif role == "user":
        blocks = message.get("content_blocks")
        prompt += USER_TOKEN + (_render_user_blocks(blocks) if blocks else content or "")
    elif role == "latest_reminder":
        prompt += LATEST_REMINDER_TOKEN + (content or "")
    elif role == "assistant":
        reasoning = ""
        previous_has_task = index > 0 and messages[index - 1].get("task") is not None
        if thinking and not previous_has_task and (not drop_thinking or index > last_user):
            reasoning = (message.get("reasoning_content") or "") + THINK_END_TOKEN
        tool_calls = _render_tool_calls(message["tool_calls"]) if message.get("tool_calls") else ""
        prompt += reasoning + (content or "") + tool_calls + EOS_TOKEN
    else:
        raise ValueError(f"DeepSeek-V4.1 encoding got an unsupported role: {role}")

    is_last = index == len(messages) - 1
    if is_last and not add_generation_prompt:
        return prompt
    if not is_last and messages[index + 1].get("role") not in ("assistant", "latest_reminder"):
        return prompt

    task = message.get("task")
    if task is not None:
        if task not in TASK_TOKENS:
            raise ValueError(f"DeepSeek-V4.1 encoding got an unsupported task: {task}")
        if task == "action":
            prompt += ASSISTANT_TOKEN + (THINK_START_TOKEN if thinking else THINK_END_TOKEN)
        prompt += TASK_TOKENS[task]
    elif role in ("user", "developer") or (role == "system" and index > 0) or (is_last and role == "assistant"):
        opens_thinking = thinking and (not drop_thinking or index >= last_user)
        prompt += ASSISTANT_TOKEN + (THINK_START_TOKEN if opens_thinking else THINK_END_TOKEN)
    return prompt


def _collect_image_order(message: dict[str, Any], image_order: list[int]) -> None:
    """Append the image indices of ``message`` in the order its placeholders are rendered."""
    if message.get("role") == "user" and message.get("content_blocks"):
        for block in message["content_blocks"]:
            if block.get("type") in ("text", "tool_result"):
                image_order.extend(block.get(_IMAGE_INDICES, []))
    else:
        image_order.extend(message.get(_IMAGE_INDICES, []))


def encode_messages(
    messages: list[dict[str, Any]],
    *,
    thinking: bool,
    context: Optional[list[dict[str, Any]]] = None,
    drop_thinking: bool = True,
    reasoning_effort: str | int | None = None,
    add_generation_prompt: bool = True,
    image_order: Optional[list[int]] = None,
) -> str:
    """Encode text messages into a DeepSeek-V4.1 prompt.

    Args:
        messages: Conversation in OpenAI format with string contents. Tools are attached to a
            message (``message["tools"]``), as :meth:`DeepSeekV41ContinuousTokenBuilder._normalize`
            does for request-level tools.
        thinking: Thinking mode (the generation prompt opens ``<think>``); False is chat mode.
        context: Messages already encoded. Only ``messages`` are rendered, as they would appear
            in a single-pass render of ``context + messages``; BOS is emitted only without context.
        drop_thinking: Drop reasoning from assistant turns before the last user turn. Disabled
            when any message carries tools.
        reasoning_effort: Int budget in [1, 100] or ``"low"``/``"high"``/``"xhigh"``/``"max"``;
            None is ``"high"``. Rendered only in thinking mode, at the start of the conversation.
        add_generation_prompt: Whether to open an assistant turn after the last message.
        image_order: If given, receives the ``_image_indices`` of the rendered messages in the order
            their placeholders appear, as vLLM's ``image_order``. Sorting tool results can reorder
            images, and dropped messages drop theirs.

    Returns:
        The encoded prompt.
    """
    context = _sort_tool_results(_merge_tool_messages(context or []))
    messages = _sort_tool_results(context + _merge_tool_messages(messages))[len(context) :]
    full_messages = context + messages

    drop = drop_thinking and not any(message.get("tools") for message in full_messages)
    if thinking and drop:
        full_messages = _drop_thinking_messages(full_messages)
        context_len = len(_drop_thinking_messages(context))
    else:
        context_len = len(context)

    prompt = "" if context else BOS_TOKEN
    for index in range(context_len, len(full_messages)):
        if image_order is not None:
            _collect_image_order(full_messages[index], image_order)
        prompt += _render_message(
            index,
            full_messages,
            thinking=thinking,
            drop_thinking=drop,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=add_generation_prompt,
        )
    return prompt


class DeepSeekV41ContinuousTokenBuilder(DeepSeekV4ContinuousTokenBuilder):
    """DeepSeek-V4.1 turn boundary handling, rendered by :func:`encode_messages`.

    ``chat_template_kwargs`` are read as vLLM's DeepSeek-V4.1 tokenizer reads them: thinking is
    on unless ``thinking``/``enable_thinking`` says otherwise, ``reasoning_effort`` defaults to
    ``"high"`` and ``"none"`` turns thinking off, and ``drop_thinking`` defaults to True.

    Appended messages are encoded with the previous messages as context, so the effort prefix and
    the tool preamble stay in the committed prompt. The EOS insertion after an assistant turn that
    stopped without it, and the guard against ``drop_thinking`` rewriting committed turns, are the
    V4 builder's.
    """

    def __init__(self, tokenizer: Any, **kwargs: Any):
        super().__init__(tokenizer, **kwargs)
        template_kwargs = self.chat_template_kwargs
        if "thinking" in template_kwargs or "enable_thinking" in template_kwargs:
            thinking = bool(template_kwargs.get("thinking") or template_kwargs.get("enable_thinking"))
        else:
            thinking = True
        effort = template_kwargs.get("reasoning_effort")
        if effort == "none":
            thinking, effort = False, None
        # Validate once at construction rather than on the first rollout.
        _render_reasoning_effort(0, True, effort)
        self._enable_thinking = thinking
        self._reasoning_effort = effort

    def build_initial_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
        mm_inputs_out: dict[str, Any] | None = None,
    ) -> list[int]:
        del images, videos, audios, mm_inputs_out
        return self._render_tokens(messages, add_generation_prompt=True, tools=tools)

    def tokenize_context_incremental_messages(
        self,
        previous_messages: list[dict[str, Any]],
        updated_messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        self._assert_append_only(previous_messages, updated_messages)
        appended_messages = updated_messages[len(previous_messages) :]
        if not appended_messages:
            return []
        if appended_messages[-1].get("role") == "assistant":
            raise ValueError("Continuous Token context incremental messages cannot end with assistant")
        if not previous_messages:
            return self._encode_tokens(appended_messages, tools=tools)
        user_run = ("user", "tool")
        if previous_messages[-1].get("role") in user_run and appended_messages[0].get("role") in user_run:
            # A single-pass render folds both into one user turn whose generation prompt is
            # already committed, so the append cannot be expressed as a suffix.
            raise ValueError("DeepSeek-V4.1 Continuous Token cannot append user/tool messages to a user turn")
        self._assert_prefix_is_stable(previous_messages, tools=tools)
        return self._encode_tokens(appended_messages, context=previous_messages, tools=tools)

    def _render_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        return self._encode_tokens(messages, tools=tools, add_generation_prompt=add_generation_prompt)

    def _encode_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        context: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        text = self._encode_text(messages, context=context, tools=tools, add_generation_prompt=add_generation_prompt)
        return normalize_token_ids(self.tokenizer.encode(text, add_special_tokens=False))

    def _encode_text(
        self,
        messages: list[dict[str, Any]],
        *,
        context: list[dict[str, Any]] | None,
        tools: list[dict[str, Any]] | None,
        add_generation_prompt: bool,
        image_order: list[int] | None = None,
    ) -> str:
        """Render ``messages``; with ``context``, as the suffix of ``context + messages``.

        Request-level ``tools`` go into the first system message of the full conversation, which
        is in ``context`` when there is one.
        """
        return encode_messages(
            self._normalize(messages, tools=tools if context is None else None),
            thinking=self._enable_thinking,
            context=None if context is None else self._normalize(context, tools=tools),
            drop_thinking=self._drop_thinking,
            reasoning_effort=self._reasoning_effort,
            add_generation_prompt=add_generation_prompt,
            image_order=image_order,
        )

    # Whether ``_normalize`` turns image parts into placeholders instead of rejecting them.
    _ACCEPTS_IMAGES = False

    @classmethod
    def _normalize(
        cls, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        """Copy ``messages`` with text contents, ``reasoning`` read as ``reasoning_content``, and
        ``tools`` attached to the first system message (one is prepended when there is none).

        As in vLLM, the first system message may come mid-conversation. A Continuous Token append
        keeps the tool preamble where the committed prompt has it, so when the first system message
        arrives in an append, the merged stream differs from a single-pass render of the whole
        conversation, which would move the preamble into that message.

        When the builder accepts images, each image part becomes ``<｜deepseek_image｜>`` and its index
        among the image parts of ``messages`` goes to the message's ``_image_indices``, as in vLLM.
        Text that already contains the placeholder is rejected.
        """
        normalized = []
        image_index = 0
        for message in messages:
            # Image parts are replaced below, so the (possibly decoded) images are not copied.
            message = {key: copy.deepcopy(value) for key, value in message.items() if key != "content"} | {
                "content": message.get("content")
            }
            if message.get("role") not in _ROLES:
                raise ValueError(f"DeepSeek-V4.1 encoding got an unsupported role: {message.get('role')}")
            if "reasoning" in message:
                message["reasoning_content"] = message["reasoning"]
            _reject_image_placeholder(message.get("reasoning_content"))
            content = message["content"]
            if isinstance(content, list):
                parts, unsupported, image_indices = [], [], []
                for part in content:
                    part_type = part.get("type")
                    if part_type in _TEXT_PART_TYPES:
                        _reject_image_placeholder(part.get("text"))
                        parts.append(part.get("text", ""))
                    elif cls._ACCEPTS_IMAGES and part_type in _IMAGE_PART_TYPES:
                        parts.append(IMAGE_PLACEHOLDER)
                        image_indices.append(image_index)
                        image_index += 1
                    else:
                        unsupported.append(part_type)
                if unsupported:
                    supported = "text and image content" if cls._ACCEPTS_IMAGES else "text content only"
                    raise ValueError(f"DeepSeek-V4.1 Continuous Token supports {supported}; got {unsupported}")
                message["content"] = "\n\n".join(parts)
                if image_indices:
                    message[_IMAGE_INDICES] = image_indices
            else:
                _reject_image_placeholder(content)
            normalized.append(message)
        if tools:
            system = next((message for message in normalized if message["role"] == "system"), None)
            if system is None:
                system = {"role": "system", "content": ""}
                normalized.insert(0, system)
            system["tools"] = tools
        return normalized


def _reject_image_placeholder(text: Any) -> None:
    if isinstance(text, str) and IMAGE_PLACEHOLDER in text:
        raise ValueError(
            f"DeepSeek-V4.1 message text contains the image token {IMAGE_PLACEHOLDER!r}; "
            "pass images as image content parts"
        )


class DeepSeekV41ExpandedVLContinuousTokenBuilder(VLContinuousTokenMixin, DeepSeekV41ContinuousTokenBuilder):
    """DeepSeek-V4.1 with images: each image part expands to its full span of image tokens.

    The prompt is rendered by :func:`encode_messages` with one ``<｜deepseek_image｜>`` per image,
    as vLLM's DeepSeek-V4.1 tokenizer does, and each placeholder is then repeated to the span
    length vLLM's processor gives that image
    (:meth:`~verl.utils.tokenizer.deepseek_v41_vision.DeepSeekV41ImageProcessor.num_tokens`).
    Rollout servers collapse each span back to one placeholder before the request
    (:func:`verl.workers.rollout.utils.dedup_image_tokens`), and vLLM expands it again.

    Images are matched to image parts in message and block order: the ``images`` given to
    :meth:`build_initial_tokens`, or else the images bound to the parts (``"image"``, or an
    ``image_url`` that :func:`~verl.utils.tokenizer.deepseek_v41_vision.load_image` can open).
    The rollout backend receives images in that order, so a render that would move or drop an
    image is rejected: tool results that carry images and are sorted out of their call order,
    and developer messages with images that ``drop_thinking`` drops.

    Upstream verl-project/verl#9104 (open as of 2026-12-11) adds a compact-placeholder alternative,
    ``verl.utils.tokenizer.deepseek.DeepSeekV41VLContinuousTokenBuilder`` with
    ``deepseek_v41_vl.DeepSeekV41VLProcessor``, which keeps one placeholder per image and expands
    spans in its own agent loop. The names here differ so both can coexist; the
    ``DEEPSEEKV41_VL`` entry in ``continuous_token_wiring`` selects one.
    """

    _ACCEPTS_IMAGES = True

    def __init__(self, tokenizer: Any, processor: Any, **kwargs: Any):
        super().__init__(tokenizer, processor, **kwargs)
        if self.mm_processor_kwargs:
            raise ValueError(
                "DeepSeek-V4.1 image sizing comes from the checkpoint's vision_config; "
                f"mm_processor_kwargs are not supported, got {sorted(self.mm_processor_kwargs)}"
            )
        self.image_token_id = processor.image_token_id
        encoded = normalize_token_ids(tokenizer.encode(IMAGE_PLACEHOLDER, add_special_tokens=False))
        if encoded != [self.image_token_id]:
            raise ValueError(
                f"DeepSeek-V4.1 tokenizer encodes {IMAGE_PLACEHOLDER!r} as {encoded}, "
                f"expected the single image token id {self.image_token_id}"
            )

    def render_tokens_with_mm(
        self,
        messages: list[dict[str, Any]],
        images: list[Any] | None,
        *,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
        add_generation_prompt: bool = True,
        tools: list[dict[str, Any]] | None = None,
        mm_inputs_out: dict[str, Any] | None = None,
    ) -> list[int]:
        if videos or audios:
            raise ValueError("DeepSeek-V4.1 Continuous Token supports image inputs only")
        if images is None:
            images = self._extract_images_from_messages(messages)
        token_ids = self._encode_tokens(
            messages, tools=tools, add_generation_prompt=add_generation_prompt, images=images
        )
        if mm_inputs_out is not None and images:
            mm_inputs_out.update(self.processor(images=images))
        return token_ids

    def _encode_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        context: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        images: list[Any] | None = None,
    ) -> list[int]:
        if images is None:
            images = self._extract_images_from_messages(messages)
        image_order: list[int] = []
        text = self._encode_text(
            messages,
            context=context,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            image_order=image_order,
        )
        token_ids = normalize_token_ids(self.tokenizer.encode(text, add_special_tokens=False))
        return self._expand_image_tokens(token_ids, images, image_order)

    def _expand_image_tokens(self, token_ids: list[int], images: list[Any], image_order: list[int]) -> list[int]:
        if image_order != list(range(len(images))):
            raise ValueError(
                f"DeepSeek-V4.1 rendered image parts in order {image_order}, but {len(images)} images were "
                "given in message order; images in reordered tool results or dropped messages are not supported"
            )
        placeholder_count = token_ids.count(self.image_token_id)
        if placeholder_count != len(images):
            raise ValueError(
                f"DeepSeek-V4.1 prompt has {placeholder_count} image tokens for {len(images)} images; "
                f"message text must not contain {IMAGE_PLACEHOLDER!r}"
            )
        if not images:
            return token_ids
        spans = iter([self.processor.image_processor.num_tokens(image) for image in images])
        expanded: list[int] = []
        for token_id in token_ids:
            if token_id == self.image_token_id:
                expanded.extend([token_id] * next(spans))
            else:
                expanded.append(token_id)
        return expanded
