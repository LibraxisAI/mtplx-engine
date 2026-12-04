"""Translate Responses inputs to the shared MTPLX generation request."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from mtplx.reasoning_effort import normalize_reasoning_effort

from .schema import ResponsesRequest


@dataclass(frozen=True)
class ResponsesProtocolError(ValueError):
    """A caller-visible incompatibility with the supported local subset."""

    message: str
    param: str | None = None
    code: str = "unsupported_parameter"

    def __str__(self) -> str:
        return self.message

    def payload(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": "invalid_request_error",
                "param": self.param,
                "code": self.code,
            },
        }


@dataclass(frozen=True)
class NamespaceFunction:
    """Original Responses identity for a flattened chat function name."""

    namespace: str
    name: str


@dataclass
class ToolConversion:
    chat_tools: list[dict[str, Any]] | None
    top_level_tool_names: set[str] = field(default_factory=set)
    custom_tool_names: set[str] = field(default_factory=set)
    namespace_functions: dict[str, NamespaceFunction] = field(default_factory=dict)
    namespace_flat_names: dict[tuple[str, str], str] = field(default_factory=dict)
    hosted_tool_types: list[str] = field(default_factory=list)


@dataclass
class ResponsesConversion:
    """Protocol-neutral chat request plus the reversible output contract."""

    chat: dict[str, Any]
    materialized_messages: list[dict[str, Any]]
    custom_tool_names: set[str]
    namespace_functions: dict[str, NamespaceFunction]


def unsupported(message: str, *, param: str | None = None) -> ResponsesProtocolError:
    return ResponsesProtocolError(message, param=param)


def _text(value: Any, *, field_name: str) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if not isinstance(value, list):
        raise unsupported(f"{field_name} must be text or a list of text parts")
    chunks: list[str] = []
    for index, part in enumerate(value):
        if not isinstance(part, Mapping):
            raise unsupported(f"{field_name}[{index}] must be a text part")
        part_type = str(part.get("type") or "").strip().lower()
        if part_type not in {"input_text", "output_text", "text"}:
            raise unsupported(
                f"{field_name}[{index}].type={part_type or '<missing>'!r} is not "
                "supported; only text content is supported",
                param=f"{field_name}[{index}]",
            )
        text = part.get("text")
        if not isinstance(text, str):
            raise unsupported(f"{field_name}[{index}].text must be a string")
        chunks.append(text)
    return "".join(chunks)


def _content_to_chat(value: Any, *, field_name: str) -> str | list[dict[str, Any]]:
    """Preserve text-only bytes; translate structured images for the vision path.

    Fetching/decoding remains in the existing chat runtime, with its existing
    limits and policy. File IDs require a separate file service.
    """
    if not isinstance(value, list):
        return _text(value, field_name=field_name)
    parts: list[dict[str, Any]] = []
    text_run: list[str] = []
    saw_image = False

    def flush_text() -> None:
        if text_run:
            parts.append({"type": "text", "text": "".join(text_run)})
            text_run.clear()

    for index, part in enumerate(value):
        name = f"{field_name}[{index}]"
        if not isinstance(part, Mapping):
            raise unsupported(f"{name} must be a text or input_image part")
        part_type = str(part.get("type") or "").strip().lower()
        if part_type != "input_image":
            # Use the original strict text parser, including its errors.
            if part_type in {"input_file", "file"}:
                raise unsupported(f"{name} file inputs are not supported", param=name)
            text_run.append(_text([part], field_name=name))
            continue
        unknown = set(part) - {"type", "image_url", "detail", "file_id"}
        if unknown:
            raise unsupported(f"{name} input_image has unsupported key(s): "
                              + ", ".join(sorted(unknown)))
        if part.get("file_id") is not None:
            raise unsupported(
                f"{name}.file_id is not supported; use image_url",
                param=f"{name}.file_id",
            )
        url = part.get("image_url")
        if not isinstance(url, str) or not url or any(c.isspace() for c in url):
            raise unsupported(f"{name}.image_url must be a non-empty URL string without whitespace")
        if url.startswith("data:"):
            header, separator, payload = url.partition(",")
            if (not separator or not re.fullmatch(r"data:image/[A-Za-z0-9.+-]+;base64", header)
                    or not payload):
                raise unsupported(f"{name}.image_url must be a base64 image data URL")
            try:
                base64.b64decode(payload, validate=True)
            except (ValueError, binascii.Error):
                raise unsupported(f"{name}.image_url has invalid base64 image data") from None
        else:
            try:
                parsed = urlsplit(url)
                valid = url.startswith(("http://", "https://")) and bool(parsed.hostname)
                _ = parsed.port  # Validate numeric port/range even when unused.
                valid = valid and parsed.username is None and parsed.password is None
            except ValueError:
                valid = False
            if not valid:
                raise unsupported(f"{name}.image_url must be an http(s) URL or base64 image data URL")
        detail = part.get("detail")
        if detail is not None and (
            not isinstance(detail, str) or detail not in {"auto", "low", "high", "original"}
        ):
            raise unsupported(f"{name}.detail must be auto, low, high, or original")
        image_url: dict[str, Any] = {"url": url}
        if detail is not None:
            image_url["detail"] = detail
        flush_text()
        parts.append({"type": "image_url", "image_url": image_url})
        saw_image = True
    if not saw_image:
        return "".join(text_run)
    flush_text()
    return parts


def _arguments(value: Any, *, field_name: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    raise unsupported(f"{field_name} must be a JSON string or object")


def _function_chat_tool(
    tool: Mapping[str, Any],
    *,
    field_name: str,
    chat_name: str | None = None,
) -> dict[str, Any]:
    unknown = sorted(
        set(tool)
        - {
            "type",
            "name",
            "description",
            "parameters",
            "strict",
            "defer_loading",
        }
    )
    if unknown:
        raise unsupported(
            f"{field_name} function tool has unsupported key(s): " + ", ".join(unknown)
        )
    if tool.get("defer_loading"):
        raise unsupported(
            f"{field_name}.defer_loading=true requires hosted tool_search"
        )
    name = str(tool.get("name") or "").strip()
    if not name:
        raise unsupported(f"{field_name}.name is required")
    parameters = tool.get("parameters", {"type": "object", "properties": {}})
    if not isinstance(parameters, Mapping):
        raise unsupported(f"{field_name}.parameters must be an object")
    function: dict[str, Any] = {
        "name": chat_name or name,
        "parameters": dict(parameters),
    }
    if isinstance(tool.get("description"), str):
        function["description"] = tool["description"]
    if "strict" in tool:
        if not isinstance(tool["strict"], bool):
            raise unsupported(f"{field_name}.strict must be boolean")
        function["strict"] = tool["strict"]
    return {"type": "function", "function": function}


def _custom_chat_tool(
    tool: Mapping[str, Any], *, field_name: str, chat_name: str | None = None
) -> dict[str, Any]:
    unknown = sorted(set(tool) - {"type", "name", "description", "format"})
    if unknown:
        raise unsupported(
            f"{field_name} custom tool has unsupported key(s): " + ", ".join(unknown)
        )
    name = str(tool.get("name") or "").strip()
    if not name:
        raise unsupported(f"{field_name}.name is required")
    custom_format = tool.get("format")
    if custom_format is not None and custom_format != {"type": "text"}:
        raise unsupported(f"{field_name}.format supports only freeform text")
    description = str(tool.get("description") or "").strip()
    return {
        "type": "function",
        "function": {
            "name": chat_name or name,
            "description": (description + "\n\n" if description else "")
            + "Return the custom tool's freeform input in the input string.",
            "parameters": {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
                "additionalProperties": False,
            },
        },
    }


_NAME_PART_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _name_part(value: str) -> str:
    return _NAME_PART_RE.sub("_", value).strip("_") or "tool"


def _namespace_chat_name(namespace: str, name: str, used: set[str]) -> str:
    digest = hashlib.sha256(f"{namespace}\0{name}".encode()).hexdigest()[:12]
    base = f"ns_{_name_part(namespace)[:18]}_{_name_part(name)[:18]}_{digest}"
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base[:60]}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def convert_tools(tools: list[dict[str, Any]] | None) -> ToolConversion:
    """Convert client tools without rejecting hosted entries yet.

    Keeping hosted-tool detection in the result makes the contract testable:
    all function and namespace definitions are validated/flattened before the
    caller rejects the hosted capability that MTPLX cannot execute.
    """

    if tools is None:
        return ToolConversion(chat_tools=None)
    converted: list[dict[str, Any]] = []
    custom_names: set[str] = set()
    namespace_functions: dict[str, NamespaceFunction] = {}
    namespace_flat_names: dict[tuple[str, str], str] = {}
    hosted: list[str] = []
    declared_top_level: dict[str, tuple[int, str]] = {}
    for index, tool in enumerate(tools):
        if not isinstance(tool, Mapping):
            continue
        tool_type = str(tool.get("type") or "").strip().lower()
        if tool_type not in {"function", "custom", "namespace"}:
            continue
        name = str(tool.get("name") or "").strip()
        if not name:
            continue
        previous = declared_top_level.get(name)
        if previous is not None:
            previous_index, previous_type = previous
            raise unsupported(
                f"tools[{index}].name={name!r} duplicates "
                f"tools[{previous_index}].name ({tool_type} vs {previous_type}); "
                "top-level tool names must be unique across function, custom, "
                "and namespace tools"
            )
        declared_top_level[name] = (index, tool_type)
    used_names = set(declared_top_level)
    top_level_names = {
        name
        for name, (_index, tool_type) in declared_top_level.items()
        if tool_type in {"function", "custom"}
    }
    for index, tool in enumerate(tools):
        field_name = f"tools[{index}]"
        if not isinstance(tool, Mapping):
            raise unsupported(f"{field_name} must be an object")
        tool_type = str(tool.get("type") or "").strip().lower()
        if tool_type == "function":
            converted.append(_function_chat_tool(tool, field_name=field_name))
            continue
        if tool_type == "custom":
            converted.append(_custom_chat_tool(tool, field_name=field_name))
            custom_names.add(str(tool.get("name") or "").strip())
            continue
        if tool_type == "namespace":
            unknown = sorted(set(tool) - {"type", "name", "description", "tools"})
            if unknown:
                raise unsupported(
                    f"{field_name} namespace has unsupported key(s): "
                    + ", ".join(unknown)
                )
            namespace = str(tool.get("name") or "").strip()
            if not namespace:
                raise unsupported(f"{field_name}.name is required")
            if not isinstance(tool.get("description"), str):
                raise unsupported(
                    f"{field_name}.description is required for namespace tools"
                )
            nested_tools = tool.get("tools")
            if not isinstance(nested_tools, list) or not nested_tools:
                raise unsupported(f"{field_name}.tools must be a non-empty list")
            for nested_index, nested in enumerate(nested_tools):
                nested_field = f"{field_name}.tools[{nested_index}]"
                if not isinstance(nested, Mapping):
                    raise unsupported(f"{nested_field} must be an object")
                nested_type = str(nested.get("type") or "").strip().lower()
                if nested_type not in {"function", "custom"}:
                    raise unsupported(
                        f"{nested_field}.type={nested_type or '<missing>'!r} is not "
                        "supported; namespace entries must be client-executed "
                        "function or custom tools"
                    )
                nested_name = str(nested.get("name") or "").strip()
                if not nested_name:
                    raise unsupported(f"{nested_field}.name is required")
                pair = (namespace, nested_name)
                if pair in namespace_flat_names:
                    raise unsupported(
                        f"{field_name} repeats namespace function {namespace}.{nested_name}"
                    )
                flat_name = _namespace_chat_name(namespace, nested_name, used_names)
                if nested_type == "custom":
                    # A freeform tool in a namespace (the Codex desktop app's
                    # functions namespace has one): called back as a
                    # custom_tool_call carrying its namespace.
                    converted.append(
                        _custom_chat_tool(
                            nested, field_name=nested_field, chat_name=flat_name
                        )
                    )
                    custom_names.add(flat_name)
                else:
                    converted.append(
                        _function_chat_tool(
                            nested, field_name=nested_field, chat_name=flat_name
                        )
                    )
                identity = NamespaceFunction(namespace=namespace, name=nested_name)
                namespace_functions[flat_name] = identity
                namespace_flat_names[pair] = flat_name
            continue
        if not tool_type:
            raise unsupported(f"{field_name}.type is required")
        hosted.append(tool_type)
    return ToolConversion(
        chat_tools=converted,
        top_level_tool_names=top_level_names,
        custom_tool_names=custom_names,
        namespace_functions=namespace_functions,
        namespace_flat_names=namespace_flat_names,
        hosted_tool_types=sorted(set(hosted)),
    )


def _input_to_chat_messages(
    input_value: Any,
    *,
    namespace_flat_names: Mapping[tuple[str, str], str],
    prior_call_ids: set[str],
) -> list[dict[str, Any]]:
    if input_value is None or input_value == "" or input_value == []:
        raise ResponsesProtocolError(
            "input must not be empty",
            param="input",
            code="invalid_value",
        )
    if isinstance(input_value, str):
        return [{"role": "user", "content": input_value}]
    if not isinstance(input_value, list):
        raise ResponsesProtocolError(
            "input must be a non-empty text string or item list",
            param="input",
            code="invalid_type",
        )

    if all(
        isinstance(item, Mapping)
        and item.get("type") in ("input_text", "input_image", "text")
        for item in input_value
    ):
        return [{"role": "user", "content": _content_to_chat(input_value, field_name="input")}]

    messages: list[dict[str, Any]] = []
    seen_function_calls = prior_call_ids.copy()
    pending_reasoning: list[str] = []

    def attach_reasoning(assistant: dict[str, Any] | None = None) -> None:
        if not pending_reasoning:
            return
        if assistant is None:
            if messages and messages[-1]["role"] == "assistant":
                assistant = messages[-1]
            else:
                assistant = {"role": "assistant", "content": ""}
                messages.append(assistant)
        assistant["reasoning_content"] = (
            assistant.get("reasoning_content", "") + "".join(pending_reasoning)
        )
        pending_reasoning.clear()

    for index, item in enumerate(input_value):
        if not isinstance(item, Mapping):
            raise unsupported(f"input[{index}] must be an object")
        item_type = str(item.get("type") or "message").strip().lower()
        if item_type == "additional_tools":
            # Declared with the request's tools (see _additional_tools).
            continue
        if item_type == "reasoning":
            # Clients can replay the reasoning item returned by this server
            # with the text and calls of the same turn. Family policy still
            # controls whether the model sees the resulting reasoning_content.
            if item.get("encrypted_content") is not None:
                param = f"input[{index}].encrypted_content"
                raise unsupported(f"{param} is not supported", param=param)
            content = item.get("content")
            if content is None:
                continue
            param = f"input[{index}].content"
            if not isinstance(content, list) or not all(
                isinstance(part, Mapping)
                and part.get("type") == "reasoning_text"
                and isinstance(part.get("text"), str)
                for part in content
            ):
                raise unsupported(f"{param} must contain reasoning_text parts", param=param)
            pending_reasoning.extend(part["text"] for part in content if part["text"])
            continue
        if item_type in {"function_call", "custom_tool_call"}:
            call_id = str(item.get("call_id") or "").strip()
            name = str(item.get("name") or "").strip()
            if not call_id or not name:
                raise unsupported(
                    f"input[{index}] {item_type} requires call_id and name"
                )
            namespace = str(item.get("namespace") or "").strip()
            chat_name = name
            if namespace:
                chat_name = namespace_flat_names.get((namespace, name), "")
                if not chat_name:
                    raise unsupported(
                        f"input[{index}] references undeclared namespace function "
                        f"{namespace}.{name}"
                    )
            arguments = (
                json.dumps(
                    {
                        "input": _text(
                            item.get("input"), field_name=f"input[{index}].input"
                        )
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                if item_type == "custom_tool_call"
                else _arguments(
                    item.get("arguments", ""),
                    field_name=f"input[{index}].arguments",
                )
            )
            tool_call = {
                "id": call_id,
                "type": "function",
                "function": {"name": chat_name, "arguments": arguments},
            }
            if messages and messages[-1]["role"] == "assistant":
                # One response is one assistant turn: a message item (Codex's
                # preamble, or the text MTPLX itself returned with its tool
                # calls) followed by its calls is that turn's content and
                # calls, as output_from_chat wrote them. Rendered as two
                # assistant turns, every tool call in the history reads as
                # "announce, end the turn", and the model copies it: Codex
                # agents stopped after 10 to 25 tool calls (#603).
                messages[-1].setdefault("tool_calls", []).append(tool_call)
            else:
                messages.append(
                    {"role": "assistant", "content": "", "tool_calls": [tool_call]}
                )
            attach_reasoning(messages[-1])
            seen_function_calls.add(call_id)
            continue
        if item_type in {"function_call_output", "custom_tool_call_output"}:
            attach_reasoning()
            call_id = str(item.get("call_id") or "").strip()
            if not call_id:
                raise unsupported(f"input[{index}] {item_type} requires call_id")
            if call_id not in seen_function_calls:
                raise unsupported(
                    "function_call_output continuation requires the matching "
                    "function_call earlier in this request or in the stored lineage",
                    param=f"input[{index}].call_id",
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _content_to_chat(
                        item.get("output"), field_name=f"input[{index}].output"
                    ),
                }
            )
            continue
        if item_type != "message":
            raise unsupported(f"input[{index}].type={item_type!r} is not supported")
        role = str(item.get("role") or "user").strip().lower()
        if role == "developer":
            role = "system"
        if role not in {"system", "user", "assistant"}:
            raise unsupported(f"input[{index}].role={role!r} is not supported")
        message = {
            "role": role,
            "content": (_content_to_chat if role == "user" else _text)(
                item.get("content"), field_name=f"input[{index}].content"
            ),
        }
        attach_reasoning(message if role == "assistant" else None)
        messages.append(message)
    attach_reasoning()
    if not messages:
        raise unsupported("input must contain at least one supported item")
    return messages


def _additional_tools(input_value: Any) -> list[dict[str, Any]]:
    """Tools an ``additional_tools`` input item adds during a thread.

    A client that keeps its prompt prefix stable adds tools with a developer
    item instead of changing ``tools`` and replays that item in its place on
    every later request (the Codex desktop app does). The chat template lists
    every tool up front, so these join the request's tools, in item order:
    each request of the thread declares the same list and its prefix stays
    reusable.
    """

    if not isinstance(input_value, list):
        return []
    tools: list[dict[str, Any]] = []
    for index, item in enumerate(input_value):
        if not isinstance(item, Mapping):
            continue
        if str(item.get("type") or "").strip().lower() != "additional_tools":
            continue
        role = str(item.get("role") or "developer").strip().lower()
        if role not in {"developer", "system"}:
            raise unsupported(
                f"input[{index}] additional_tools must have the developer role"
            )
        declared = item.get("tools")
        if not isinstance(declared, list) or not all(
            isinstance(tool, Mapping) for tool in declared
        ):
            raise unsupported(f"input[{index}].tools must be a list of tool objects")
        tools.extend(dict(tool) for tool in declared)
    return tools


def _tool_choice_to_chat(tool_choice: Any, tools: ToolConversion) -> Any:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        if tool_choice not in {"auto", "none", "required"}:
            raise unsupported(
                "tool_choice must be auto, none, required, or a function selector"
            )
        return tool_choice
    if not isinstance(tool_choice, Mapping):
        raise unsupported("tool_choice must be a string or function selector")
    unknown = sorted(set(tool_choice) - {"type", "name"})
    if unknown:
        if "namespace" in unknown:
            raise unsupported(
                "tool_choice cannot qualify a namespace function: the current "
                "Responses function-selector schema has only type and name; use "
                "auto or required for namespace tools"
            )
        raise unsupported(
            "tool_choice function selector has unsupported key(s): "
            + ", ".join(unknown)
        )
    choice_type = str(tool_choice.get("type") or "").strip().lower()
    if choice_type not in {"function", "custom"}:
        raise unsupported(
            f"tool_choice.type={choice_type or '<missing>'!r} is not supported",
            param="tool_choice.type",
        )
    name = str(tool_choice.get("name") or "").strip()
    if not name:
        raise unsupported("tool_choice function selector requires name")
    nested_matches = {
        identity.namespace
        for identity in tools.namespace_functions.values()
        if identity.name == name
    }
    if name not in tools.top_level_tool_names and nested_matches:
        raise unsupported(
            "tool_choice cannot explicitly select namespace function "
            f"{name!r}: the current Responses selector has no namespace field; "
            "use auto or required"
        )
    return {"type": "function", "function": {"name": name}}


def _text_format_to_chat(text: Any) -> tuple[Any, str | None]:
    if text is None:
        return None, None
    if not isinstance(text, Mapping):
        raise unsupported("text must be an object")
    unknown = sorted(set(text) - {"format", "verbosity"})
    if unknown:
        raise unsupported("text has unsupported key(s): " + ", ".join(unknown))
    verbosity = text.get("verbosity")
    if verbosity is not None and verbosity not in ("low", "medium", "high"):
        raise unsupported("text.verbosity must be low, medium, or high", param="text.verbosity")
    response_format = text.get("format")
    if response_format is None:
        return None, verbosity
    if not isinstance(response_format, Mapping):
        raise unsupported("text.format must be an object")
    format_type = str(response_format.get("type") or "").strip().lower()
    if format_type == "text":
        return {"type": "text"}, verbosity
    if format_type == "json_object":
        return {"type": "json_object"}, verbosity
    if format_type != "json_schema":
        raise unsupported(
            f"text.format.type={format_type or '<missing>'!r} is not supported"
        )
    schema = response_format.get("schema")
    if not isinstance(schema, Mapping):
        raise unsupported("text.format json_schema requires schema", param="text.format")
    wrapper: dict[str, Any] = {"schema": dict(schema)}
    for key in ("name", "description", "strict"):
        if key in response_format:
            wrapper[key] = response_format[key]
    return {"type": "json_schema", "json_schema": wrapper}, verbosity


# Codex (CLI and desktop app, from October 2026) sends this in both reasoning
# and stream_options to choose how reasoning summaries are delivered. MTPLX
# writes no reasoning summary item (see _reasoning_to_chat), so every delivery
# choice is met as sent. Refusing it answered every Codex turn with a 400 (#658).
_SUMMARY_DELIVERY_KEY = "reasoning_summary_delivery"


def _validate_summary_delivery(options: Mapping[str, Any], *, field_name: str) -> None:
    value = options.get(_SUMMARY_DELIVERY_KEY)
    if value is not None and not isinstance(value, str):
        param = f"{field_name}.{_SUMMARY_DELIVERY_KEY}"
        raise unsupported(f"{param} must be a string", param=param)


def _reasoning_to_chat(reasoning: Any) -> tuple[str | None, str | None]:
    if reasoning is None:
        return None, None
    if not isinstance(reasoning, Mapping):
        raise unsupported("reasoning must be an object")
    unknown = sorted(
        set(reasoning) - {"effort", "summary", "context", _SUMMARY_DELIVERY_KEY}
    )
    if unknown:
        raise unsupported("reasoning has unsupported key(s): " + ", ".join(unknown))
    _validate_summary_delivery(reasoning, field_name="reasoning")
    # MTPLX writes no separate reasoning summary item, so every summary style
    # (auto, concise, detailed, none) gets the same answer; refusing the ones
    # other than auto/none answered every turn of the Codex desktop app, which
    # asks for "detailed", with a 400. Which earlier turns' reasoning the model
    # sees ("context") is the loaded family's own preserve-thinking policy.
    for key in ("summary", "context"):
        value = reasoning.get(key)
        if value is not None and not isinstance(value, str):
            raise unsupported(f"reasoning.{key} must be a string", param=f"reasoning.{key}")
    raw_effort = reasoning.get("effort")
    if raw_effort is None:
        return None, None
    requested = raw_effort.strip().lower() if isinstance(raw_effort, str) else ""
    if requested in {"off", "none"}:
        return None, requested
    # Normalize at the protocol boundary, before the HTTP response opens.
    try:
        if not requested:
            raise ValueError("reasoning effort must be a non-empty string")
        effort = normalize_reasoning_effort(requested)
    except ValueError as exc:
        raise ResponsesProtocolError(
            f"unsupported reasoning effort {raw_effort!r}",
            param="reasoning.effort",
            code="invalid_value",
        ) from exc
    # RequestPolicy resolves this vocabulary against the loaded backend. Keep
    # only the client request here so observability cannot claim an effective
    # level before family policy has accepted, clamped, or rejected it.
    return effort, requested


def _validate_stream_options(stream_options: Any) -> None:
    if stream_options is None:
        return
    if not isinstance(stream_options, Mapping):
        raise unsupported("stream_options must be an object")
    unknown = sorted(
        set(stream_options)
        - {"include_usage", "include_obfuscation", _SUMMARY_DELIVERY_KEY}
    )
    if unknown:
        raise unsupported(
            "stream_options has unsupported key(s): " + ", ".join(unknown)
        )
    _validate_summary_delivery(stream_options, field_name="stream_options")
    for key in ("include_usage", "include_obfuscation"):
        if key in stream_options and not isinstance(stream_options[key], bool):
            raise unsupported(f"stream_options.{key} must be a boolean")
    if stream_options.get("include_obfuscation") is True:
        raise unsupported(
            "stream_options.include_obfuscation=true is not supported: "
            "MTPLX does not implement Responses stream padding"
        )


def response_fields(request: ResponsesRequest) -> dict[str, Any]:
    max_output_tokens = next(
        (
            value
            for value in (
                request.max_output_tokens,
                request.max_tokens,
                request.max_completion_tokens,
            )
            if value is not None
        ),
        None,
    )
    return {
        "instructions": request.instructions,
        "metadata": (
            {str(key): str(value) for key, value in request.metadata.items()}
            if request.metadata is not None
            else None
        ),
        "temperature": request.temperature,
        "tool_choice": request.tool_choice or "auto",
        "tools": list(request.tools or []),
        "parallel_tool_calls": (
            True if request.parallel_tool_calls is None else request.parallel_tool_calls
        ),
        "top_p": request.top_p,
        "background": False,
        "max_output_tokens": max_output_tokens,
        "previous_response_id": request.previous_response_id,
        "prompt_cache_key": request.prompt_cache_key,
        "reasoning": request.reasoning,
        "service_tier": request.service_tier,
        "text": request.text,
        "user": request.user,
    }


def translate_request(
    request: ResponsesRequest,
    *,
    previous_messages: Sequence[dict[str, Any]] = (),
) -> ResponsesConversion:
    extras = sorted((request.model_extra or {}).keys())
    if extras:
        raise unsupported("unsupported field(s): " + ", ".join(extras))
    if request.background:
        raise unsupported("background=true is not supported", param="background")
    unsupported_includes = sorted(
        set(request.include or []) - {"reasoning.encrypted_content"}
    )
    if unsupported_includes:
        raise unsupported(
            "include has unsupported value(s): " + ", ".join(unsupported_includes)
        )
    _validate_stream_options(request.stream_options)
    if request.prompt_cache_key is not None and not request.prompt_cache_key.strip():
        raise unsupported("prompt_cache_key must not be empty")
    if request.client_metadata is not None and not isinstance(
        request.client_metadata, Mapping
    ):
        raise unsupported("client_metadata must be an object")
    if request.service_tier not in {None, "auto", "default"}:
        raise unsupported(
            "service_tier is only supported as auto or default on this local server"
        )
    max_values = [
        value
        for value in (
            request.max_output_tokens,
            request.max_tokens,
            request.max_completion_tokens,
        )
        if value is not None
    ]
    if len(set(max_values)) > 1:
        raise unsupported(
            "max_output_tokens, max_tokens, and max_completion_tokens disagree"
        )

    added_tools = _additional_tools(request.input)
    tool_conversion = convert_tools(
        [*(request.tools or []), *added_tools]
        if added_tools
        else request.tools
    )
    prior_call_ids = {
        call["id"]
        for message in previous_messages
        for call in message.get("tool_calls") or []
        if call.get("id")
    }
    current_messages = _input_to_chat_messages(
        request.input,
        namespace_flat_names=tool_conversion.namespace_flat_names,
        prior_call_ids=prior_call_ids,
    )
    materialized_messages = [*previous_messages, *current_messages]
    messages = list(materialized_messages)
    if request.instructions is not None:
        if messages and messages[0]["role"] == "system":
            messages[0] = {
                **messages[0],
                "content": f"{request.instructions}\n\n{messages[0].get('content') or ''}",
            }
        else:
            messages.insert(0, {"role": "system", "content": request.instructions})
    response_format, verbosity = _text_format_to_chat(request.text)
    reasoning_effort, reasoning_requested = _reasoning_to_chat(request.reasoning)
    thinking_disabled = reasoning_requested in {"off", "none"}
    metadata = dict(request.metadata or {})
    for internal_key in (
        "responses_reasoning_effort_requested",
        "responses_reasoning_effort_effective",
        "responses_reasoning_effort_downgraded",
    ):
        metadata.pop(internal_key, None)
    if request.prompt_cache_key is not None:
        metadata.setdefault("session_id", request.prompt_cache_key)
    if request.client_metadata is not None:
        metadata["responses_client_metadata"] = dict(request.client_metadata)
    if request.include:
        metadata["responses_include"] = list(request.include)
    if request.service_tier is not None:
        metadata["responses_service_tier"] = request.service_tier
    if verbosity is not None:
        metadata["responses_text_verbosity"] = verbosity
    if request.reasoning and request.reasoning.get("summary") is not None:
        metadata["responses_reasoning_summary"] = request.reasoning["summary"]
    if request.reasoning and request.reasoning.get("context") is not None:
        metadata["responses_reasoning_context"] = request.reasoning["context"]
    if reasoning_requested is not None:
        metadata["responses_reasoning_effort_requested"] = reasoning_requested
    if request.stream_options:
        metadata["responses_stream_options"] = dict(request.stream_options)
    if thinking_disabled or any(
        value is not None
        for value in (
            request.temperature,
            request.top_p,
            request.top_k,
            request.presence_penalty,
            request.frequency_penalty,
            reasoning_effort,
        )
    ):
        metadata["allow_client_controls"] = True

    # Reject only after all client-executed tools and the real structured input
    # have been converted.  This distinguishes unavailable hosted execution
    # from a false claim that Codex's namespace schema is unsupported.
    if tool_conversion.hosted_tool_types:
        joined = ", ".join(tool_conversion.hosted_tool_types)
        first_hosted = next(
            index
            for index, tool in enumerate([*(request.tools or []), *added_tools])
            if str(tool.get("type") or "").strip().lower() in tool_conversion.hosted_tool_types
        )
        raise unsupported(
            f"hosted tool type(s) unavailable on local MTPLX: {joined}; "
            "client-executed function and namespace tools are supported",
            param=f"tools[{first_hosted}].type",
        )

    chat = {
        "model": request.model,
        "messages": messages,
        "max_tokens": max_values[0] if max_values else None,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "presence_penalty": request.presence_penalty,
        "frequency_penalty": request.frequency_penalty,
        "seed": request.seed,
        "stop": request.stop,
        "stream": bool(request.stream),
        "tools": tool_conversion.chat_tools,
        "tool_choice": _tool_choice_to_chat(request.tool_choice, tool_conversion),
        "parallel_tool_calls": request.parallel_tool_calls,
        "response_format": response_format,
        "metadata": metadata or None,
        "user": request.user,
        "enable_thinking": False if thinking_disabled else None,
        "reasoning_effort": reasoning_effort,
        "suppress_stats_footer": True,
    }
    return ResponsesConversion(
        chat=chat,
        materialized_messages=materialized_messages,
        custom_tool_names=tool_conversion.custom_tool_names,
        namespace_functions=tool_conversion.namespace_functions,
    )


def responses_request_to_chat(request: ResponsesRequest) -> dict[str, Any]:
    return translate_request(request).chat


def response_output_to_chat_messages(
    output: list[dict[str, Any]],
    *,
    conversion: ResponsesConversion | None = None,
) -> list[dict[str, Any]]:
    """Materialize one Responses result as a single assistant turn for replay."""

    text: list[str] = []
    reasoning: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    flat_names = {
        (identity.namespace, identity.name): flat_name
        for flat_name, identity in (
            conversion.namespace_functions.items() if conversion is not None else ()
        )
    }
    for item in output:
        item_type = item.get("type")
        if item_type in ("message", "reasoning"):
            chunks = text if item_type == "message" else reasoning
            chunks.extend(
                part["text"] for part in item.get("content") or []
                if isinstance(part.get("text"), str)
            )
        elif item_type in ("function_call", "custom_tool_call"):
            name = item["name"]
            if namespace := item.get("namespace"):
                name = flat_names.get((namespace, name), name)
            arguments = item.get("arguments") or ""
            if item_type == "custom_tool_call":
                arguments = json.dumps(
                    {"input": item.get("input") or ""},
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
            tool_calls.append({
                "id": item["call_id"],
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            })
    if not (any(text) or any(reasoning) or tool_calls):
        return []
    message: dict[str, Any] = {"role": "assistant", "content": "".join(text)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if tool_calls:
        message["tool_calls"] = tool_calls
    return [message]
