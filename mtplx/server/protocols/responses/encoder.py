"""Render Chat Completions results as Responses objects and SSE events."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

from mtplx.server.core.events import (
    OutputItemStarted,
    ReasoningDelta,
    TextDelta,
    ToolCallDelta,
    TurnCancelled,
    TurnCompleted,
    TurnEvent,
    TurnFailed,
    TurnHeartbeat,
    TurnKeepAlive,
    TurnStarted,
    UsageUpdate,
)

from .schema import ResponsesRequest
from .translate import NamespaceFunction, ResponsesConversion, response_fields


def _item_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _usage(chat_usage: dict[str, Any] | None) -> dict[str, Any]:
    source = chat_usage or {}
    prompt = int(source.get("prompt_tokens") or 0)
    output = int(source.get("completion_tokens") or 0)
    prompt_details = source.get("prompt_tokens_details") or {}
    output_details = source.get("completion_tokens_details")
    output_details = output_details if isinstance(output_details, Mapping) else {}
    try:
        reasoning_tokens = int(output_details.get("reasoning_tokens") or 0)
    except (TypeError, ValueError, OverflowError):
        reasoning_tokens = 0
    return {
        "input_tokens": prompt,
        "input_tokens_details": {
            "cached_tokens": int(prompt_details.get("cached_tokens") or 0),
            "cache_write_tokens": int(prompt_details.get("cache_write_tokens") or 0),
        },
        "output_tokens": output,
        "output_tokens_details": {
            "reasoning_tokens": max(0, min(reasoning_tokens, output))
        },
        "total_tokens": int(source.get("total_tokens") or prompt + output),
    }


def _reasoning_item(text: str, *, item_id: str | None = None, status: str = "completed") -> dict[str, Any]:
    return {
        "id": item_id or _item_id("rs"),
        "type": "reasoning",
        "status": status,
        "summary": [],
        "content": [{"type": "reasoning_text", "text": text}],
    }


def _message_item(text: str, *, item_id: str | None = None, status: str = "completed") -> dict[str, Any]:
    return {
        "id": item_id or _item_id("msg"),
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": [
            {
                "type": "output_text",
                "text": text,
                "annotations": [],
                "logprobs": [],
            }
        ],
    }


def _custom_input(arguments: str) -> str:
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return arguments
    if isinstance(parsed, dict) and isinstance(parsed.get("input"), str):
        return parsed["input"]
    return arguments


def _tool_item(
    call: Mapping[str, Any],
    *,
    item_id: str | None = None,
    status: str,
    custom_tool_names: set[str],
    namespace_functions: Mapping[str, NamespaceFunction],
) -> dict[str, Any]:
    function = call.get("function") or {}
    chat_name = str(function.get("name") or "")
    identity = namespace_functions.get(chat_name)
    is_custom = chat_name in custom_tool_names
    arguments = str(function.get("arguments") or "")
    item = {
        "id": item_id or _item_id("ctc" if is_custom else "fc"),
        "call_id": str(call.get("id") or _item_id("call")),
        "name": identity.name if identity else chat_name,
    }
    if is_custom:
        item.update(type="custom_tool_call", input=_custom_input(arguments))
    else:
        item.update(type="function_call", status=status, arguments=arguments)
    if identity is not None:
        item["namespace"] = identity.namespace
    return item


def _base_response(
    *,
    response_id: str,
    request: ResponsesRequest,
    model: str,
    created_at: int,
    status: str,
    output: list[dict[str, Any]],
    usage: dict[str, Any] | None,
    mtplx_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        **response_fields(request),
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": None,
        "incomplete_details": None,
        "model": model,
        "output": output,
        "store": bool(request.store),
        "text": request.text or {"format": {"type": "text"}},
        "truncation": "disabled",
        "usage": usage,
    }
    if status == "completed":
        payload["completed_at"] = time.time()
    if status == "incomplete":
        payload["incomplete_details"] = {"reason": "max_output_tokens"}
    if mtplx_stats is not None:
        payload["mtplx_stats"] = mtplx_stats
    return payload


def output_from_chat(
    chat: Mapping[str, Any],
    *,
    custom_tool_names: set[str] | None = None,
    namespace_functions: Mapping[str, NamespaceFunction] | None = None,
) -> list[dict[str, Any]]:
    choice = (chat.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    status = "incomplete" if choice.get("finish_reason") == "length" else "completed"
    output: list[dict[str, Any]] = []
    reasoning = str(message.get("reasoning_content") or "")
    if reasoning:
        output.append(_reasoning_item(reasoning, status=status))
    text = str(message.get("content") or "")
    if text or not message.get("tool_calls"):
        output.append(_message_item(text, status=status))
    for call in message.get("tool_calls") or []:
        function = call.get("function") if isinstance(call, Mapping) else None
        if not isinstance(function, Mapping) or not function.get("name"):
            continue
        output.append(_tool_item(
            call,
            status=status,
            custom_tool_names=custom_tool_names or set(),
            namespace_functions=namespace_functions or {},
        ))
    return output


def response_from_chat_completion(
    chat: dict[str, Any],
    *,
    request: ResponsesRequest,
    response_id: str,
    created_at: int,
    conversion: ResponsesConversion | None = None,
) -> dict[str, Any]:
    """Convert a completed Chat Completions envelope without losing channels."""

    choice = (chat.get("choices") or [{}])[0]
    return _base_response(
        response_id=response_id,
        request=request,
        model=str(chat.get("model") or request.model or ""),
        created_at=created_at,
        status="incomplete" if choice.get("finish_reason") == "length" else "completed",
        output=output_from_chat(
            chat,
            custom_tool_names=conversion.custom_tool_names if conversion is not None else None,
            namespace_functions=conversion.namespace_functions if conversion is not None else None,
        ),
        usage=_usage(chat.get("usage")),
        mtplx_stats=chat.get("mtplx_stats") or {},
    )


def response_failure_envelope(
    *,
    request: ResponsesRequest,
    response_id: str,
    model: str,
    created_at: int,
    message: str,
    code: str,
) -> dict[str, Any]:
    """Build a terminal failure when a renderer closes before projection."""

    payload = _base_response(
        response_id=response_id,
        request=request,
        model=model,
        created_at=created_at,
        status="failed",
        output=[],
        usage=_usage(None),
    )
    payload["error"] = {"code": code, "message": message}
    return payload


@dataclass
class _ToolOutput:
    id: str
    call_id: str | None = None
    name: str = ""
    arguments: str = ""

    def item(
        self,
        *,
        status: str,
        custom_tool_names: set[str],
        namespace_functions: Mapping[str, NamespaceFunction],
    ) -> dict[str, Any]:
        return _tool_item(
            {
                "id": self.call_id,
                "function": {"name": self.name, "arguments": self.arguments},
            },
            item_id=self.id,
            status=status,
            custom_tool_names=custom_tool_names,
            namespace_functions=namespace_functions,
        )


@dataclass
class _StreamState:
    response_id: str
    request: ResponsesRequest
    model: str
    created_at: int
    custom_tool_names: set[str] = field(default_factory=set)
    namespace_functions: Mapping[str, NamespaceFunction] = field(default_factory=dict)
    sequence: int = 0
    text_id: str | None = None
    text: str = ""
    reasoning_id: str | None = None
    reasoning: str = ""
    tools: dict[int, _ToolOutput] = field(default_factory=dict)
    output_indices: dict[tuple[str, int], int] = field(default_factory=dict)
    usage: dict[str, Any] | None = None
    mtplx_stats: dict[str, Any] | None = None

    def event(self, event_type: str, **payload: Any) -> str:
        event = {"type": event_type, "sequence_number": self.sequence, **payload}
        self.sequence += 1
        return f"event: {event_type}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"

    def register_output(self, kind: str, key: int = 0) -> int:
        return self.output_indices.setdefault((kind, key), len(self.output_indices))

    def item(self, kind: str, key: int, *, status: str) -> dict[str, Any]:
        if kind == "text":
            return _message_item(self.text, item_id=self.text_id, status=status)
        if kind == "reasoning":
            return _reasoning_item(self.reasoning, item_id=self.reasoning_id, status=status)
        return self.tools[key].item(
            status=status,
            custom_tool_names=self.custom_tool_names,
            namespace_functions=self.namespace_functions,
        )

    def response(
        self, *, status: str, output_status: str | None = None
    ) -> dict[str, Any]:
        return _base_response(
            response_id=self.response_id,
            request=self.request,
            model=self.model,
            created_at=self.created_at,
            status=status,
            output=[
                self.item(kind, key, status=output_status or status)
                for kind, key in self.output_indices
            ],
            usage=self.usage,
            mtplx_stats=self.mtplx_stats,
        )

    def failed(self, code: str, message: str, *, cancelled: bool) -> dict[str, Any]:
        envelope = self.response(
            status="cancelled" if cancelled else "failed",
            output_status="incomplete",
        )
        envelope["error"] = {
            "code": code if cancelled else "server_error",
            "message": message,
        }
        return envelope


async def _safe_events(
    events: AsyncIterator[TurnEvent], *, response_id: str
) -> AsyncIterator[TurnEvent]:
    try:
        async for event in events:
            yield event
    except Exception as exc:
        logging.getLogger("mtplx.server").error(
            "unhandled streaming error request_id=%s path=/v1/responses: %s: %s",
            response_id,
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        yield TurnFailed(error=str(exc) or type(exc).__name__)


@asynccontextmanager
async def _close_event_source(
    events: AsyncIterator[TurnEvent],
) -> AsyncIterator[None]:
    try:
        yield
    finally:
        if close := getattr(events, "aclose", None):
            await close()


async def _chat_events(
    body_iterator: AsyncIterator[Any],
) -> AsyncIterator[TurnEvent]:
    """Compatibility input for callers that already have a Chat SSE iterator."""

    buffer = ""
    terminal: TurnEvent | None = None
    async for raw in body_iterator:
        buffer += raw.decode() if isinstance(raw, bytes) else str(raw)
        while "\n\n" in buffer:
            frame, buffer = buffer.split("\n\n", 1)
            data = "\n".join(
                line.removeprefix("data: ")
                for line in frame.splitlines()
                if line.startswith("data: ")
            )
            if data == "[DONE]":
                if terminal is not None:
                    yield terminal
                return
            if not data:
                if frame.startswith(":"):
                    yield TurnKeepAlive()
                continue
            try:
                payload = json.loads(data)
            except json.JSONDecodeError as exc:
                raise ValueError(f"failed to parse MTPLX SSE: {exc}") from exc
            if payload.get("mtplx_progress"):
                yield TurnHeartbeat()
                continue
            if "error" in payload:
                error = payload["error"]
                message = error.get("message") if isinstance(error, dict) else error
                yield TurnFailed(error=str(message or "Response generation failed"))
                return
            if usage := payload.get("usage"):
                normalized = _usage(usage)
                yield UsageUpdate(
                    prompt_tokens=normalized["input_tokens"],
                    completion_tokens=normalized["output_tokens"],
                    cached_prompt_tokens=normalized["input_tokens_details"]["cached_tokens"],
                    cache_write_tokens=normalized["input_tokens_details"]["cache_write_tokens"],
                    reasoning_tokens=normalized["output_tokens_details"]["reasoning_tokens"],
                )
            choice = (payload.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if reasoning := delta.get("reasoning_content"):
                yield ReasoningDelta(reasoning)
            if text := delta.get("content"):
                yield TextDelta(text)
            for raw_tool in delta.get("tool_calls") or []:
                function = raw_tool.get("function") or {}
                yield ToolCallDelta(
                    index=int(raw_tool.get("index") or 0),
                    call_id=raw_tool.get("id"),
                    name=function.get("name"),
                    arguments_delta=function.get("arguments") or "",
                )
            if reason := choice.get("finish_reason"):
                terminal = TurnCompleted(
                    finish_reason=reason,
                    mtplx_stats=payload.get("mtplx_stats"),
                )
    if terminal is not None:
        yield terminal


async def responses_stream_from_chat_sse(
    body_iterator: AsyncIterator[Any],
    *,
    request: ResponsesRequest,
    response_id: str,
    model: str,
    created_at: int | None = None,
    conversion: ResponsesConversion | None = None,
) -> AsyncIterator[str]:
    """Project compatibility Chat SSE through the same Responses renderer."""

    try:
        async with aclosing(responses_stream_from_turn_events(
            _chat_events(body_iterator),
            request=request,
            response_id=response_id,
            model=model,
            created_at=created_at,
            conversion=conversion,
        )) as rendered:
            async for frame in rendered:
                yield frame
    finally:
        if close := getattr(body_iterator, "aclose", None):
            await close()


def _usage_update(update: UsageUpdate) -> dict[str, Any]:
    return _usage({
        "prompt_tokens": update.prompt_tokens,
        "completion_tokens": update.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": update.cached_prompt_tokens,
            "cache_write_tokens": update.cache_write_tokens,
        },
        "completion_tokens_details": {"reasoning_tokens": update.reasoning_tokens},
    })


async def responses_stream_from_turn_events(
    events: AsyncIterator[TurnEvent],
    *,
    request: ResponsesRequest,
    response_id: str,
    model: str,
    created_at: int | None = None,
    on_terminal: Callable[[dict[str, Any]], None] | None = None,
    conversion: ResponsesConversion | None = None,
) -> AsyncIterator[str]:
    """Render Responses SSE directly from protocol-neutral TurnEvents."""

    state = _StreamState(
        response_id=response_id,
        request=request,
        model=model,
        created_at=int(time.time()) if created_at is None else created_at,
        custom_tool_names=conversion.custom_tool_names if conversion is not None else set(),
        namespace_functions=conversion.namespace_functions if conversion is not None else {},
    )
    terminal: TurnCompleted | TurnFailed | TurnCancelled = TurnFailed(
        error="generation event stream ended without a terminal event",
        code="driver_eof_without_terminal",
    )
    async with (
        _close_event_source(events),
        aclosing(_safe_events(events, response_id=response_id)) as source,
    ):
        yield state.event("response.created", response=state.response(status="in_progress"))
        yield state.event("response.in_progress", response=state.response(status="in_progress"))

        async for ev in source:
            if isinstance(ev, TurnStarted):
                state.model = ev.model
            elif isinstance(ev, TurnHeartbeat):
                yield ": mtplx-heartbeat\n\n"
            elif isinstance(ev, TurnKeepAlive):
                # Codex's parsed-event watchdog ignores SSE comments (#680).
                yield ": keep-alive\n\n"
                yield state.event(
                    "response.in_progress", response=state.response(status="in_progress")
                )
            elif isinstance(ev, OutputItemStarted) and ev.kind == "tool":
                state.tools.setdefault(ev.index, _ToolOutput(ev.item_id or _item_id("fc")))
            elif isinstance(ev, (ReasoningDelta, TextDelta)):
                reasoning = isinstance(ev, ReasoningDelta)
                kind = "reasoning" if reasoning else "text"
                item_id = state.reasoning_id if reasoning else state.text_id
                output_index = state.register_output(kind)
                if item_id is None:
                    item_id = _item_id("rs" if reasoning else "msg")
                    if reasoning:
                        state.reasoning_id = item_id
                    else:
                        state.text_id = item_id
                    item = state.item(kind, 0, status="in_progress")
                    yield state.event("response.output_item.added", output_index=output_index, item=item)
                    if not reasoning:
                        yield state.event(
                            "response.content_part.added",
                            item_id=item_id,
                            output_index=output_index,
                            content_index=0,
                            part=item["content"][0],
                        )
                if reasoning:
                    state.reasoning += ev.delta
                else:
                    state.text += ev.delta
                yield state.event(
                    "response.reasoning_text.delta" if reasoning else "response.output_text.delta",
                    item_id=item_id,
                    output_index=output_index,
                    content_index=0,
                    delta=ev.delta,
                    **({} if reasoning else {"logprobs": []}),
                )
            elif isinstance(ev, ToolCallDelta):
                tool = state.tools.get(ev.index)
                if tool is None:
                    tool = _ToolOutput(_item_id("fc"))
                    state.tools[ev.index] = tool
                if ev.call_id and tool.call_id is None:
                    tool.call_id = ev.call_id
                if ev.name:
                    tool.name = ev.name
                if not tool.name:
                    tool.arguments += ev.arguments_delta
                    continue
                custom = tool.name in state.custom_tool_names
                arguments_delta = ev.arguments_delta
                if ("tool", ev.index) not in state.output_indices:
                    tool.call_id = tool.call_id or _item_id("call")
                    if custom and tool.id.startswith("fc_"):
                        tool.id = f"ctc_{tool.id[3:]}"
                    arguments_delta = tool.arguments + arguments_delta
                    tool.arguments = ""
                    output_index = state.register_output("tool", ev.index)
                    yield state.event(
                        "response.output_item.added",
                        output_index=output_index,
                        item=state.item("tool", ev.index, status="in_progress"),
                    )
                tool.arguments += arguments_delta
                if arguments_delta and not custom:
                    yield state.event(
                        "response.function_call_arguments.delta",
                        item_id=tool.id,
                        output_index=state.output_indices[("tool", ev.index)],
                        delta=arguments_delta,
                    )
            elif isinstance(ev, UsageUpdate):
                state.usage = _usage_update(ev)
            elif isinstance(ev, (TurnCompleted, TurnCancelled, TurnFailed)):
                terminal = ev
                break

    if not isinstance(terminal, TurnCompleted):
        cancelled = isinstance(terminal, TurnCancelled)
        code = "request_cancelled" if cancelled else terminal.code or "server_error"
        message = terminal.reason if cancelled else terminal.error
        failed = state.failed(code, message, cancelled=cancelled)
        if code == "driver_eof_without_terminal":
            failed["error"]["code"] = code
        if on_terminal is not None:
            on_terminal(failed)
        yield state.event("error", code=code, message=message, param=None)
        yield state.event("response.failed", response=failed)
        return

    if terminal.usage is not None:
        state.usage = _usage_update(terminal.usage)
    state.usage = state.usage or _usage(None)
    state.mtplx_stats = terminal.mtplx_stats
    terminal_status = "incomplete" if terminal.finish_reason == "length" else "completed"
    for (kind, key), output_index in state.output_indices.items():
        item = state.item(kind, key, status=terminal_status)
        common = {"item_id": item["id"], "output_index": output_index}
        if kind == "reasoning":
            yield state.event(
                "response.reasoning_text.done", **common, content_index=0, text=state.reasoning
            )
        elif kind == "text":
            yield state.event(
                "response.output_text.done", **common, content_index=0, text=state.text, logprobs=[]
            )
            yield state.event(
                "response.content_part.done", **common, content_index=0, part=item["content"][0]
            )
        elif item["type"] == "custom_tool_call":
            if item["input"]:
                yield state.event(
                    "response.custom_tool_call_input.delta", **common, delta=item["input"]
                )
            yield state.event(
                "response.custom_tool_call_input.done", **common, input=item["input"]
            )
        else:
            yield state.event(
                "response.function_call_arguments.done",
                **common,
                name=item["name"],
                arguments=item["arguments"],
            )
        yield state.event("response.output_item.done", output_index=output_index, item=item)
    response = state.response(status=terminal_status)
    if on_terminal is not None:
        on_terminal(response)
    yield state.event(f"response.{terminal_status}", response=response)
