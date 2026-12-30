"""One guarded native inference. Callers own authorization and continuation."""

from __future__ import annotations

import json
import os
from hashlib import sha256
from threading import local
from time import monotonic
from typing import Literal

import httpx
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from .failures import FailureCode, InferenceFailure, Retryability
from .observation import InferenceObservation, ObservationState
from .providers.errors import ProviderError
from .providers.openai_compatible import (
    AsyncOpenAI,
    map_openai_compatible_exception,
    require_openai_sdk,
)
from .providers.openai_dispatch import GuardedOpenAITransport
from .providers.openai_text import (
    _final_response_text,
    _ids_from_response,
    _response_refused,
    _usage_from_response,
)
from .text_dispatch import TextDispatchGate
from .types import GenerationEngineError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


_last_schema = local()


def _check_schema(parameters):
    # Construction, nesting and dispatch each validate the same inline schema.
    # Keep only the last successful fingerprint per thread, never caller data.
    try:
        snapshot = json.dumps(parameters, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError):
        Draft202012Validator.check_schema(parameters)
        return
    fingerprint = sha256(snapshot).digest()
    if getattr(_last_schema, "fingerprint", None) != fingerprint:
        Draft202012Validator.check_schema(json.loads(snapshot))
        _last_schema.fingerprint = fingerprint


class AnswerFormat(_Strict):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    parameters: dict[str, JsonValue]

    @model_validator(mode="after")
    def validate_schema(self):
        if (
            self.parameters.get("type") != "object"
            or self.parameters.get("additionalProperties") is not False
        ):
            raise ValueError("Expected a closed object schema")

        def check(value):
            if isinstance(value, dict):
                if any(k in value for k in ("$ref", "$dynamicRef", "$recursiveRef")):
                    raise ValueError("Only inline tool schemas are supported")
                for child in value.values():
                    check(child)
            if isinstance(value, list):
                for child in value:
                    check(child)

        check(self.parameters)
        if not isinstance(self.parameters.get("properties"), dict):
            raise ValueError("Expected properties")
        try:
            _check_schema(self.parameters)
        except Exception as exc:
            raise ValueError("Invalid parameter schema") from exc
        return self


class ToolDefinition(AnswerFormat):
    description: str = Field(min_length=1)


class ToolCall(_Strict):
    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: str = Field(min_length=1)


class Message(_Strict):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ToolExchange(_Strict):
    call: ToolCall
    output: str


class ToolTurn(_Strict):
    model: str = Field(min_length=1)
    instructions: str = Field(min_length=1)
    messages: tuple[Message, ...] = Field(min_length=1)
    tools: tuple[ToolDefinition, ...] = ()
    answer_format: AnswerFormat | None = None
    service_tier: Literal["fast", "auto", "default", "priority"] | None = None
    history: tuple[ToolExchange, ...] = ()
    max_output_tokens: int | None = Field(gt=0)
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] = "low"

    @model_validator(mode="after")
    def distinct(self):
        if self.max_output_tokens is None and self.tools:
            raise ValueError("Tool offers require a positive output budget")
        if len({t.name for t in self.tools}) != len(self.tools) or len(
            {h.call.call_id for h in self.history}
        ) != len(self.history):
            raise ValueError("Duplicate tool or call")
        return self


class ToolTurnResult(_Strict):
    output: ToolCall | str
    observation: InferenceObservation


class _Wire(GuardedOpenAITransport):
    def __init__(self, gate, transport, expected):
        super().__init__(gate, transport)
        self.expected = expected

    def _accept_tools(self, payload):
        return payload == self.expected and payload["parallel_tool_calls"] is False


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate key")
    return dict(pairs)


def _metadata(value):
    return value if isinstance(value, str) and value.strip() else None


def _decode(response, turn, *, streamed=False):
    if _response_refused(response):
        raise ProviderError.from_code(FailureCode.PROVIDER_REFUSED, "Provider refused the request.")
    if response.error is not None or response.status == "failed":
        raise ProviderError.from_code(
            FailureCode.PROVIDER_ERROR, "Native response did not complete successfully."
        )
    if response.status != "completed":
        raise ProviderError.from_code(
            FailureCode.PROVIDER_INCOMPLETE, "Native response did not complete successfully."
        )
    if not _metadata(response.id) or not _metadata(response.model):
        raise ValueError()
    outputs = [x for x in response.output if x.type != "reasoning"]
    if not outputs or any(x.status != "completed" for x in outputs):
        raise ValueError()
    if not streamed and len(outputs) > 1 and outputs[-1].type == "function_call":
        # Explicit commentary is provisional. Never interpret it as arguments.
        for note in outputs[:-1]:
            if (
                note.type != "message"
                or note.role != "assistant"
                or getattr(note, "phase", None) != "commentary"
                or not note.content
                or any(p.type != "output_text" or not isinstance(p.text, str) for p in note.content)
            ):
                raise ValueError()
        outputs = outputs[-1:]
    item = outputs[0]
    if all(x.type == "message" for x in outputs):
        if any(not x.content or any(p.type != "output_text" for p in x.content) for x in outputs):
            raise ValueError()
        text = _final_response_text(response)
        if not text.strip():
            raise ValueError()
        if turn.answer_format:
            parsed = json.loads(text, object_pairs_hook=_unique)
            json.dumps(parsed, allow_nan=False)
            Draft202012Validator(turn.answer_format.parameters).validate(parsed)
        return text
    if (
        len(outputs) != 1
        or item.type != "function_call"
        or not item.call_id.strip()
        or any(h.call.call_id == item.call_id for h in turn.history)
    ):
        raise ValueError()
    spec = next(t for t in turn.tools if t.name == item.name)
    args = json.loads(item.arguments, object_pairs_hook=_unique)
    json.dumps(args, allow_nan=False)
    Draft202012Validator(spec.parameters).validate(args)
    return ToolCall(call_id=item.call_id, name=item.name, arguments=item.arguments)


class _StreamChoice:
    """Bind provisional SSE items to one text or function terminal."""

    def __init__(self, tools):
        self.tools = {t.name for t in tools}
        self.message = False
        self.reasoning = set()
        self.call = None
        self.arguments = ""
        self.closed_arguments = False
        self.done = False

    def observe(self, event):
        if hasattr(event, "output_index") and (
            type(event.output_index) is not int or event.output_index < 0
        ):
            raise ValueError()
        if event.type.startswith(("response.output_text.", "response.content_part.")):
            if self.call:
                raise ValueError()
            self.message = True
        if event.type in ("response.output_item.added", "response.output_item.done"):
            part = event.item
            if part.type == "reasoning":
                if self.call and (part.id == self.call[0] or event.output_index == self.call[1]):
                    raise ValueError()
                self.reasoning.add((part.id, event.output_index))
                return
            if part.type == "message" and not self.call:
                self.message = True
                return
            if part.type != "function_call" or self.message or self.done:
                raise ValueError()
            identity = (part.id, event.output_index, part.call_id, part.name)
            if event.type == "response.output_item.added":
                if (
                    self.call
                    or not _metadata(part.id)
                    or part.name not in self.tools
                    or part.status != "in_progress"
                    or any(
                        key == part.id or index == event.output_index
                        for key, index in self.reasoning
                    )
                ):
                    raise ValueError()
                self.call = identity
                self.arguments = part.arguments
            elif (
                self.call != identity
                or not self.closed_arguments
                or part.status != "completed"
                or self.arguments != part.arguments
            ):
                raise ValueError()
            else:
                self.done = True
        elif "function_call" in event.type:
            if (
                not self.call
                or self.closed_arguments
                or self.call[:2] != (event.item_id, event.output_index)
            ):
                raise ValueError()
            if event.type == "response.function_call_arguments.delta":
                self.arguments += event.delta
            elif (
                event.type != "response.function_call_arguments.done"
                or event.name != self.call[3]
                or event.arguments != self.arguments
            ):
                raise ValueError()
            else:
                self.closed_arguments = True
        elif event.type == "response.completed":
            calls = [
                (p.id, i, p.call_id, p.name, p.arguments)
                for i, p in enumerate(event.response.output)
                if p.type == "function_call"
            ]
            if self.call:
                if any(
                    p.type == "reasoning" and p.id == self.call[0] for p in event.response.output
                ):
                    raise ValueError()
                if not self.done or calls != [(*self.call, self.arguments)]:
                    raise ValueError()
            elif calls:
                raise ValueError()


async def _stream_terminal(events, on_delta, retain, tools):
    choice = _StreamChoice(tools)
    # Deltas are provisional. Only the complete response is authoritative.
    item = None
    async for event in events:
        if getattr(event, "response", None) is not None:
            retain(event.response)
        if event.type in ("response.cancelled", "response.canceled"):
            raise ProviderError.from_code(
                FailureCode.PROVIDER_ERROR, "Native response did not complete successfully."
            )
        try:
            choice.observe(event)
        except (TypeError, ValueError, AttributeError):
            raise ProviderError.from_code(
                FailureCode.MALFORMED_PROVIDER_RESPONSE, "Invalid native response stream."
            ) from None
        if event.type in ("response.failed", "response.incomplete", "response.completed"):
            if event.response.status != event.type.split(".")[1]:
                raise ProviderError.from_code(
                    FailureCode.MALFORMED_PROVIDER_RESPONSE,
                    "Native response did not complete successfully.",
                )
            return event.response
        if event.type in ("error", "response.error"):
            raise ProviderError.from_code(
                FailureCode.PROVIDER_ERROR, "Native response did not complete successfully."
            )
        if event.type.startswith("response.refusal."):
            raise ProviderError.from_code(
                FailureCode.PROVIDER_REFUSED, "Native response did not complete successfully."
            )
        if event.type == "response.output_item.added":
            part = event.item
            if (
                part.type == "message"
                and part.role == "assistant"
                and getattr(part, "phase", None) == "final_answer"
            ):
                if not _metadata(part.id) or type(event.output_index) is not int:
                    raise ProviderError.from_code(
                        FailureCode.MALFORMED_PROVIDER_RESPONSE,
                        "Native response did not complete successfully.",
                    )
                item = (part.id, event.output_index)
        if event.type == "response.output_item.done" and item == (
            event.item.id,
            event.output_index,
        ):
            item = None
        if event.type == "response.output_text.delta" and item == (
            event.item_id,
            event.output_index,
        ):
            try:
                if isinstance(event.delta, str):
                    on_delta(event.delta)
            except Exception:
                item = None
    raise ProviderError.from_code(
        FailureCode.STREAM_INCOMPLETE, "Native response did not complete successfully."
    )


async def generate_tool_turn(
    turn: ToolTurn,
    *,
    gate: TextDispatchGate,
    on_delta=None,
    api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ToolTurnResult:
    """One guarded Responses dispatch, with no retries or tool execution."""
    start = monotonic()
    response = None
    attempts = 0
    provider_error = None
    stream_id = None

    def retain(snapshot):
        nonlocal response
        if response is not None and (snapshot.id, snapshot.model) != (response.id, response.model):
            raise ProviderError.from_code(
                FailureCode.MALFORMED_PROVIDER_RESPONSE,
                "Native response did not complete successfully.",
            )
        response = snapshot

    def observation(error=None):
        request_id, response_id = _ids_from_response(response)
        metrics = _usage_from_response(response)
        code = error.code if error else None
        state = {
            None: ObservationState.COMPLETED,
            FailureCode.PROVIDER_REFUSED: ObservationState.REFUSED,
            FailureCode.PROVIDER_INCOMPLETE: ObservationState.INCOMPLETE,
        }.get(code, ObservationState.FAILED)
        return InferenceObservation(
            provider="openai",
            requested_model=turn.model,
            resolved_model=turn.model,
            response_model=_metadata(getattr(response, "model", None))
            or _metadata(getattr(provider_error, "response_model", None)),
            provider_request_id=_metadata(request_id)
            or stream_id
            or _metadata(getattr(provider_error, "provider_request_id", None)),
            provider_response_id=_metadata(response_id)
            or _metadata(getattr(provider_error, "provider_response_id", None)),
            provider_attempt_count=attempts,
            retry_count=0,
            latency_ms=int((monotonic() - start) * 1000),
            state=state,
            failure_code=code,
            **{k: v if type(v) is int and v >= 0 else None for k, v in metrics.items()},
        )

    try:
        require_openai_sdk(extra_name="openai", client_cls=AsyncOpenAI)
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ProviderError.from_code(
                FailureCode.CONFIGURATION_UNAVAILABLE, "OpenAI API key required."
            )
        if not isinstance(gate, TextDispatchGate):
            raise ProviderError.from_code(FailureCode.INVALID_REQUEST, "Explicit gate required.")
        turn = ToolTurn.model_validate(turn.model_dump())
        messages = [m.model_dump() for m in turn.messages]
        for h in turn.history:
            messages.extend(
                [
                    dict(type="function_call", **h.call.model_dump()),
                    dict(type="function_call_output", call_id=h.call.call_id, output=h.output),
                ]
            )
        options = dict(
            model=turn.model,
            input=messages,
            instructions=turn.instructions,
            reasoning=dict(effort=turn.reasoning_effort),
            tools=[dict(type="function", strict=True, **t.model_dump()) for t in turn.tools],
            stream=on_delta is not None,
            parallel_tool_calls=False,
            store=False,
        )
        if turn.max_output_tokens is not None:
            options["max_output_tokens"] = turn.max_output_tokens
        if turn.service_tier:
            options["service_tier"] = turn.service_tier
        if turn.answer_format:
            options["text"] = {
                "format": dict(
                    type="json_schema",
                    name=turn.answer_format.name,
                    strict=True,
                    schema=turn.answer_format.parameters,
                )
            }
        wire = _Wire(gate, transport or httpx.AsyncHTTPTransport(retries=0), options)
        async with httpx.AsyncClient(
            transport=wire, follow_redirects=False, trust_env=False
        ) as http:
            client = AsyncOpenAI(
                api_key=key, max_retries=0, base_url="https://api.openai.com/v1", http_client=http
            )
            attempts = 1
            try:
                raw = await client.responses.create(**options)
                if on_delta is None:
                    response = raw
                else:
                    stream_id = _metadata(raw.response.headers.get("x-request-id"))
                    async with raw as events:
                        response = await _stream_terminal(events, on_delta, retain, turn.tools)
            except Exception as exc:
                cause = exc
                seen = set()
                while cause is not None and id(cause) not in seen:
                    if isinstance(cause, ProviderError):
                        raise cause
                    seen.add(id(cause))
                    cause = cause.__cause__
                raise map_openai_compatible_exception(exc) from exc
        return ToolTurnResult(
            output=_decode(response, turn, streamed=on_delta is not None), observation=observation()
        )
    except ProviderError as exc:
        provider_error = exc
        failure = exc.failure
    except Exception:
        failure = InferenceFailure.from_code(
            FailureCode.MALFORMED_PROVIDER_RESPONSE
            if response is not None
            else FailureCode.INVALID_REQUEST,
            "Invalid native tool turn.",
        )
    failure = failure.model_copy(update={"retryability": Retryability.NO})
    raise GenerationEngineError(failure, observation(failure))
