import asyncio
import json

import httpx
import pytest

from generationengine.text_dispatch import TextDispatchGate
from generationengine.tool_turn import (
    Message,
    ToolCall,
    ToolDefinition,
    ToolExchange,
    ToolTurn,
    generate_tool_turn,
)
from generationengine.types import GenerationEngineError

READ = ToolDefinition(
    name="lookup",
    description="Read one entry",
    parameters={
        "type": "object",
        "properties": {"key": {"type": "string"}},
        "required": ["key"],
        "additionalProperties": False,
    },
)
TURN = ToolTurn(
    model="test-model",
    instructions="Find a fact.",
    messages=(Message(role="user", content="Where?"),),
    tools=(READ,),
    max_output_tokens=200,
)
CALL = dict(
    type="function_call",
    status="completed",
    name="lookup",
    call_id="call_1",
    arguments='{"key":"été"}',
)
ANSWER = dict(
    type="message",
    role="assistant",
    status="completed",
    content=[dict(type="output_text", text="Here.", annotations=[])],
)


async def run(
    output, events, *, turn=TURN, approve=True, status="completed", metadata=None, http_status=200
):
    async def authorize(request):
        events.append(json.loads(request.body))
        return approve

    async def record(event):
        events.append(event.outcome)
        return True

    def send(request):
        assert json.loads(request.content) == events[0]
        assert events[1:] == ["sending"]
        if output == "cancel":
            raise asyncio.CancelledError()
        return httpx.Response(
            http_status,
            headers={"x-request-id": "req_1"},
            json=dict(
                **dict({"model": "test-model", "id": "r_1"}, **(metadata or {})),
                output=output,
                status=status,
                usage=dict(input_tokens=12, output_tokens=9, total_tokens=21),
            ),
        )

    return await generate_tool_turn(
        turn,
        gate=TextDispatchGate(authorize, record),
        transport=httpx.MockTransport(send),
        api_key="unit-only",
    )


async def test_bound_continuation():
    events = []
    result = await run([CALL], events)
    assert isinstance(result.output, ToolCall)
    assert result.output.call_id == "call_1"
    assert result.output.arguments == CALL["arguments"]
    assert events[1:] == ["sending", "response_received"]
    assert events[0]["parallel_tool_calls"] is False
    assert events[0]["tools"] == [dict(type="function", strict=True, **READ.model_dump())]
    assert result.observation.provider_request_id == "req_1"
    assert result.observation.input_tokens == 12
    assert result.observation.cached_input_tokens is None
    following = TURN.model_copy(
        update={"history": (ToolExchange(call=result.output, output="Here"),)}
    )
    events = []
    assert (await run([ANSWER], events, turn=following)).output == "Here."
    assert events[0]["input"][-1] == dict(
        type="function_call_output", call_id="call_1", output="Here"
    )
    with pytest.raises(GenerationEngineError):
        await run([CALL], [], turn=following)


@pytest.mark.parametrize(
    "items",
    [
        [CALL, ANSWER],
        [ANSWER, CALL],
        [dict(ANSWER, phase="final_answer"), CALL],
        [dict(ANSWER, phase="commentary", status="incomplete"), CALL],
        [dict(ANSWER, phase="commentary", content=[]), CALL],
        [dict(ANSWER, phase="commentary", content=[dict(type="output_text", text=None)]), CALL],
        [
            dict(ANSWER, phase="commentary", content=[dict(type="output_text", text="")]),
            dict(CALL, arguments="{}"),
        ],
        [dict(ANSWER, phase="commentary", content=[dict(type="refusal", refusal="no")]), CALL],
        [dict(ANSWER, phase="commentary"), CALL, CALL],
        [dict(ANSWER, phase="commentary"), dict(CALL, name="write")],
        [CALL, dict(ANSWER, phase="commentary")],
        [CALL, CALL],
        [],
        [dict(CALL, name="write")],
        [dict(CALL, status="incomplete")],
        [dict(CALL, arguments='{"key":"a","key":"b"}')],
        [dict(CALL, arguments='{"key":4}')],
        [dict(CALL, arguments='{"key":"a","other":true}')],
        [dict(ANSWER, content=[dict(type="refusal", refusal="no")])],
    ],
)
async def test_invalid_terminal(items):
    events = []
    with pytest.raises(GenerationEngineError) as error:
        await run(items, events)
    assert events[1:] == ["sending", "response_received"]
    assert error.value.observation.output_tokens == 9
    assert error.value.observation.retry_count == 0


async def test_denied_incomplete_cancel():
    events = []
    with pytest.raises(GenerationEngineError) as denied:
        await run([CALL], events, approve=False)
    assert denied.value.observation.failure_code.name == "ATTEMPT_EVIDENCE_PERSISTENCE_FAILED"
    assert events[1:] == ["known_not_sent"]
    with pytest.raises(GenerationEngineError):
        await run([CALL], [], status="incomplete")
    events = []
    with pytest.raises(asyncio.CancelledError):
        await run("cancel", events)
    assert events[1:] == ["sending", "outcome_unknown"]


@pytest.mark.parametrize("metadata", [{"model": []}, {"id": {}}, {"id": " "}, {"model": " "}])
async def test_bad_metadata(metadata):
    with pytest.raises(GenerationEngineError) as caught:
        await run([CALL], [], metadata=metadata)
    assert caught.value.observation.failure_code.name == "MALFORMED_PROVIDER_RESPONSE"


async def test_http_failure():
    with pytest.raises(GenerationEngineError) as caught:
        await run([CALL], [], http_status=429)
    assert caught.value.observation.provider_request_id == "req_1"


async def test_closed_answer_schema():
    from generationengine.tool_turn import AnswerFormat

    fmt = AnswerFormat(name="answer", parameters=READ.parameters)
    turn = TURN.model_copy(update=dict(tools=(), answer_format=fmt, service_tier="fast"))
    events = []
    answer = dict(ANSWER, content=[dict(type="output_text", text=CALL["arguments"])])
    assert (await run([answer], events, turn=turn)).output == CALL["arguments"]
    assert events[0]["text"]["format"]["schema"] == READ.parameters
    assert events[0]["tools"] == []
    for bad in [CALL, ANSWER]:
        with pytest.raises(GenerationEngineError):
            await run([bad], [], turn=turn)


@pytest.mark.parametrize("case", ["ok", "cancelled", "tool", "bad_delta", "truncated"])
@pytest.mark.parametrize("offered", [False, True])
async def test_stream_is_provisional(case, offered):
    async def approve(_):
        return True

    def send(request):
        assert json.loads(request.content)["stream"]
        item = dict(ANSWER, id="m", phase="final_answer")
        response = dict(id="r", model="test-model", output=[item], status="completed")
        events = [
            dict(type="response.output_item.added", item=item, output_index=0),
            dict(type="response.output_text.delta", item_id="m", output_index=0, delta="Here"),
            dict(type="response.completed", response=response),
        ]
        if case == "cancelled":
            events.insert(0, dict(type="response.cancelled"))
        elif case == "tool":
            events.insert(0, dict(type="response.output_item.added", output_index=0, item=CALL))
        elif case == "bad_delta":
            events[1]["delta"] = 12
        elif case == "truncated":
            events = [dict(type="response.created", response=dict(response, status="in_progress"))]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "x-request-id": "stream"},
            text="".join("data: " + json.dumps(e) + "\n\n" for e in events),
        )

    deltas = []

    async def stream(turn):
        return await generate_tool_turn(
            turn,
            gate=TextDispatchGate(approve, approve),
            api_key="test",
            transport=httpx.MockTransport(send),
            on_delta=deltas.append,
        )

    direct = TURN if offered else TURN.model_copy(update={"tools": ()})
    if case in ("cancelled", "tool", "truncated"):
        with pytest.raises(GenerationEngineError) as caught:
            await stream(direct)
        if case == "truncated":
            obs = caught.value.observation
            assert obs.failure_code.name == "STREAM_INCOMPLETE"
            assert obs.provider_response_id == "r"
        assert not deltas
        return
    result = await stream(direct)
    assert result.output == "Here."
    assert deltas == ([] if case == "bad_delta" else ["Here"])
    assert result.observation.provider_request_id == "stream"


async def test_commentary_then_final():
    items = [dict(ANSWER, phase="commentary"), dict(ANSWER, phase="final_answer")]
    assert (await run(items, [])).output == "Here."
    with pytest.raises(GenerationEngineError):
        await run(items + [items[-1]], [])


async def test_unset_provider_limit_only_for_direct_answer():
    events = []
    args = TURN.model_dump()
    args["max_output_tokens"] = None
    with pytest.raises(ValueError):
        ToolTurn(**args)
    args["tools"] = ()
    assert (await run([ANSWER], events, turn=ToolTurn(**args))).output == "Here."
    assert "max_output_tokens" not in events[0]
    with pytest.raises(ValueError):
        ToolTurn(**dict(args, max_output_tokens=0))


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "swap",
        "alter",
        "missing_done",
        "reasoning",
        "text",
        "before",
        "split",
        "incomplete",
        "index",
        "wrong_name",
        "missing_name",
        "mixed",
        "partial",
        "denied",
        "duplicate",
        "reused",
    ],
)
async def test_stream_call_requires_consistent_terminal(case):
    async def approve(_):
        return True

    call = dict(CALL, id="fc")
    start = dict(call, status="in_progress", arguments="")
    parts = [
        dict(type="response.output_item.added", item=start, output_index=0),
        dict(
            type="response.function_call_arguments.delta",
            item_id="fc",
            output_index=0,
            delta=call["arguments"],
        ),
        dict(
            type="response.function_call_arguments.done",
            name="lookup",
            item_id="fc",
            output_index=0,
            arguments=call["arguments"],
        ),
        dict(type="response.output_item.done", item=call, output_index=0),
    ]
    terminal = dict(id="r", model="test-model", output=[call], status="completed")
    if case == "swap":
        terminal["output"] = [dict(call, call_id="other")]
    reasoning = dict(type="reasoning", id="fc" if case == "reasoning" else "reason", summary=[])
    step = dict(type="response.output_item.added", item=reasoning, output_index=0)
    if case == "reasoning":
        parts.insert(1, step)
    if case in ("text", "before"):
        parts.insert(
            int(case == "text"),
            dict(type="response.output_text.delta", item_id="fc", output_index=0, delta="no"),
        )
    if case == "incomplete":
        start["status"] = "incomplete"
    if case == "index":
        parts[2]["output_index"] = False
    if case == "split":
        for part in parts:
            part["output_index"] = 1
        parts[1]["delta"] = call["arguments"][3:]
        parts.insert(1, dict(parts[1], delta=call["arguments"][:3]))
        parts.insert(0, step)
        terminal["output"].insert(0, reasoning)
    if case == "wrong_name":
        parts[2]["name"] = "other"
    if case == "missing_name":
        del parts[2]["name"]
    if case == "missing_done":
        parts.pop(2)
    if case == "alter":
        parts[1]["delta"] = "{}"
    if case == "mixed":
        parts.insert(0, dict(type="response.output_item.added", item=ANSWER, output_index=0))
    if case == "duplicate":
        parts.insert(1, parts[0])
    if case != "partial":
        parts.append(dict(type="response.completed", response=terminal))

    def send(request):
        assert json.loads(request.content)["stream"]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join("data: " + json.dumps(e) + "\n\n" for e in parts),
        )

    deltas = []
    turn = TURN
    if case == "denied":
        turn = TURN.model_copy(update={"tools": ()})
    if case == "reused":
        turn = TURN.model_copy(
            update={
                "history": (
                    ToolExchange(
                        call=ToolCall(name="lookup", arguments=call["arguments"], call_id="call_1"),
                        output="ok",
                    ),
                )
            }
        )
    result = generate_tool_turn(
        turn,
        gate=TextDispatchGate(approve, approve),
        api_key="test",
        transport=httpx.MockTransport(send),
        on_delta=deltas.append,
    )
    if case in ("ok", "split"):
        assert (await result).output == ToolCall(
            name="lookup", call_id="call_1", arguments=call["arguments"]
        )
    else:
        with pytest.raises(GenerationEngineError):
            await result
    assert not deltas


@pytest.mark.parametrize("text", ["Here.", "", "   "])
async def test_commentary_before_native_call_is_neither_answer_nor_arguments(text):
    from generationengine.tool_turn import AnswerFormat

    fmt = AnswerFormat(name="answer", parameters=READ.parameters)
    turn = TURN.model_copy(update=dict(answer_format=fmt))
    events = []
    result = await run(
        [
            dict(
                ANSWER,
                phase="commentary",
                content=[dict(type="output_text", text=text, annotations=[])],
            ),
            dict(type="reasoning", summary=[]),
            CALL,
        ],
        events,
        turn=turn,
    )
    assert result.output == ToolCall(call_id="call_1", name="lookup", arguments=CALL["arguments"])
    assert events[1:] == ["sending", "response_received"]
    assert result.observation.retry_count == 0


async def test_schema_reuse_rechecks_changed_answer_before_dispatch(monkeypatch):
    from generationengine import tool_turn

    checks = []
    validate = tool_turn.Draft202012Validator.check_schema

    def count(schema):
        checks.append(schema)
        validate(schema)

    monkeypatch.setattr(tool_turn.Draft202012Validator, "check_schema", staticmethod(count))
    parameters = dict(READ.parameters, title="Schema reuse test")
    fmt = tool_turn.AnswerFormat(name="answer", parameters=parameters)
    turn = ToolTurn(**{**TURN.model_dump(), "tools": (), "answer_format": fmt})
    answer = dict(ANSWER, content=[dict(type="output_text", text=CALL["arguments"])])
    events = []
    await run([answer], events, turn=turn)
    assert checks == [parameters]
    assert events[0]["text"]["format"]["schema"] == parameters

    field = fmt.parameters["properties"]["key"]
    field["minLength"] = -1
    for _ in range(2):
        events = []
        with pytest.raises(GenerationEngineError):
            await run([answer], events, turn=turn)
        assert events == []
    assert len(checks) == 3

    field["minLength"] = 1
    await run([answer], events, turn=turn)
    assert len(checks) == 4
    assert events[0]["text"]["format"]["schema"]["properties"]["key"]["minLength"] == 1


async def test_warm_tool_schema_still_checks_inline_constraints_and_dispatch_gate():
    tool = READ.model_copy(deep=True)
    turn = ToolTurn(**{**TURN.model_dump(), "tools": (tool,)})
    events = []
    with pytest.raises(GenerationEngineError):
        await run([CALL], events, turn=turn, approve=False)
    assert events[1:] == ["known_not_sent"]
    assert events[0]["tools"][0]["parameters"] == READ.parameters

    tool.parameters["properties"]["key"]["$ref"] = "#"
    events = []
    with pytest.raises(GenerationEngineError):
        await run([CALL], events, turn=turn)
    assert events == []
