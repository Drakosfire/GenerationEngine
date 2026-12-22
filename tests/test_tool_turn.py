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


async def run(output, events, *, turn=TURN, approve=True, status="completed"):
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
            200,
            headers={"x-request-id": "req_1"},
            json=dict(
                model="test-model",
                id="r_1",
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
    with pytest.raises(GenerationEngineError):
        await run([CALL], events, approve=False)
    assert events[1:] == ["known_not_sent"]
    with pytest.raises(GenerationEngineError):
        await run([CALL], [], status="incomplete")
    events = []
    with pytest.raises(asyncio.CancelledError):
        await run("cancel", events)
    assert events[1:] == ["sending", "outcome_unknown"]
