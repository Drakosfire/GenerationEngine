import asyncio

import httpx
import httpx2
import pytest

from generationengine.decision_dispatch import DecisionDispatchGate
from generationengine.dispatch_observation import observe_dispatch
from generationengine.providers.errors import ProviderError
from generationengine.providers.openai_dispatch import GuardedOpenAITransport
from generationengine.providers.typesafe_dispatch import GuardedTypeSafeTransport
from generationengine.text_dispatch import TextDispatchGate


@pytest.mark.parametrize(
    "sdk,gate,transport,url",
    [
        (httpx, TextDispatchGate, GuardedOpenAITransport, "https://api.openai.com/v1/responses"),
        (
            httpx2,
            DecisionDispatchGate,
            GuardedTypeSafeTransport,
            "https://ai-gateway.vercel.sh/typesafe/v1/systemone",
        ),
    ],
)
@pytest.mark.parametrize(
    "case",
    [
        "stream",
        "buffered",
        "rejected",
        "cancel",
        "early",
        "failed",
        "sink",
        "cancel_send",
        "cancel_close",
    ],
)
async def test_dispatch_observation(sdk, gate, transport, url, case):
    seen, sent, allowed, closed = [], [], [], []
    payload = b'{"model":"test","tools":[],"stream":true,"input":"private"}'
    parts = [b'data: "\xe2', b'\x98\x83"\n\n']

    async def yes(event):
        return True

    async def authorize(prepared):
        allowed.append(prepared)
        return case != "rejected"

    class Body(sdk.AsyncByteStream):
        async def __aiter__(self):
            yield parts[0]
            if case == "failed":
                raise sdk.ReadError("private")
            yield parts[1]

        async def aclose(self):
            closed.append(True)

    class Wire(sdk.AsyncBaseTransport):
        async def handle_async_request(self, req):
            sent.append(req.content)
            if case == "cancel":
                raise asyncio.CancelledError()
            headers = {"set-cookie": "secret"}
            if case == "buffered":
                return sdk.Response(429, content=b"private", headers=headers)
            return sdk.Response(200, stream=Body(), headers=headers)

    def record(event):
        seen.append(event)
        if (case, event.phase) in {("cancel_send", "sending"), ("cancel_close", "interrupted")}:
            raise asyncio.CancelledError()
        if case == "sink":
            raise OSError("unavailable")

    wire = transport(gate(authorize, yes), Wire())
    req = sdk.Request("POST", url, content=payload, headers={"authorization": "secret"})
    with observe_dispatch(record):
        if case in ("cancel", "rejected"):
            with pytest.raises(asyncio.CancelledError if case == "cancel" else ProviderError):
                await wire.handle_async_request(req)
        else:
            response = await wire.handle_async_request(req)
    assert len(allowed) == 1 and seen[0].body == payload
    assert sent == ([] if case == "rejected" else [payload])
    if case not in ("cancel", "rejected"):
        if case == "failed":
            with pytest.raises(sdk.ReadError):
                await response.aread()
        elif case in ("early", "cancel_close"):
            assert await anext(response.aiter_raw()) == parts[0]
        else:
            assert await response.aread() == (b"private" if case == "buffered" else b"".join(parts))
        await response.aclose()
        if case != "buffered":
            assert closed == [True]
    assert {e.attempt_id for e in seen} == {allowed[0].attempt_id}
    assert "secret" not in repr(seen) and "private" not in repr(seen)
    phases = [e.phase for e in seen]
    if case == "sink":
        assert phases == ["prepared"]
    elif case == "cancel_send":
        assert phases == ["prepared", "sending"]
    elif case == "cancel":
        assert phases == ["prepared", "sending", "outcome_unknown"]
    elif case == "rejected":
        assert phases == ["prepared", "known_not_sent"]
    else:
        assert phases[:3] == ["prepared", "sending", "headers"]
        assert seen[2].status == (429 if case == "buffered" else 200)
        assert [e.body for e in seen[3:-1]] == (
            {
                "buffered": [b"private"],
                "early": parts[:1],
                "cancel_close": parts[:1],
                "failed": parts[:1],
            }.get(case, parts)
        )
        assert phases[-1] == ("complete" if case in ("stream", "buffered") else "interrupted")
