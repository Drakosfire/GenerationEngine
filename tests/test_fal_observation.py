import httpx
import pytest

from generationengine.dispatch_observation import observe_dispatch
from generationengine.providers.fal_observation import subscribe

sdk = pytest.importorskip("fal_client")


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("resubmit", [False, True])
async def test_observe_queue(monkeypatch, fail, resubmit):
    events, requests = [], []
    output = b'{"images": [ {"url":"https://example.org/image"} ]}'

    async def fake(self, req):
        requests.append(req)
        if resubmit and len(requests) == 1:
            return httpx.Response(429, json={"detail": "private rejection"})
        if req.method == "POST":
            return httpx.Response(
                200,
                json={
                    "request_id": "a",
                    "response_url": "https://example.org/result",
                    "cancel_url": "https://example.org/cancel",
                    "status_url": "https://example.org/status",
                },
            )
        if req.url.path == "/status":
            if fail:
                raise RuntimeError("queue unavailable")
            return httpx.Response(200, json={"status": "COMPLETED", "metrics": {}, "logs": []})
        return httpx.Response(200, content=output)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", fake)
    with observe_dispatch(events.append):
        task = subscribe(sdk, "secret", "fal-ai/flux", {"prompt": "café"})
        if fail:
            with pytest.raises(RuntimeError, match="queue unavailable"):
                await task
        else:
            await task
    if resubmit:
        assert [e.phase for e in events[:4]] == [
            "prepared",
            "sending",
            "headers",
            "outcome_unknown",
        ]
        assert events[2].status == 429
        assert events[0].attempt_id != events[4].attempt_id
        assert all(b"private rejection" not in e.body for e in events)
        events = events[4:]
    assert events[0].body == requests[0].content
    assert len({e.attempt_id for e in events}) == 1
    assert b"secret" not in b"".join(e.body for e in events)
    if fail:
        assert events[-1].phase == "outcome_unknown"
    else:
        assert [e.phase for e in events] == ["prepared", "sending", "headers", "chunk", "complete"]
        assert events[-2].body == output
