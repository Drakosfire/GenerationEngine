import httpx
import pytest

from generationengine.dispatch_observation import observe_dispatch
from generationengine.providers.fal_observation import subscribe

sdk = pytest.importorskip("fal_client")


@pytest.mark.parametrize("fail", [False, True])
async def test_observe_queue(monkeypatch, fail):
    events, requests = [], []
    output = b'{"images": [ {"url":"https://example.org/image"} ]}'

    async def fake(self, req):
        requests.append(req)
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
    assert events[0].body == requests[0].content
    assert len({e.attempt_id for e in events}) == 1
    assert b"secret" not in b"".join(e.body for e in events)
    if fail:
        assert events[-1].phase == "outcome_unknown"
    else:
        assert [e.phase for e in events] == ["prepared", "sending", "headers", "chunk", "complete"]
        assert events[-2].body == output
