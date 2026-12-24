"""Observe actual SDK submissions and the terminal result, excluding queue URLs."""

import inspect
import logging
from uuid import uuid4

import httpx

from ..dispatch_observation import _BodyCapture, observing_dispatch


async def subscribe(sdk, key, endpoint, arguments):
    if not observing_dispatch():
        return await sdk.subscribe_async(endpoint, arguments=arguments)

    # Never install hooks on the process-wide client. The SDK caches its
    # authenticated HTTP client on the individual instance.
    client = sdk.AsyncClient(key=key)
    http = client._client
    if inspect.isawaitable(http):
        http = await http
    current = None
    last = None

    async def sending(request):
        nonlocal current, last
        if request.method != "POST":
            return
        if current is not None:
            interrupted()
        last = None
        current = _BodyCapture(str(uuid4()), "fal", "image", endpoint, request.content)
        current.emit("sending")

    async def received(response):
        nonlocal last
        last = response

    def interrupted():
        if last is not None and last.is_error:
            current.emit("headers", status=last.status_code)
        current.emit("outcome_unknown")

    http.event_hooks["request"].append(sending)
    http.event_hooks["response"].append(received)
    try:
        result = await client.subscribe(endpoint, arguments=arguments)
        if current is not None:
            # subscribe() ends with a buffered GET of the inference result.
            # Never substitute a queue receipt or poll for the model output.
            try:
                if last is not None and last.request.method == "GET" and last.json() == result:
                    current.response(last, httpx.AsyncByteStream)
                else:
                    current.emit("interrupted")
            except Exception:
                current.emit("interrupted")
        return result
    except BaseException:
        if current is not None:
            interrupted()
        raise
    finally:
        try:
            await http.aclose()
        except Exception:
            logging.getLogger(__name__).warning("Image client cleanup failed")
