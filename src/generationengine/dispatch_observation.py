"""Opt-in private body observation for guarded provider requests."""

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import monotonic
from typing import Literal

from .decision_dispatch import PreparedDecisionDispatch
from .text_dispatch import PreparedTextDispatch

Phase = Literal[
    "prepared",
    "sending",
    "known_not_sent",
    "outcome_unknown",
    "headers",
    "chunk",
    "complete",
    "interrupted",
]


@dataclass(frozen=True)
class DispatchObservation:
    attempt_id: str
    provider: str
    api_mode: str
    model: str
    phase: Phase
    elapsed_seconds: float
    body: bytes = field(default=b"", repr=False)
    status: int | None = None
    encoding: str = "identity"


Sink = Callable[[DispatchObservation], None]
_sink: ContextVar[Sink | None] = ContextVar("dispatch_observer", default=None)


@contextmanager
def observe_dispatch(sink: Sink) -> Iterator[None]:
    """Scope private observations to this context. Never substitute for authorization."""
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


def observing_dispatch() -> bool:
    return _sink.get() is not None


class _BodyCapture:
    def __init__(self, attempt_id, provider, mode, model, body):
        self.sink = _sink.get()
        self.start = monotonic()
        self.identity = attempt_id, provider, mode, model
        self.emit("prepared", body)

    def emit(self, phase: Phase, body=b"", *, status=None, encoding="identity"):
        if self.sink is None:
            return
        try:
            self.sink(
                DispatchObservation(
                    *self.identity, phase, monotonic() - self.start, bytes(body), status, encoding
                )
            )
        except (Exception, asyncio.CancelledError):
            # Never turn an observation failure into a transport retry. A
            # missing terminal event must be treated as incomplete by the owner.
            self.sink = None
        if phase in ("known_not_sent", "outcome_unknown", "complete", "interrupted"):
            self.sink = None

    def response(self, response, stream_base):
        if self.sink is None:
            return
        buffered = response.is_stream_consumed
        encoding = "identity" if buffered else response.headers.get("content-encoding", "identity")
        if encoding.lower() not in ("identity", "gzip", "br", "deflate", "zstd"):
            encoding = "unknown"
        self.emit("headers", status=response.status_code, encoding=encoding.lower())
        if buffered:
            try:
                body = response.content
            except RuntimeError:
                self.emit("interrupted")
                return
            self.emit("chunk", body)
            self.emit("complete")
            return

        stream = response.stream
        emit = self.emit

        # httpx and httpx2 require different stream base classes.
        class Tee(stream_base):
            async def __aiter__(self):
                try:
                    async for chunk in stream:
                        emit("chunk", chunk)
                        yield chunk
                except BaseException:
                    emit("interrupted")
                    raise
                else:
                    emit("complete")

            async def aclose(self):
                try:
                    emit("interrupted")
                finally:
                    await stream.aclose()

        response.stream = Tee()


class _Capture(_BodyCapture):
    def __init__(self, request: PreparedTextDispatch | PreparedDecisionDispatch):
        mode = "decision" if isinstance(request, PreparedDecisionDispatch) else request.api_mode
        super().__init__(request.attempt_id, request.provider, mode, request.model, request.body)
