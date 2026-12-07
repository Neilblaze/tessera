"""Exceptions raised by tessera."""

from __future__ import annotations


class TesseraError(Exception):
    """Base class for everything tessera raises on purpose."""


class JudgeError(TesseraError):
    """The judge backend failed or returned something unusable."""

    def __init__(self, message: str, *, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class RetryableJudgeError(JudgeError):
    """Worth trying again, rate limits and servers that are still loading a model."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: str = "",
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, status=status, body=body)
        self.retry_after = retry_after


class CircuitOpenError(JudgeError):
    """A circuit breaker turned the call away, the server was not called."""


class ContextOverflowError(TesseraError):
    """The prompt cannot fit in the judge's context window."""


class ContextLengthError(JudgeError):
    """The server refused the prompt as too long for its context window.

    ``limit`` is the window the server reported and ``prompt_tokens`` how long it
    counted the prompt, when it said.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: str = "",
        limit: int | None = None,
        prompt_tokens: int | None = None,
    ) -> None:
        super().__init__(message, status=status, body=body)
        self.limit = limit
        self.prompt_tokens = prompt_tokens


class GradingError(TesseraError):
    """A grade could not be produced, see the message for which criterion."""
