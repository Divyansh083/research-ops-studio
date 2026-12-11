"""Switch to another model when one runs out of tokens.

Groq gives every model its own allowance (tokens and requests, per minute and
per day). ``FallbackLLM`` tries the configured models in order on every call,
so a limit hit at the start of a run or halfway through it only moves the next
step to another model instead of failing the run.
"""
from __future__ import annotations

import functools
import logging
import re
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import groq
from langchain_core.messages import BaseMessage, HumanMessage

logger = logging.getLogger(__name__)

# Cooldowns (seconds) for failures where Groq does not say how long to wait.
DEFAULT_RATE_LIMIT_COOLDOWN = 30.0
TRANSIENT_COOLDOWN = 5.0
UNAVAILABLE_COOLDOWN = 3600.0
# How often a prompt every model calls too large is shortened before giving up.
MAX_PROMPT_SHRINKS = 3
_CUT_NOTE = "\n\n[... {n} characters cut to fit the model's token limit ...]\n\n"


class LLMUnavailableError(RuntimeError):
    """Every configured model refused the request."""


@dataclass(frozen=True)
class Failure:
    # rate_limit | too_large | unavailable | transient | rejected
    kind: str
    reason: str
    cooldown: float = 0.0
    # For too_large: allowed size / requested size.
    ratio: float = 0.6


def parse_wait_seconds(text: str) -> float | None:
    """Read Groq's "Please try again in 1h2m3.5s" / "in 250ms"."""
    match = re.search(r"try again in ((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", text)
    if not match:
        return None
    units = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
    return sum(
        float(value) * units[unit]
        for value, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", match.group(1))
    )


def _retry_after(exc: groq.APIStatusError, text: str) -> float:
    waits = [parse_wait_seconds(text)]
    try:
        waits.append(float(exc.response.headers.get("retry-after", "")))
    except (TypeError, ValueError):
        pass
    known = [wait for wait in waits if wait is not None]
    return max([1.0, *known]) if known else DEFAULT_RATE_LIMIT_COOLDOWN


def classify_failure(exc: Exception) -> Failure | None:
    """Decide what an exception means for the model; None = not the model's fault."""
    if isinstance(exc, groq.APIConnectionError):  # includes timeouts
        return Failure("transient", "could not be reached", TRANSIENT_COOLDOWN)
    if not isinstance(exc, groq.APIStatusError):
        return None

    text = str(exc)
    status = exc.status_code
    if status == 401:
        return None  # a bad API key fails on every model
    if status == 413 or "context_length_exceeded" in text:
        sizes = re.search(r"Limit (\d+), Requested (\d+)", text)
        ratio = int(sizes.group(1)) / int(sizes.group(2)) if sizes and int(sizes.group(2)) else 0.6
        return Failure("too_large", "request too large for its token limit", ratio=min(ratio, 0.95))
    if status == 429:
        period = re.search(r"(tokens|requests) per (minute|hour|day)", text)
        what = f"{period.group(1)}-per-{period.group(2)}" if period else "rate"
        return Failure("rate_limit", f"{what} limit reached", _retry_after(exc, text))
    if status in (403, 404) or "model_decommissioned" in text:
        return Failure("unavailable", "not available to this API key", UNAVAILABLE_COOLDOWN)
    if status >= 500 or status in (408, 409):
        return Failure("transient", "temporarily unavailable", TRANSIENT_COOLDOWN)
    return Failure("rejected", f"rejected the request (HTTP {status})")


def shrink_messages(messages: Sequence[BaseMessage], max_chars: int) -> list[BaseMessage]:
    """Cut the middle of the longest messages until all fit in *max_chars*.

    The start (the task) and the end (the latest error or feedback) survive.
    """
    result = list(messages)
    for _ in range(len(result)):
        excess = sum(len(str(m.content)) for m in result) - max_chars
        if excess <= 0:
            break
        index = max(range(len(result)), key=lambda i: len(str(result[i].content)))
        text = str(result[index].content)
        keep = max(len(text) - excess - len(_CUT_NOTE) - 8, 400)
        if keep >= len(text):
            break
        head = int(keep * 0.7)
        tail = keep - head
        cut = text[:head] + _CUT_NOTE.format(n=len(text) - keep) + text[-tail:]
        result[index] = result[index].model_copy(update={"content": cut})
    return result


# --- What happened during the current graph node, for its agent log ---

_events: ContextVar[list[str] | None] = ContextVar("llm_fallback_events", default=None)


def _record_event(text: str) -> None:
    events = _events.get()
    if events is not None and text not in events:
        events.append(text)


def log_model_switches(node: Callable[..., dict]) -> Callable[..., dict]:
    """Add a line to the node's agent_log for every model switch inside it."""

    @functools.wraps(node)
    def wrapper(*args: Any, **kwargs: Any) -> dict:
        token = _events.set([])
        try:
            result = node(*args, **kwargs)
            events = _events.get() or []
        finally:
            _events.reset(token)
        if events and isinstance(result, dict):
            result = {**result, "agent_log": [*events, *result.get("agent_log", [])]}
        return result

    return wrapper


class _Model:
    def __init__(self, name: str, client: Any) -> None:
        self.name = name
        self.client = client
        self.blocked_until = 0.0
        self.failure: Failure | None = None


class FallbackLLM:
    """Drop-in for a chat model's ``invoke`` that moves on when a model is spent.

    A model that hit a limit is skipped until the wait Groq asked for is over,
    then preferred again. Shared by all runs, so state changes are locked.
    """

    def __init__(
        self,
        clients: Sequence[tuple[str, Any]],
        *,
        max_wait: float = 75.0,
        max_retries: int = 2,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not clients:
            raise ValueError("At least one model is required")
        self._models = [_Model(name, client) for name, client in clients]
        self._max_wait = max_wait
        self._max_retries = max_retries
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()

    @property
    def model_names(self) -> list[str]:
        return [model.name for model in self._models]

    def invoke(
        self,
        messages: str | Sequence[BaseMessage],
        *,
        allow_wait: bool = True,
        **kwargs: Any,
    ) -> Any:
        prompt: list[BaseMessage] = (
            [HumanMessage(content=messages)] if isinstance(messages, str) else list(messages)
        )
        deadline = self._clock() + (self._max_wait if allow_wait else 0.0)
        shrinks = 0
        transient_rounds = 0

        while True:
            failures: dict[str, Failure] = {}
            last_error: Exception | None = None
            for model in self._models:
                failure = self._cooling_down(model)
                if failure is None:
                    try:
                        response = model.client.invoke(prompt, **kwargs)
                    except Exception as exc:
                        failure = classify_failure(exc)
                        if failure is None:
                            raise
                        last_error = exc
                        self._block(model, failure)
                    else:
                        self._report_switch(model, failures)
                        return _without_thinking(response)
                failures[model.name] = failure

            kinds = {failure.kind for failure in failures.values()}

            # Waiting never makes a request smaller; shortening it does.
            if "too_large" in kinds and shrinks < MAX_PROMPT_SHRINKS:
                ratio = min(f.ratio for f in failures.values() if f.kind == "too_large")
                size = sum(len(str(message.content)) for message in prompt)
                shorter = shrink_messages(prompt, int(size * ratio * 0.9))
                if sum(len(str(message.content)) for message in shorter) < size:
                    shrinks += 1
                    prompt = shorter
                    _record_event("LLM: prompt shortened to fit the models' token limits")
                    continue

            if kinds == {"rejected"} and last_error is not None:
                raise last_error

            if kinds <= {"transient", "unavailable"}:
                transient_rounds += 1
            wait = self._seconds_until_available()
            if (
                wait is None
                or transient_rounds > self._max_retries
                or self._clock() + wait > deadline
            ):
                raise LLMUnavailableError(self._summary(failures, wait)) from last_error
            _record_event(f"LLM: every model was at its limit; waited {max(round(wait), 1)}s")
            self._sleep(wait)

    def _cooling_down(self, model: _Model) -> Failure | None:
        with self._lock:
            return model.failure if model.blocked_until > self._clock() else None

    def _block(self, model: _Model, failure: Failure) -> None:
        logger.warning("Model %s %s", model.name, failure.reason)
        if failure.cooldown <= 0:
            return
        with self._lock:
            model.failure = failure
            model.blocked_until = max(model.blocked_until, self._clock() + failure.cooldown)

    def _seconds_until_available(self) -> float | None:
        """Seconds until a blocked model may be tried again (None: none is blocked)."""
        now = self._clock()
        with self._lock:
            waits = [m.blocked_until - now for m in self._models if m.blocked_until > now]
        return min(waits) + 0.25 if waits else None

    def _report_switch(self, used: _Model, failures: dict[str, Failure]) -> None:
        if not failures:
            return
        skipped = "; ".join(f"{name}: {failure.reason}" for name, failure in failures.items())
        logger.info("Using %s (%s)", used.name, skipped)
        _record_event(f"LLM switched to {used.name} ({skipped})")

    @staticmethod
    def _summary(failures: dict[str, Failure], wait: float | None) -> str:
        details = "; ".join(f"{name}: {failure.reason}" for name, failure in failures.items())
        again = f" Try again in about {_format_wait(wait)}." if wait is not None else ""
        return f"No language model is available right now ({details}).{again}"


def _format_wait(seconds: float) -> str:
    if seconds < 90:
        return f"{max(round(seconds), 1)} seconds"
    if seconds < 5400:
        return f"{round(seconds / 60)} minutes"
    return f"{seconds / 3600:.1f} hours"


def _without_thinking(response: Any) -> Any:
    """Some models put their reasoning in the reply as <think>...</think>."""
    content = getattr(response, "content", None)
    if isinstance(content, str) and content.lstrip().startswith("<think>"):
        _, closed, answer = content.partition("</think>")
        response.content = answer.lstrip() if closed else ""
    return response
