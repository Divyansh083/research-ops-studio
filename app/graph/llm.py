from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings
from app.graph.model_fallback import FallbackLLM, LLMUnavailableError, shrink_messages

CONTINUE_INSTRUCTION = (
    "Your previous reply was cut off by the length limit. Continue exactly where "
    "you stopped. Do not repeat anything you already wrote and do not restart "
    "the document."
)

# Conservative: English prose runs about 4 characters a token; Markdown, URLs
# and code run lower. Overestimating only trims a little more evidence.
CHARS_PER_TOKEN = 3.5
# Per-message overhead of the chat format, plus slack for the estimate.
_MESSAGE_OVERHEAD_TOKENS = 8
_SAFETY_TOKENS = 200
# A reply allowance below this is not worth a request (reasoning models spend
# part of it on hidden reasoning).
MIN_REPLY_TOKENS = 1024
# What long-form writers (summariser, synthesiser) keep free for the reply when
# they trim their evidence.
REPORT_REPLY_TOKENS = 4000
# How much of a cut-off reply is sent back when asking the model to go on.
CONTINUE_TAIL_CHARS = 4000


@lru_cache(maxsize=1)
def get_llm() -> FallbackLLM:
    """The configured models behind one ``invoke`` (see app/graph/model_fallback.py)."""
    clients = [
        (
            name,
            ChatGroq(
                model=name,
                api_key=settings.groq_api_key,
                temperature=settings.llm_temperature,
                # The old hard-coded 2000 cut reports off mid-sentence; reasoning
                # models also spend part of this on hidden reasoning tokens.
                max_tokens=settings.llm_max_tokens,
                timeout=settings.llm_timeout,
                # The SDK would sit out a rate limit before reporting it.
                # FallbackLLM moves to the next model instead.
                max_retries=0,
            ),
        )
        for name in settings.llm_models
    ]
    return FallbackLLM(
        clients,
        max_wait=settings.llm_fallback_max_wait,
        max_retries=settings.llm_max_retries,
    )


def estimate_tokens(content: str | Sequence[BaseMessage]) -> int:
    if isinstance(content, str):
        return math.ceil(len(content) / CHARS_PER_TOKEN)
    return sum(
        estimate_tokens(str(message.content)) + _MESSAGE_OVERHEAD_TOKENS
        for message in content
    )


def prompt_char_budget(reply_tokens: int = REPORT_REPLY_TOKENS) -> int | None:
    """Characters a prompt may use so that *reply_tokens* still fit in one request.

    None when LLM_REQUEST_TOKEN_LIMIT is 0 (no per-request limit).
    """
    limit = settings.llm_request_token_limit
    if limit <= 0:
        return None
    tokens = limit - min(reply_tokens, limit // 2) - _SAFETY_TOKENS
    return max(int(tokens * CHARS_PER_TOKEN), 0)


def reply_token_budget(messages: Sequence[BaseMessage]) -> int | None:
    """max_tokens for one request: LLM_MAX_TOKENS, lowered so prompt + reply fit."""
    limit = settings.llm_request_token_limit
    if limit <= 0:
        return None
    room = limit - estimate_tokens(messages) - _SAFETY_TOKENS
    return min(settings.llm_max_tokens, room)


def finish_reason(response: Any) -> str | None:
    metadata = getattr(response, "response_metadata", None)
    if isinstance(metadata, dict):
        reason = metadata.get("finish_reason")
        return reason if isinstance(reason, str) else None
    return None


def invoke_bounded(
    llm: Any,
    messages: str | Sequence[BaseMessage],
    *,
    allow_wait: bool = True,
) -> Any:
    """One request kept under LLM_REQUEST_TOKEN_LIMIT.

    An oversized prompt is shortened, and the reply allowance is what is left.
    allow_wait=False fails at once when every model is at its limit, for calls
    the run can do without.
    """
    prompt = [HumanMessage(content=messages)] if isinstance(messages, str) else list(messages)
    options: dict[str, Any] = {}
    if isinstance(llm, FallbackLLM):
        options["allow_wait"] = allow_wait
    budget = reply_token_budget(prompt)
    if budget is not None:
        if budget < MIN_REPLY_TOKENS:
            prompt = shrink_messages(prompt, prompt_char_budget() or 0)
            budget = max(reply_token_budget(prompt) or 0, MIN_REPLY_TOKENS)
        options["max_tokens"] = budget
    return llm.invoke(prompt, **options)


def _continuation_prompt(messages: Sequence[BaseMessage], text: str) -> list[BaseMessage]:
    """The original request plus the end of the cut-off reply.

    Resending everything left no room for the continuation itself, so a long
    reply goes back as its section headings and last part.
    """
    written = text
    if len(text) > CONTINUE_TAIL_CHARS:
        headings = re.findall(r"^#{1,4} .+$", text, flags=re.MULTILINE)
        outline = "; ".join(h.lstrip("# ").strip() for h in headings) or "the opening part"
        written = f"[Already written, omitted here: {outline}]\n\n{text[-CONTINUE_TAIL_CHARS:]}"
    follow_up: list[BaseMessage] = [
        AIMessage(content=written),
        HumanMessage(content=CONTINUE_INSTRUCTION),
    ]
    budget = prompt_char_budget()
    if budget is not None:
        budget -= sum(len(str(message.content)) for message in follow_up)
        messages = shrink_messages(messages, max(budget, 0))
    return [*messages, *follow_up]


def invoke_complete(
    llm: Any,
    messages: Sequence[BaseMessage],
    *,
    max_continuations: int = 2,
) -> str:
    """Invoke *llm* and, while the reply stopped at the token limit, ask it to go on.

    Returns the concatenated text. Long reports otherwise ended mid-sentence,
    and the quality gate then scored the truncated draft as incomplete.
    """
    response = invoke_bounded(llm, messages)
    text = str(response.content)
    for _ in range(max_continuations):
        if finish_reason(response) != "length":
            break
        try:
            response = invoke_bounded(
                llm, _continuation_prompt(messages, text) if text else messages
            )
        except LLMUnavailableError:
            if text:
                break  # most of a report beats none
            raise
        text += str(response.content)
    return text


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model
    )
