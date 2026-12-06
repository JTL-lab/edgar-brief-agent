"""Keep each model request inside a fixed token budget.

Free inference tiers cap the tokens in a single request (Groq's free
tier allows 8,000 per minute for the default model, counting the reply
allowance).

Therefore, our approach here is the same one a person uses when reading a long
document: take notes, then put the pages away. The agent records useful
quotes with the ``save_evidence`` tool, and this middleware removes
search results from the context once the model has had one turn to read
them. The notes stay, so nothing the brief needs is lost.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

logger = logging.getLogger(__name__)

PASSAGE_SEPARATOR = "\n\n---\n\n"
CHARS_PER_TOKEN = 3.5  # deliberately conservative for English prose
_PASSAGE_ID = re.compile(r"\[passage_id: ([^\]]+)\]")
_TRIM_NOTE = (
    "\n\n[Further passages omitted to fit the context budget. Search "
    "again with a narrower query to see more.]"
)


def estimate_tokens(messages: list[AnyMessage]) -> int:
    """Approximate the token count of a message list from its length."""
    chars = 0
    for message in messages:
        chars += len(str(message.content))
        for call in getattr(message, "tool_calls", None) or []:
            chars += len(str(call.get("args", "")))
    return int(chars / CHARS_PER_TOKEN)


def _stub(content: str) -> str:
    """Replace search results with a one-line reminder of what was shown."""
    ids = ", ".join(_PASSAGE_ID.findall(content)) or "none"
    return (
        f"[Search results cleared to save space. Passages shown: {ids}. "
        "Evidence you saved is kept. Search again if you need this text.]"
    )


def fit_messages(
    messages: list[AnyMessage],
    *,
    token_budget: int,
    search_tool: str = "search_filing",
) -> list[AnyMessage]:
    """Return a copy of ``messages`` that fits the token budget.

    Two steps, applied in order:

    1. Search results the model has already had a turn to read (those
       that come before its most recent reply) are replaced by a short
       stub listing the passage ids.
    2. If the remaining messages still exceed the budget, the newest
       search results are shortened by dropping their lowest-ranked
       passages, one at a time.

    Other messages, including the model's own notes, are never touched.

    Args:
        messages: The conversation so far.
        token_budget: Maximum estimated tokens for the messages.
        search_tool: Name of the tool whose results may be cleared.

    Returns:
        A new list; the input list and its messages are not modified.
    """
    fitted = list(messages)
    last_reply = max(
        (i for i, m in enumerate(fitted) if isinstance(m, AIMessage)),
        default=-1,
    )

    def is_search_result(message: AnyMessage) -> bool:
        return isinstance(message, ToolMessage) and message.name == search_tool

    for index, message in enumerate(fitted[: max(last_reply, 0)]):
        if is_search_result(message) and _PASSAGE_ID.search(
            str(message.content)
        ):
            fitted[index] = message.model_copy(
                update={"content": _stub(str(message.content))}
            )

    fresh = [
        index
        for index in range(last_reply + 1, len(fitted))
        if is_search_result(fitted[index])
    ]
    while estimate_tokens(fitted) > token_budget:
        passages = {
            index: str(fitted[index].content)
            .removesuffix(_TRIM_NOTE)
            .split(PASSAGE_SEPARATOR)
            for index in fresh
        }
        longest = max(passages, key=lambda i: len(passages[i]), default=None)
        if longest is None or len(passages[longest]) <= 1:
            break  # nothing left that can safely be shortened
        shortened = PASSAGE_SEPARATOR.join(passages[longest][:-1])
        fitted[longest] = fitted[longest].model_copy(
            update={"content": shortened + _TRIM_NOTE}
        )
    return fitted


class ContextBudgetMiddleware(AgentMiddleware):
    """Agent middleware that applies :func:`fit_messages` to each request.

    Only the request sent to the model is edited. The agent's stored
    conversation keeps every search result in full, so the trace and
    the evidence check are unaffected.

    Args:
        token_budget: Maximum estimated tokens for the conversation
            messages in one request.
        search_tool: Name of the tool whose results may be cleared.
    """

    def __init__(
        self, token_budget: int, *, search_tool: str = "search_filing"
    ) -> None:
        super().__init__()
        self.token_budget = token_budget
        self.search_tool = search_tool

    def wrap_model_call(
        self, request: Any, handler: Callable[[Any], Any]
    ) -> Any:
        """Shrink the request's messages, then call the model."""
        messages = fit_messages(
            request.messages,
            token_budget=self.token_budget,
            search_tool=self.search_tool,
        )
        logger.debug(
            "Request context: about %d tokens before fitting, %d after "
            "(budget %d)",
            estimate_tokens(request.messages),
            estimate_tokens(messages),
            self.token_budget,
        )
        return handler(request.override(messages=messages))
