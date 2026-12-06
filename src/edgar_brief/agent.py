"""The LangChain agent that researches a filing and writes the brief."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRetryMiddleware,
)
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool

from edgar_brief.context import ContextBudgetMiddleware
from edgar_brief.prompts import SIGNALS_ADDENDUM, get_prompt
from edgar_brief.schemas import AccountBrief

logger = logging.getLogger(__name__)


class BriefGenerationError(RuntimeError):
    """Raised when the agent finishes without a valid structured brief."""


def is_malformed_tool_call(error: Exception) -> bool:
    """Return True for a provider error caused by an unparsable tool call."""
    text = str(error)
    return "tool_use_failed" in text or "Failed to parse tool call" in text


def repair_tool_call(
    error: Exception, tool_names: list[str]
) -> AIMessage | None:
    """Recover a usable tool call from a provider's rejection, if possible.

    When a model's tool call is slightly malformed (for example the
    tool is named ``name=AccountBrief``), the provider rejects it but
    returns the text the model generated. If that text holds complete,
    valid JSON arguments and its name clearly refers to one known tool,
    the call can be rebuilt instead of thrown away.

    Args:
        error: The exception raised by the model call.
        tool_names: Names of the tools the model was allowed to call.

    Returns:
        An ``AIMessage`` carrying the repaired tool call, or ``None`` if
        the error is of another kind or the output is not recoverable
        (for example JSON cut off mid-way).
    """
    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, dict) else {}
    generation = details.get("failed_generation")
    if not generation:
        return None
    try:
        call = json.loads(generation)
        arguments = call["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        generated_name = str(call["name"])
    except (ValueError, KeyError, TypeError):
        return None
    matches = [name for name in tool_names if name in generated_name]
    if len(matches) != 1 or not isinstance(arguments, dict):
        return None
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": matches[0],
                "args": arguments,
                "id": f"repaired_{uuid.uuid4().hex[:12]}",
            }
        ],
    )


class _ReplayModel(BaseChatModel):
    """A stand-in model that returns one prepared message.

    Passing the repaired message back through the agent's normal model
    step (instead of returning it directly) means the agent validates
    it and extracts the structured brief exactly as it would for a
    message that came from the real model.
    """

    message: AIMessage

    @property
    def _llm_type(self) -> str:
        return "replay"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ReplayModel:
        return self

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.message)])


class RepairToolCallMiddleware(AgentMiddleware):
    """Rebuild a rejected tool call from the provider's error response.

    The repaired call goes through the normal path afterwards, so its
    arguments are still validated against the tool's schema.

    Args:
        tool_names: Names of every tool the model may call, including
            the structured-output tool.
    """

    def __init__(self, tool_names: list[str]) -> None:
        super().__init__()
        self.tool_names = tool_names

    def wrap_model_call(
        self, request: Any, handler: Callable[[Any], Any]
    ) -> Any:
        """Call the model; on a malformed tool call, try to repair it."""
        try:
            return handler(request)
        except Exception as error:
            repaired = repair_tool_call(error, self.tool_names)
            if repaired is None:
                raise
            logger.warning(
                "Repaired a malformed '%s' tool call",
                repaired.tool_calls[0]["name"],
            )
            return handler(
                request.override(model=_ReplayModel(message=repaired))
            )


def build_agent(
    chat_model: BaseChatModel,
    tools: list[BaseTool],
    *,
    prompt_version: str = "v1",
    n_priorities: int = 3,
    max_searches: int = 8,
    context_token_budget: int | None = None,
) -> Any:
    """Assemble the agent graph.

    ``create_agent`` runs a loop on LangGraph: the model either calls a
    tool or returns its final answer. ``ToolStrategy`` makes the final
    answer a tool call whose arguments must validate against
    :class:`AccountBrief`, which works with any tool-calling model and
    re-prompts the model automatically when validation fails.

    Args:
        chat_model: A tool-calling chat model.
        tools: Tools from :func:`edgar_brief.tools.build_tools`.
        prompt_version: Which system prompt to use.
        n_priorities: How many priorities the brief should contain.
        max_searches: Search budget, stated to the model in the prompt.
        context_token_budget: If set, search results are cleared from
            the model's context after one turn and requests are kept
            under this many tokens (see :mod:`edgar_brief.context`).

    Returns:
        A compiled LangGraph agent.
    """
    system_prompt = get_prompt(prompt_version, "system").format(
        n_priorities=n_priorities, max_searches=max_searches
    )
    # Open models occasionally emit a malformed tool call, which the
    # provider rejects.
    # First try to repair it from the error response (free and instant)
    # If it cannot be repaired, ask the model again.
    # The first middleware in the list is the outermost.
    tool_names = [tool.name for tool in tools] + [AccountBrief.__name__]
    if "get_account_signals" in tool_names:
        system_prompt += SIGNALS_ADDENDUM
    middleware: list[Any] = [
        ModelRetryMiddleware(
            max_retries=2,
            retry_on=is_malformed_tool_call,
            on_failure="error",
            initial_delay=1.0,
        ),
        RepairToolCallMiddleware(tool_names),
    ]
    if context_token_budget:
        middleware.append(ContextBudgetMiddleware(context_token_budget))
    return create_agent(
        chat_model,
        tools,
        system_prompt=system_prompt,
        middleware=middleware,
        response_format=ToolStrategy(AccountBrief),
    )


def extract_tool_calls(messages: list[Any]) -> list[dict[str, Any]]:
    """List the tool calls the agent made, in order.

    The final structured-output call is excluded because it is the
    answer, not a research step.
    """
    calls: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            if call["name"] == AccountBrief.__name__:
                continue
            calls.append({"tool": call["name"], "args": call["args"]})
    return calls


def summarize_usage(messages: list[Any]) -> dict[str, int]:
    """Total model calls and tokens used by the agent loop."""
    usage = {"model_calls": 0, "input_tokens": 0, "output_tokens": 0}
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        usage["model_calls"] += 1
        metadata = message.usage_metadata or {}
        usage["input_tokens"] += metadata.get("input_tokens", 0)
        usage["output_tokens"] += metadata.get("output_tokens", 0)
    return usage


def run_agent(
    agent: Any, user_message: str, *, max_steps: int = 70
) -> tuple[AccountBrief, list[dict[str, Any]], dict[str, int]]:
    """Run the agent to completion.

    Args:
        agent: Agent from :func:`build_agent`.
        user_message: The research request.
        max_steps: Upper bound on graph steps, so a model that loops on
            tool calls fails fast instead of spending tokens forever.

    Returns:
        The validated brief, the trace of tool calls, and token usage.

    Raises:
        BriefGenerationError: If no structured brief was produced.
    """
    state = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config={"recursion_limit": max_steps},
    )
    brief = state.get("structured_response")
    if not isinstance(brief, AccountBrief):
        raise BriefGenerationError(
            "The model finished without returning a structured brief. "
            "Retry, or switch to a stronger tool-calling model with "
            "LLM_MODEL."
        )
    messages = state["messages"]
    return brief, extract_tool_calls(messages), summarize_usage(messages)
