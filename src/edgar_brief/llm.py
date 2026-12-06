"""Chat model construction.

The default is an open-weight model served on Groq's free tier. Any
other LangChain provider can be selected with ``LLM_PROVIDER`` and
``LLM_MODEL`` without touching the agent code.
"""

from __future__ import annotations

import os
import re
from typing import Any

from langchain_core.language_models import BaseChatModel

from edgar_brief.config import Settings


class MissingCredentialsError(RuntimeError):
    """Raised when the selected LLM provider has no credentials."""


# provider -> (environment variable, where to get a key)
_API_KEYS: dict[str, tuple[str, str]] = {
    "groq": ("GROQ_API_KEY", "https://console.groq.com/keys"),
}


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Create the chat model described by ``settings``.

    Args:
        settings: Supplies provider, model id, and generation limits.

    Returns:
        A LangChain chat model that supports tool calling.

    Raises:
        MissingCredentialsError: If the provider's API key is not set.
    """
    if settings.llm_provider == "huggingface":
        return _build_huggingface_model(settings)

    if settings.llm_provider in _API_KEYS:
        variable, url = _API_KEYS[settings.llm_provider]
        if not os.environ.get(variable):
            raise MissingCredentialsError(
                f"{variable} is not set. Create a free key at {url} and "
                f"add {variable}=... to .env."
            )

    # Imported lazily: each provider is a separate optional package.
    from langchain.chat_models import init_chat_model

    extra: dict[str, Any] = {}
    if settings.llm_provider == "groq" and settings.llm_reasoning_effort:
        # Hidden reasoning counts against the reply allowance so
        # research steps here are simple enough for a low setting.
        extra["reasoning_effort"] = settings.llm_reasoning_effort
    return init_chat_model(
        settings.llm_model,
        model_provider=settings.llm_provider,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        # Free tiers throttle per minute soretry instead of
        # failing the brief.
        max_retries=settings.llm_max_retries,
        **extra,
    )


def _build_huggingface_model(settings: Settings) -> BaseChatModel:
    """Create a chat model backed by Hugging Face Inference Providers."""
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

    class AgentChatHuggingFace(ChatHuggingFace):
        """``ChatHuggingFace`` that can be told "you must call a tool".

        LangChain's agent asks the model to call *some* tool on every
        turn (``tool_choice="any"``) so that the final answer always
        arrives as a structured tool call. The stock class only accepts
        ``tool_choice`` when exactly one tool is bound and raises
        otherwise. The underlying OpenAI-compatible API does support
        the request, as ``tool_choice="required"``, so this subclass
        translates it instead of raising.
        """

        def bind_tools(
            self,
            tools: Any,
            *,
            tool_choice: Any = None,
            **kwargs: Any,
        ) -> Any:
            if not tool_choice or len(tools) == 1:
                return super().bind_tools(
                    tools, tool_choice=tool_choice, **kwargs
                )
            if tool_choice in ("any", True):
                tool_choice = "required"
            formatted = [convert_to_openai_tool(tool) for tool in tools]
            return self.bind(
                tools=formatted, tool_choice=tool_choice, **kwargs
            )

    if not settings.hf_token:
        raise MissingCredentialsError(
            "HF_TOKEN is not set. Create a free token at "
            "https://huggingface.co/settings/tokens with permission to "
            "call Inference Providers, then add HF_TOKEN=... to .env."
        )
    endpoint = HuggingFaceEndpoint(
        repo_id=settings.llm_model,
        provider="auto",
        max_new_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        huggingfacehub_api_token=settings.hf_token,
    )
    return AgentChatHuggingFace(llm=endpoint)


def explain_llm_error(error: Exception, model: str) -> str | None:
    """Turn a provider error into advice a user can act on.

    Free tiers fail in a few predictable ways (daily allowance used up,
    per-minute limit, request too large). The raw messages are long
    JSON dumps, so the common cases are translated here.

    Args:
        error: The exception raised while generating a brief.
        model: The model id that was being called.

    Returns:
        A plain-language explanation, or ``None`` if the error is not a
        recognised limit and should be shown as it is.
    """
    text = str(error)
    wait = re.search(r"try again in ([0-9hms.]+)", text)
    retry = (
        f" The provider suggests retrying in {wait.group(1)}." if wait else ""
    )
    if "tokens per day" in text or "requests per day" in text:
        return (
            f"The free daily allowance for {model} is used up. It refills "
            "gradually over 24 hours, and a full brief needs about a "
            "quarter of it. Switch to another model (each has its own "
            "allowance) or try again later." + retry
        )
    if "Request too large" in text:
        return (
            f"One request exceeded {model}'s per-minute token limit. "
            "Lower CONTEXT_TOKEN_BUDGET or LLM_MAX_TOKENS in .env, or "
            "use fewer passages per search."
        )
    if "rate_limit_exceeded" in text or "Rate limit reached" in text:
        return (
            f"{model} is rate-limited right now and the retries ran "
            "out. Wait a minute and try again." + retry
        )
    return None


def message_text(message: Any) -> str:
    """Return the plain text of a chat message.

    Message content is a string for some providers and a list of typed
    blocks for others; this hides the difference.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)
