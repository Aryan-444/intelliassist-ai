"""LangChain LLM provider abstraction supporting Gemini (default) and OpenAI.

Model names are strictly loaded from environment/secrets (`GEMINI_MODEL` or
`OPENAI_MODEL`) via `AppConfig` and are never hard-coded inside this module.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import AppConfig

logger = logging.getLogger(__name__)


class LLMConfigurationError(Exception):
    """Raised when an API key or required model name is missing or invalid."""


def build_chat_model(config: AppConfig, temperature: float = 0.2) -> BaseChatModel:
    """Construct a LangChain ChatModel for the configured provider.

    Args:
        config: Active `AppConfig`.
        temperature: Generation temperature.

    Returns:
        Configured LangChain `BaseChatModel`.

    Raises:
        LLMConfigurationError: If API key or model name env var is missing.
    """
    provider = config.llm_provider
    api_key = config.active_api_key()
    model_name = config.active_model_name()

    if provider == "gemini":
        if not api_key:
            raise LLMConfigurationError(
                "No Google Gemini API key found. Set `GOOGLE_API_KEY` in `.env` or "
                "Streamlit Secrets (or switch provider to OpenAI in the sidebar)."
            )
        if not model_name:
            raise LLMConfigurationError(
                "No Gemini model name configured. Set `GEMINI_MODEL` in `.env` or "
                "Streamlit Secrets (check https://ai.google.dev/gemini-api/docs/models for current IDs)."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: PLC0415

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
        )

    if provider == "openai":
        if not api_key:
            raise LLMConfigurationError(
                "No OpenAI API key found. Set `OPENAI_API_KEY` in `.env` or "
                "Streamlit Secrets (or switch provider to Gemini in the sidebar)."
            )
        if not model_name:
            raise LLMConfigurationError(
                "No OpenAI model name configured. Set `OPENAI_MODEL` in `.env` or "
                "Streamlit Secrets (check https://platform.openai.com/docs/models for current IDs)."
            )
        from langchain_openai import ChatOpenAI  # noqa: PLC0415

        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            temperature=temperature,
        )

    raise LLMConfigurationError(f"Unsupported LLM provider: {provider}")


def invoke_llm(
    model: BaseChatModel,
    system_prompt: str,
    user_prompt: str,
) -> str:
    """Invoke a LangChain chat model with system + human messages and return text."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    response: Any = model.invoke(messages)
    content = getattr(response, "content", response)
    if isinstance(content, list):
        # Some Gemini responses return content parts as list[dict|str]
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content).strip()
