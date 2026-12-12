"""Groq LLM factory configured for OpenAI's gpt-oss-120b with strict JSON schema output."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, SecretStr

GROQ_MODEL = "openai/gpt-oss-120b"

_PROJECT_ENV = Path(__file__).resolve().parent.parent / ".env"
_PARENT_ENV = Path(__file__).resolve().parent.parent.parent / ".env"
for _env_file in (_PROJECT_ENV, _PARENT_ENV):
    if _env_file.exists():
        load_dotenv(_env_file, override=False)


class GroqStructuredChatModel(ChatGroq):
    """ChatGroq wrapper defaulting structured outputs to constrained JSON Schema."""

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel] | None = None,
        *,
        method: Literal["function_calling", "json_mode", "json_schema"] = "json_schema",
        include_raw: bool = False,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        if method == "json_schema" and strict is None:
            strict = True
        return super().with_structured_output(
            schema,
            method=method,
            include_raw=include_raw,
            strict=strict,
            **kwargs,
        )


def get_groq_api_key() -> str:
    """Resolve GROQ_API_KEY from Streamlit secrets first, then environment variables."""
    try:
        import streamlit as st

        secret_val = st.secrets.get("GROQ_API_KEY", "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


def has_groq_key() -> bool:
    """Return True when a non-empty GROQ_API_KEY is configured."""
    return bool(get_groq_api_key())


def get_groq_model(
    temperature: float = 0.0,
    max_tokens: int = 900,
    reasoning_effort: Literal["low", "medium", "high"] = "low",
) -> ChatGroq:
    """Instantiate Groq-hosted openai/gpt-oss-120b with reasoning token headroom."""
    api_key = get_groq_api_key()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to .streamlit/secrets.toml locally "
            "or App Settings -> Secrets on Streamlit Cloud."
        )
    return GroqStructuredChatModel(
        model=GROQ_MODEL,
        api_key=SecretStr(api_key),
        temperature=temperature,
        max_tokens=max_tokens + 700,
        reasoning_effort=reasoning_effort,
        max_retries=6,
    )
