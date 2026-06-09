"""Anthropic (Claude) provider.

Uses forced tool use to guarantee schema-conforming JSON output, and retries
transient errors (rate limits, 5xx, connection failures) with exponential
backoff. Client errors (400/401/403/404) fail immediately.
"""

import os
from typing import TypeVar

from pydantic import BaseModel
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from llmrelay.base import Provider
from llmrelay.pricing import estimate_cost
from llmrelay.types import ContentBlock, ImageContent, TextContent, Usage

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "claude-opus-4-8"

_TOOL_NAME = "record_output"
_TOOL_DESCRIPTION = (
    "Record the structured output extracted from the input. "
    "Fill every field according to the provided JSON schema; use null for "
    "values that cannot be determined from the input."
)

# Models that reject sampling parameters (temperature/top_p/top_k return 400).
_NO_SAMPLING_PREFIXES = ("claude-fable", "claude-opus-4-7", "claude-opus-4-8")


def supports_temperature(model: str) -> bool:
    """Whether the model accepts a ``temperature`` parameter."""
    return not model.startswith(_NO_SAMPLING_PREFIXES)


class AnthropicProvider(Provider):
    """Claude provider using the official Anthropic SDK."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        try:
            import anthropic
        except ImportError as e:
            raise ImportError(
                "anthropic is not installed. Install with: pip install 'llmrelay[anthropic]'"
            ) from e

        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise ValueError("Anthropic API key missing: pass api_key or set ANTHROPIC_API_KEY")

        self._client = anthropic.AsyncAnthropic(api_key=resolved_key, timeout=120.0)
        self._model = model or DEFAULT_MODEL

    @property
    def name(self) -> str:
        return "anthropic"

    @property
    def model(self) -> str:
        return self._model

    def default_temperature(self) -> float | None:
        return 0.0 if supports_temperature(self._model) else None

    def _convert_content(self, content: list[ContentBlock]) -> list[dict[str, object]]:
        result: list[dict[str, object]] = []
        for block in content:
            if isinstance(block, TextContent):
                result.append({"type": "text", "text": block.text})
            elif isinstance(block, ImageContent):
                result.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": block.media_type,
                            "data": block.data,
                        },
                    }
                )
        return result

    async def complete_structured(
        self,
        content: list[ContentBlock],
        schema: type[T],
        system_prompt: str,
        temperature: float | None = None,
        max_tokens: int = 4096,
    ) -> tuple[T, Usage]:
        import anthropic

        retrying = AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=30),
            retry=retry_if_exception_type(
                (
                    anthropic.RateLimitError,
                    anthropic.InternalServerError,
                    anthropic.APIConnectionError,
                )
            ),
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                return await self._complete_once(
                    content, schema, system_prompt, temperature, max_tokens
                )
        raise RuntimeError("unreachable")  # pragma: no cover — reraise=True guarantees exit above

    async def _complete_once(
        self,
        content: list[ContentBlock],
        schema: type[T],
        system_prompt: str,
        temperature: float | None,
        max_tokens: int,
    ) -> tuple[T, Usage]:
        request: dict[str, object] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": self._convert_content(content)}],
            "tools": [
                {
                    "name": _TOOL_NAME,
                    "description": _TOOL_DESCRIPTION,
                    "input_schema": schema.model_json_schema(),
                }
            ],
            "tool_choice": {"type": "tool", "name": _TOOL_NAME},
        }

        resolved_temp = temperature if temperature is not None else self.default_temperature()
        if resolved_temp is not None and supports_temperature(self._model):
            request["temperature"] = resolved_temp

        response = await self._client.messages.create(**request)  # type: ignore[arg-type]

        tool_input: object | None = None
        for block in response.content:
            if block.type == "tool_use":
                tool_input = block.input
                break
        if tool_input is None:
            raise ValueError("No tool_use block in Anthropic response")

        parsed = schema.model_validate(tool_input)

        usage = Usage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            estimated_cost_usd=estimate_cost(
                self.name, self._model, response.usage.input_tokens, response.usage.output_tokens
            ),
            model=self._model,
            provider=self.name,
        )
        return parsed, usage
