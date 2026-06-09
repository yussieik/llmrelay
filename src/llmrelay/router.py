"""Router: an ordered chain of providers with automatic fallback."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel

from llmrelay.base import Provider
from llmrelay.errors import AllProvidersFailedError
from llmrelay.providers import create_provider
from llmrelay.types import ContentBlock, ProviderFailure, RelayResult, TextContent

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


@dataclass
class ProviderConfig:
    """Configuration for one provider in the fallback chain.

    Args:
        provider: Provider name ('anthropic' or 'google').
        model: Model override; each provider has a sensible default.
        api_key: API key; falls back to ANTHROPIC_API_KEY / GOOGLE_API_KEY.
    """

    provider: str
    model: str | None = None
    api_key: str | None = None


class Router:
    """Tries each provider in order until one succeeds.

    Providers are instantiated eagerly so misconfiguration (missing SDK,
    missing API key, unknown provider name) fails at construction time,
    not on the first request.
    """

    def __init__(self, providers: Sequence[ProviderConfig | Provider]) -> None:
        if not providers:
            raise ValueError("Router requires at least one provider")
        self._providers: list[Provider] = [
            p if isinstance(p, Provider) else create_provider(p.provider, p.model, p.api_key)
            for p in providers
        ]

    @property
    def providers(self) -> list[Provider]:
        return list(self._providers)

    async def complete_structured(
        self,
        content: str | list[ContentBlock],
        schema: type[T],
        system_prompt: str,
        temperature: float | None = None,
        max_tokens: int = 4096,
    ) -> RelayResult[T]:
        """Run a structured completion through the fallback chain.

        Args:
            content: A plain string (wrapped as a single text block) or a
                list of text/image content blocks.
            schema: Pydantic model class the output is validated against.
            system_prompt: System prompt for the request.
            temperature: Sampling temperature; ``None`` lets each provider
                pick its model-appropriate default.
            max_tokens: Maximum tokens in the response.

        Returns:
            RelayResult with the validated output, the answering provider's
            usage, and any failures from providers tried earlier.

        Raises:
            AllProvidersFailedError: Every provider in the chain failed.
        """
        blocks: list[ContentBlock] = (
            [TextContent(text=content)] if isinstance(content, str) else list(content)
        )

        failures: list[ProviderFailure] = []
        for provider in self._providers:
            try:
                output, usage = await provider.complete_structured(
                    content=blocks,
                    schema=schema,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return RelayResult(output=output, usage=usage, failures=failures)
            except Exception as e:
                logger.warning(
                    "provider failed, trying next",
                    extra={"provider": provider.name, "model": provider.model, "error": str(e)},
                )
                failures.append(
                    ProviderFailure(provider=provider.name, model=provider.model, error=e)
                )

        raise AllProvidersFailedError(failures)
