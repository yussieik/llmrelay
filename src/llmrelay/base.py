"""Provider protocol. Implement this class to add support for a new LLM provider."""

from abc import ABC, abstractmethod

from pydantic import BaseModel
from typing import TypeVar

from llmrelay.types import ContentBlock, Usage

T = TypeVar("T", bound=BaseModel)


class Provider(ABC):
    """Abstract base class for LLM providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name, e.g. 'anthropic' or 'google'."""
        ...

    @property
    @abstractmethod
    def model(self) -> str:
        """The model this provider instance is configured with."""
        ...

    def default_temperature(self) -> float | None:
        """Model-appropriate default temperature.

        Return ``None`` when the model does not accept a temperature
        parameter at all (the provider must then omit it from the request).
        """
        return 0.0

    @abstractmethod
    async def complete_structured(
        self,
        content: list[ContentBlock],
        schema: type[T],
        system_prompt: str,
        temperature: float | None = None,
        max_tokens: int = 4096,
    ) -> tuple[T, Usage]:
        """Run a completion that must return an instance of ``schema``.

        Args:
            content: Text and/or image blocks forming the user message.
            schema: Pydantic model class the output is validated against.
            system_prompt: System prompt for the request.
            temperature: Sampling temperature; ``None`` means use the
                model-appropriate default (or omit it for models that
                reject the parameter).
            max_tokens: Maximum tokens in the response.

        Returns:
            Tuple of (validated output, usage statistics).
        """
        ...
