"""Core data types: content blocks, usage accounting, and results."""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass
class TextContent:
    """Text content block for LLM input."""

    text: str


@dataclass
class ImageContent:
    """Image content block for LLM input (base64 encoded)."""

    data: str  # Base64 encoded image data
    media_type: str  # e.g., "image/png", "image/jpeg"


ContentBlock = TextContent | ImageContent


@dataclass
class Usage:
    """Token usage and estimated cost for a single completion."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: Decimal
    model: str
    provider: str


@dataclass
class ProviderFailure:
    """A provider that was tried and failed before the chain succeeded (or exhausted)."""

    provider: str
    model: str
    error: Exception


@dataclass
class RelayResult(Generic[T]):
    """Successful structured completion, with the usage of the provider that answered."""

    output: T
    usage: Usage
    failures: list[ProviderFailure] = field(default_factory=list)
