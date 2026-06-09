from decimal import Decimal

import pytest
from pydantic import BaseModel

from llmrelay import (
    AllProvidersFailedError,
    ContentBlock,
    Provider,
    ProviderConfig,
    Router,
    TextContent,
    Usage,
)


class Summary(BaseModel):
    title: str
    key_points: list[str]


def make_usage(provider: str, model: str) -> Usage:
    return Usage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        estimated_cost_usd=Decimal("0.001"),
        model=model,
        provider=provider,
    )


class FakeProvider(Provider):
    def __init__(self, name: str, *, fail: bool = False) -> None:
        self._name = name
        self._fail = fail
        self.calls: list[list[ContentBlock]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return f"{self._name}-model"

    async def complete_structured(
        self, content, schema, system_prompt, temperature=None, max_tokens=4096
    ):
        self.calls.append(content)
        if self._fail:
            raise RuntimeError(f"{self._name} is down")
        return schema(title=f"from {self._name}", key_points=["a", "b"]), make_usage(
            self._name, self.model
        )


async def test_primary_success_skips_fallback():
    primary = FakeProvider("p1")
    fallback = FakeProvider("p2")
    router = Router([primary, fallback])

    result = await router.complete_structured("doc text", Summary, "Summarize.")

    assert result.output.title == "from p1"
    assert result.usage.provider == "p1"
    assert result.failures == []
    assert len(fallback.calls) == 0


async def test_fallback_on_primary_failure():
    primary = FakeProvider("p1", fail=True)
    fallback = FakeProvider("p2")
    router = Router([primary, fallback])

    result = await router.complete_structured("doc text", Summary, "Summarize.")

    assert result.output.title == "from p2"
    assert len(result.failures) == 1
    assert result.failures[0].provider == "p1"
    assert isinstance(result.failures[0].error, RuntimeError)


async def test_all_providers_fail():
    router = Router([FakeProvider("p1", fail=True), FakeProvider("p2", fail=True)])

    with pytest.raises(AllProvidersFailedError) as exc_info:
        await router.complete_structured("doc text", Summary, "Summarize.")

    assert len(exc_info.value.failures) == 2
    assert "p1" in str(exc_info.value)
    assert "p2" in str(exc_info.value)


async def test_string_content_wrapped_as_text_block():
    provider = FakeProvider("p1")
    router = Router([provider])

    await router.complete_structured("hello", Summary, "Summarize.")

    assert provider.calls[0] == [TextContent(text="hello")]


def test_empty_chain_rejected():
    with pytest.raises(ValueError, match="at least one provider"):
        Router([])


def test_unknown_provider_rejected():
    with pytest.raises(ValueError, match="Unsupported provider"):
        Router([ProviderConfig("openai")])
