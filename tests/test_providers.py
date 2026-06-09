from decimal import Decimal

import pytest

from llmrelay.pricing import estimate_cost
from llmrelay.providers.anthropic import AnthropicProvider, supports_temperature
from llmrelay.providers.google import GoogleProvider, extract_json
from llmrelay.types import ImageContent, TextContent


class TestExtractJson:
    def test_plain_json(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_markdown_fenced(self):
        text = '```json\n{"a": 1}\n```'
        assert extract_json(text) == {"a": 1}

    def test_json_embedded_in_prose(self):
        text = 'Here is the result:\n{"a": 1, "b": {"c": 2}}\nDone.'
        assert extract_json(text) == {"a": 1, "b": {"c": 2}}

    def test_unparseable_raises(self):
        with pytest.raises(ValueError, match="Could not extract JSON"):
            extract_json("no json here at all")


class TestPricing:
    def test_known_model(self):
        # claude-opus-4-8: $5/1M input, $25/1M output
        cost = estimate_cost("anthropic", "claude-opus-4-8", 1_000_000, 1_000_000)
        assert cost == Decimal("30.00")

    def test_unknown_model_is_zero(self):
        assert estimate_cost("anthropic", "claude-future-9", 1_000_000, 0) == Decimal("0")

    def test_unknown_provider_is_zero(self):
        assert estimate_cost("openai", "gpt-5", 1_000_000, 0) == Decimal("0")


class TestTemperatureGate:
    def test_legacy_models_accept_temperature(self):
        assert supports_temperature("claude-sonnet-4-6")
        assert supports_temperature("claude-opus-4-6")
        assert supports_temperature("claude-haiku-4-5")

    def test_modern_models_reject_temperature(self):
        assert not supports_temperature("claude-opus-4-7")
        assert not supports_temperature("claude-opus-4-8")
        assert not supports_temperature("claude-fable-5")


class TestAnthropicProvider:
    def test_requires_api_key(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        with pytest.raises(ValueError, match="API key missing"):
            AnthropicProvider()

    def test_content_conversion(self):
        provider = AnthropicProvider(api_key="test-key")
        blocks = provider._convert_content(
            [TextContent(text="hi"), ImageContent(data="aGk=", media_type="image/png")]
        )
        assert blocks[0] == {"type": "text", "text": "hi"}
        assert blocks[1]["type"] == "image"
        assert blocks[1]["source"]["media_type"] == "image/png"

    def test_default_temperature_omitted_on_modern_models(self):
        provider = AnthropicProvider(model="claude-opus-4-8", api_key="test-key")
        assert provider.default_temperature() is None

        legacy = AnthropicProvider(model="claude-sonnet-4-6", api_key="test-key")
        assert legacy.default_temperature() == 0.0


class TestGoogleProvider:
    def test_requires_api_key(self, monkeypatch):
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        with pytest.raises(ValueError, match="API key missing"):
            GoogleProvider()

    def test_thinking_model_default_temperature(self):
        provider = GoogleProvider(model="gemini-2.5-pro", api_key="test-key")
        assert provider.default_temperature() == 1.0

        flash = GoogleProvider(model="gemini-2.5-flash", api_key="test-key")
        assert flash.default_temperature() == 0.0


class TestThinkingConfig:
    def test_per_family_config(self):
        from google.genai import types

        from llmrelay.providers.google import _thinking_config_for

        assert _thinking_config_for("gemini-2.5-flash").thinking_budget == 0
        assert _thinking_config_for("gemini-2.5-pro").thinking_budget == -1
        assert (
            _thinking_config_for("gemini-3-flash-preview").thinking_level == types.ThinkingLevel.LOW
        )
        # Unknown future family fails toward the modern config
        assert _thinking_config_for("gemini-4-pro").thinking_level == types.ThinkingLevel.LOW
