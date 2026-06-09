"""Provider registry and factory."""

from llmrelay.base import Provider

_PROVIDER_NAMES = ("anthropic", "google")


def create_provider(
    provider: str, model: str | None = None, api_key: str | None = None
) -> Provider:
    """Instantiate a provider by name.

    SDK imports happen lazily so each provider's dependency stays optional.
    """
    if provider == "anthropic":
        from llmrelay.providers.anthropic import AnthropicProvider

        return AnthropicProvider(model=model, api_key=api_key)
    if provider == "google":
        from llmrelay.providers.google import GoogleProvider

        return GoogleProvider(model=model, api_key=api_key)
    supported = ", ".join(_PROVIDER_NAMES)
    raise ValueError(f"Unsupported provider: {provider!r}. Supported: {supported}")
