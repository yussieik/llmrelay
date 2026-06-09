"""Exceptions raised by llmrelay."""

from llmrelay.types import ProviderFailure


class AllProvidersFailedError(Exception):
    """Every provider in the chain failed. ``failures`` holds one entry per attempt."""

    def __init__(self, failures: list[ProviderFailure]) -> None:
        self.failures = failures
        tried = ", ".join(f"{f.provider}/{f.model}" for f in failures)
        super().__init__(f"All providers failed: {tried}")
