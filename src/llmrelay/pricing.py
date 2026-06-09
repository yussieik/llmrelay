"""Built-in pricing tables (USD per 1M tokens) for cost estimation.

Prices drift; treat ``estimated_cost_usd`` as an estimate. Unknown models
report a cost of 0 rather than guessing from a different model's rate.
"""

from decimal import Decimal

# (input $/1M, output $/1M) — as of 2026-06
ANTHROPIC_PRICING: dict[str, tuple[Decimal, Decimal]] = {
    "claude-fable-5": (Decimal("10.00"), Decimal("50.00")),
    "claude-opus-4-8": (Decimal("5.00"), Decimal("25.00")),
    "claude-opus-4-7": (Decimal("5.00"), Decimal("25.00")),
    "claude-opus-4-6": (Decimal("5.00"), Decimal("25.00")),
    "claude-sonnet-4-6": (Decimal("3.00"), Decimal("15.00")),
    "claude-haiku-4-5": (Decimal("1.00"), Decimal("5.00")),
}

GOOGLE_PRICING: dict[str, tuple[Decimal, Decimal]] = {
    "gemini-2.5-pro": (Decimal("1.25"), Decimal("10.00")),
    "gemini-2.5-flash": (Decimal("0.15"), Decimal("0.60")),
    "gemini-2.0-flash": (Decimal("0.10"), Decimal("0.40")),
    "gemini-3-pro-preview": (Decimal("1.25"), Decimal("10.00")),
    "gemini-3-flash-preview": (Decimal("0.15"), Decimal("0.60")),
    "gemini-3.5-flash": (Decimal("0.15"), Decimal("0.60")),
}

_TABLES: dict[str, dict[str, tuple[Decimal, Decimal]]] = {
    "anthropic": ANTHROPIC_PRICING,
    "google": GOOGLE_PRICING,
}

_ONE_MILLION = Decimal("1000000")


def estimate_cost(provider: str, model: str, input_tokens: int, output_tokens: int) -> Decimal:
    """Estimate USD cost for a completion. Returns 0 for unknown provider/model."""
    pricing = _TABLES.get(provider, {}).get(model)
    if pricing is None:
        return Decimal("0")
    input_rate, output_rate = pricing
    return (Decimal(input_tokens) / _ONE_MILLION) * input_rate + (
        Decimal(output_tokens) / _ONE_MILLION
    ) * output_rate
