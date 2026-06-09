# llmrelay

Multi-provider LLM router for Python. Define a fallback chain of providers (Claude, Gemini), send one request, and get schema-validated structured output back from the first provider that succeeds — with retries, token accounting, and cost estimation built in.

```
Router([google, anthropic]) ──▶ try google ──fail──▶ try anthropic ──▶ RelayResult
```

## Why

Production LLM features fail in boring ways: rate limits, provider outages, a model update that breaks a config. A fallback chain across *providers* (not just retries against one) keeps the feature up. llmrelay packages that pattern, plus the provider quirks you otherwise learn the hard way:

- **Structured output everywhere** — Pydantic schema in, validated model instance out. Forced tool use on Claude; JSON mode plus fence/prose salvage on Gemini.
- **Model-aware request shaping** — newer Claude models reject `temperature` (the request 400s); Gemini families need different `thinking` configs (a wrong one is a hard API error). Handled per model.
- **Transient-only retries** — rate limits, 5xx, and connection errors retry with exponential backoff; client errors fail fast to the next provider.
- **Usage + cost tracking** — every result carries token counts and an estimated USD cost.

## Install

```bash
pip install "llmrelay[all]"        # both providers
pip install "llmrelay[anthropic]"  # Claude only
pip install "llmrelay[google]"     # Gemini only
```

## Quickstart

Summarize a document, preferring the cheaper provider and falling back to the stronger one:

```python
import asyncio

from pydantic import BaseModel, Field

from llmrelay import ProviderConfig, Router


class Summary(BaseModel):
    title: str = Field(description="A short title for the document")
    key_points: list[str] = Field(description="The 3-5 most important points")
    sentiment: str = Field(description="overall tone: positive, negative, or neutral")


router = Router([
    ProviderConfig("google", model="gemini-2.5-flash"),      # primary: fast and cheap
    ProviderConfig("anthropic", model="claude-opus-4-8"),    # fallback: most capable
])

DOCUMENT = """
The city council met on Tuesday to discuss the new bicycle infrastructure plan.
After three hours of debate, members voted 7-2 to approve protected bike lanes
on the four busiest downtown corridors, with construction starting next spring.
Local business owners raised concerns about parking, which the council addressed
by adding two new garages to the plan.
"""


async def main() -> None:
    result = await router.complete_structured(
        content=DOCUMENT,
        schema=Summary,
        system_prompt="You are a careful document summarizer. Extract only what the text supports.",
    )

    print(result.output.title)
    print(result.output.key_points)
    print(f"answered by {result.usage.provider}/{result.usage.model}")
    print(f"~${result.usage.estimated_cost_usd} ({result.usage.total_tokens} tokens)")
    if result.failures:
        print(f"fell back past: {[f.provider for f in result.failures]}")


asyncio.run(main())
```

API keys come from `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY`, or pass `api_key=` on `ProviderConfig`.

## Images

Content can mix text and images (base64):

```python
import base64

from llmrelay import ImageContent, TextContent

content = [
    TextContent(text="Extract the table from this scan:"),
    ImageContent(data=base64.b64encode(scan_bytes).decode(), media_type="image/png"),
]
result = await router.complete_structured(content=content, schema=MyTable, system_prompt="...")
```

## Error handling

If every provider in the chain fails, `AllProvidersFailedError` is raised with one `ProviderFailure` per attempt:

```python
from llmrelay import AllProvidersFailedError

try:
    result = await router.complete_structured(...)
except AllProvidersFailedError as e:
    for failure in e.failures:
        print(failure.provider, failure.model, failure.error)
```

## Custom providers

Subclass `Provider` and pass instances directly to `Router`:

```python
from llmrelay import Provider, Router

class MyProvider(Provider):
    @property
    def name(self) -> str: ...
    @property
    def model(self) -> str: ...
    async def complete_structured(self, content, schema, system_prompt, temperature=None, max_tokens=4096): ...

router = Router([MyProvider(), ProviderConfig("anthropic")])
```

## Notes

- Cost figures use a built-in pricing table (USD per 1M tokens). Unknown models report `0` rather than guessing — check `Usage.estimated_cost_usd` accordingly.
- `temperature=None` (the default) lets each provider pick a model-appropriate value: `0.0` for deterministic extraction, `1.0` for Gemini 2.5 Pro (per Google's guidance for thinking models), omitted entirely for Claude models that reject the parameter.

## License

MIT
