"""Google (Gemini) provider.

Uses JSON response mode with the schema embedded in the system instruction,
salvages JSON from responses that mix prose with the payload (thinking
models), and configures thinking per model family — a wrong thinking config
is a hard API error, not a no-op.
"""

import base64
import json
import os
import re
from typing import TYPE_CHECKING, TypeVar

from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from llmrelay.base import Provider
from llmrelay.pricing import estimate_cost
from llmrelay.types import ContentBlock, ImageContent, TextContent, Usage

if TYPE_CHECKING:
    from google.genai import types as genai_types

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "gemini-2.5-flash"

# Gemini 2.5 Pro is a thinking model; Google recommends temperature 1.0
# (0.0 degrades reasoning quality). Everything else defaults to 0.0 for
# deterministic structured output.
_MODEL_TEMPERATURE: dict[str, float] = {
    "gemini-2.5-pro": 1.0,
}


def extract_json(text: str) -> dict[str, object]:
    """Extract a JSON object from text that may contain fences or extra prose."""
    clean = text.strip()

    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass

    if clean.startswith("```"):
        first_nl = clean.index("\n")
        clean = clean[first_nl + 1 :]
        if clean.endswith("```"):
            clean = clean[:-3].strip()
        try:
            return json.loads(clean)
        except json.JSONDecodeError:
            pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract JSON from response: {text[:200]}")


def _thinking_config_for(model: str) -> "genai_types.ThinkingConfig":
    """Build a ThinkingConfig appropriate for the model family.

    - Gemini 2.x Flash honours ``thinking_budget=0`` to disable thinking.
    - Gemini 2.5 Pro cannot disable thinking (min budget 128); ``-1`` lets
      it allocate dynamically.
    - Gemini 3.x and newer use ``thinking_level`` and cannot disable
      thinking; ``thinking_budget=0`` fails with "Budget 0 is invalid".

    The default branch is ``thinking_level`` (the forward API), so a future
    family fails toward the modern config rather than the budget=0 trap.
    """
    from google.genai import types

    if model.startswith("gemini-2") and "flash" in model:
        return types.ThinkingConfig(thinking_budget=0)
    if "2.5-pro" in model:
        return types.ThinkingConfig(thinking_budget=-1)
    return types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)


class GoogleProvider(Provider):
    """Gemini provider using the Google GenAI SDK."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        try:
            from google import genai
        except ImportError as e:
            raise ImportError(
                "google-genai is not installed. Install with: pip install 'llmrelay[google]'"
            ) from e

        resolved_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError("Google API key missing: pass api_key or set GOOGLE_API_KEY")

        self._client = genai.Client(api_key=resolved_key, http_options={"timeout": 120_000})
        self._model = model or DEFAULT_MODEL

    @property
    def name(self) -> str:
        return "google"

    @property
    def model(self) -> str:
        return self._model

    def default_temperature(self) -> float | None:
        return _MODEL_TEMPERATURE.get(self._model, 0.0)

    def _convert_content(self, content: list[ContentBlock]) -> list[object]:
        from google.genai import types

        result: list[object] = []
        for block in content:
            if isinstance(block, TextContent):
                result.append(block.text)
            elif isinstance(block, ImageContent):
                result.append(
                    types.Part.from_bytes(
                        data=base64.b64decode(block.data),
                        mime_type=block.media_type,
                    )
                )
        return result

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((ConnectionError, TimeoutError, OSError)),
        reraise=True,
    )
    async def complete_structured(
        self,
        content: list[ContentBlock],
        schema: type[T],
        system_prompt: str,
        temperature: float | None = None,
        max_tokens: int = 4096,
    ) -> tuple[T, Usage]:
        from google.genai import types

        json_schema = schema.model_json_schema()
        schema_instruction = (
            f"\n\nYou must respond with valid JSON matching this schema:\n"
            f"```json\n{json.dumps(json_schema, indent=2)}\n```\n"
            f"Only output the JSON, no other text."
        )

        resolved_temp = temperature if temperature is not None else self.default_temperature()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt + schema_instruction,
            temperature=resolved_temp,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
            thinking_config=_thinking_config_for(self._model),
        )

        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=self._convert_content(content),  # type: ignore[arg-type]
            config=config,
        )

        if not response.text:
            raise ValueError("Empty response from Gemini")

        parsed = schema.model_validate(extract_json(response.text))

        meta = response.usage_metadata
        input_tokens = meta.prompt_token_count or 0 if meta else 0
        output_tokens = meta.candidates_token_count or 0 if meta else 0

        usage = Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            estimated_cost_usd=estimate_cost(self.name, self._model, input_tokens, output_tokens),
            model=self._model,
            provider=self.name,
        )
        return parsed, usage
