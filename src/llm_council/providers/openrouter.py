"""
OpenRouter provider adapter.

OpenRouter provides unified API access to multiple LLM providers
with a single API key, making it the recommended default for LLM Council.

Docs: https://openrouter.ai/docs
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Any, ClassVar

import httpx

from llm_council.providers.base import (
    DoctorResult,
    GenerateRequest,
    GenerateResponse,
    ProviderAdapter,
    ProviderCapabilities,
    cache_read_reconciles,
    token_counts_present,
    token_usage_reconciles,
)

# Default models for different use cases (March 2026)
DEFAULT_MODEL = "anthropic/claude-opus-4-6"
ENV_MODEL = "OPENROUTER_MODEL"
OPENROUTER_CACHE_CONTROL_MODEL_PREFIXES = ("anthropic/",)
logger = logging.getLogger(__name__)


# JSON-Schema validation keywords that some providers' structured-output
# enforcement rejects. Anthropic (and the Azure/OpenAI fallback) return a 400
# such as "output_config.format.schema: For 'number' type, properties maximum,
# minimum are not supported". OpenRouter forwards the schema untouched, so a
# single unsupported keyword makes every structured call to those providers
# fail; when such a model is the only/critique model the whole run dies with
# "Below minimum required providers (1)". We drop the keywords here — they only
# constrain values, not the JSON shape, so removing them preserves semantics.
_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "$schema",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    }
)


def _strip_schema_metadata(value: Any) -> Any:
    """Recursively remove metadata keys that OpenRouter/OpenAI ignore or reject."""
    if isinstance(value, dict):
        return {
            key: _strip_schema_metadata(item)
            for key, item in value.items()
            if key not in _UNSUPPORTED_SCHEMA_KEYS
        }
    if isinstance(value, list):
        return [_strip_schema_metadata(item) for item in value]
    return value


def _schema_is_strict_compatible(schema: Any) -> bool:
    """Return True when the schema already satisfies OpenAI strict-mode rules."""
    if isinstance(schema, list):
        return all(_schema_is_strict_compatible(item) for item in schema)
    if not isinstance(schema, dict):
        return True

    schema_type = schema.get("type")
    properties = schema.get("properties")
    if schema_type == "object" and isinstance(properties, dict) and properties:
        required = schema.get("required")
        required_set = (
            {item for item in required if isinstance(item, str)}
            if isinstance(required, list)
            else set()
        )
        if required_set != set(properties):
            return False
    if schema_type == "object" and schema.get("additionalProperties") is not False:
        return False

    for key in (
        "properties",
        "items",
        "prefixItems",
        "anyOf",
        "allOf",
        "oneOf",
        "definitions",
        "$defs",
        "patternProperties",
        "dependentSchemas",
        "additionalProperties",
    ):
        if key in schema and not _schema_is_strict_compatible(schema[key]):
            return False

    return True


def _prepare_structured_output_schema(
    schema: dict[str, Any], *, strict: bool
) -> tuple[dict[str, Any], bool]:
    """Prepare a JSON schema for OpenRouter without changing its meaning."""
    sanitized = _strip_schema_metadata(schema)
    if not strict:
        return sanitized, False
    if not _schema_is_strict_compatible(sanitized):
        return sanitized, False
    return sanitized, True


def _supports_cache_control_model(model: str) -> bool:
    """Return True when the OpenRouter route is known to support top-level cache_control."""

    return model.startswith(OPENROUTER_CACHE_CONTROL_MODEL_PREFIXES)


def _cache_control_for_request(request: GenerateRequest, model: str) -> dict[str, str] | None:
    """Build OpenRouter top-level cache_control only for explicitly allowed routes."""

    if request.prompt_cache is None or not request.prompt_cache.enabled:
        return None
    if not _supports_cache_control_model(model):
        return None

    cache_control = {"type": "ephemeral"}
    if request.prompt_cache.ttl == "1h":
        cache_control["ttl"] = "1h"
    return cache_control


def _positive_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 0


class OpenRouterProvider(ProviderAdapter):
    """OpenRouter API provider adapter.

    OpenRouter provides access to 100+ models through a unified API.
    This is the recommended default provider for LLM Council due to:
    - Single API key for all models
    - Automatic failover and routing
    - Competitive pricing

    Environment variables:
        OPENROUTER_API_KEY: Required. Your OpenRouter API key.
        OPENROUTER_BASE_URL: Optional. Override the API base URL.
        OPENROUTER_HTTP_REFERER: Optional. Custom HTTP-Referer header.
        OPENROUTER_APP_TITLE: Optional. Custom X-Title header.
    """

    name: ClassVar[str] = "openrouter"
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities(
        streaming=True,
        tool_use=True,
        structured_output=True,
        multimodal=True,
        max_tokens=None,  # Varies by model
    )

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Initialize the OpenRouter provider.

        Args:
            api_key: OpenRouter API key. Falls back to OPENROUTER_API_KEY env var.
            base_url: Override the API base URL.
            default_model: Default model to use if not specified in request.
            http_client: Optional custom HTTP client for testing.
        """
        self._api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self._base_url = base_url or os.environ.get("OPENROUTER_BASE_URL", self.BASE_URL)
        self._default_model = default_model or os.environ.get(ENV_MODEL) or DEFAULT_MODEL
        self._http_client = http_client

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(120.0, connect=10.0),
            )
        return self._http_client

    def _get_headers(self) -> dict[str, str]:
        """Build request headers.

        Headers HTTP-Referer and X-Title can be customized via environment
        variables for third-party integrations.
        """
        if not self._api_key:
            raise ValueError(
                "OpenRouter API key not configured. "
                "Set OPENROUTER_API_KEY environment variable or pass api_key."
            )
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.environ.get(
                "OPENROUTER_HTTP_REFERER", "https://github.com/sherifkozman/the-llm-council"
            ),
            "X-Title": os.environ.get("OPENROUTER_APP_TITLE", "LLM Council"),
        }

    def _build_request_body(self, request: GenerateRequest) -> dict[str, Any]:
        """Convert GenerateRequest to OpenRouter API format."""
        model = request.model or self._default_model
        body: dict[str, Any] = {
            "model": model,
        }

        # Handle messages vs prompt
        if request.messages:
            body["messages"] = [
                {"role": m.role, "content": m.content, **({"name": m.name} if m.name else {})}
                for m in request.messages
            ]
        elif request.prompt:
            body["messages"] = [{"role": "user", "content": request.prompt}]
        else:
            raise ValueError("Either 'messages' or 'prompt' must be provided")

        # Optional parameters
        if request.max_tokens is not None:
            body["max_tokens"] = request.max_tokens
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        if request.stop:
            body["stop"] = list(request.stop)
        if request.stream:
            body["stream"] = True
        if request.tools:
            body["tools"] = list(request.tools)
        if request.tool_choice is not None:
            body["tool_choice"] = request.tool_choice

        cache_control = _cache_control_for_request(request, model)
        if cache_control is not None:
            body["cache_control"] = cache_control

        # Handle structured output - transform to OpenRouter's format (OpenAI-compatible)
        # See: https://openrouter.ai/docs/guides/features/structured-outputs
        #
        # Note: OpenRouter internally handles model compatibility. If the underlying
        # model doesn't support json_schema, OpenRouter may:
        # - Return an error
        # - Fall back to prompt-based JSON
        # - Use its Response Healing feature
        #
        # We apply the format for all models and let OpenRouter handle compatibility.
        if request.structured_output:
            transformed_schema, strict_mode = _prepare_structured_output_schema(
                dict(request.structured_output.json_schema),
                strict=request.structured_output.strict,
            )
            if request.structured_output.strict and not strict_mode:
                logger.warning(
                    "OpenRouter structured output requested strict mode, but the schema "
                    "is not already strict-compatible; sending strict=false without "
                    "changing schema semantics."
                )
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.structured_output.name,
                    "strict": strict_mode,
                    "schema": transformed_schema,
                },
            }
        elif request.response_format:
            # Legacy pass-through for backwards compatibility
            body["response_format"] = dict(request.response_format)

        # Handle reasoning configuration
        # OpenRouter passes through to underlying models (OpenAI o-series, etc.)
        if request.reasoning and request.reasoning.enabled and not request.structured_output:
            if request.reasoning.effort:
                # Pass through reasoning_effort for OpenAI o-series models
                body["reasoning_effort"] = request.reasoning.effort

        return body

    async def generate(
        self, request: GenerateRequest
    ) -> GenerateResponse | AsyncIterator[GenerateResponse]:
        """Generate a response using OpenRouter API.

        Args:
            request: The generation request.

        Returns:
            GenerateResponse for non-streaming, or async iterator for streaming.

        Raises:
            ValueError: If request is invalid.
            httpx.HTTPError: If API call fails.
        """
        client = await self._get_client()
        body = self._build_request_body(request)

        if request.stream:
            return self._generate_stream(client, body)

        response = await client.post(
            f"{self._base_url}/chat/completions",
            headers=self._get_headers(),
            json=body,
        )
        self._check_response(response, body)
        data = response.json()

        return self._parse_response(data)

    @staticmethod
    def _check_response(response: httpx.Response, body: dict[str, Any]) -> None:
        if response.status_code == 400:
            # Provider error bodies can echo user content. Keep only the category.
            try:
                detail = response.json()["error"]["message"].lower()
            except (ValueError, KeyError, TypeError, AttributeError):
                detail = ""
            if (
                body.get("response_format", {}).get("type") == "json_schema"
                and any(
                    key in detail for key in ("response_format", "json_schema", "structured output")
                )
                and any(
                    word in detail for word in ("unsupported", "not supported", "does not support")
                )
            ):
                raise RuntimeError("openrouter_schema_unsupported: HTTP 400")
            raise RuntimeError("openrouter_bad_request: HTTP 400")
        response.raise_for_status()

    async def _generate_stream(
        self, client: httpx.AsyncClient, body: dict[str, Any]
    ) -> AsyncIterator[GenerateResponse]:
        """Stream responses from OpenRouter API."""
        async with client.stream(
            "POST",
            f"{self._base_url}/chat/completions",
            headers=self._get_headers(),
            json=body,
        ) as response:
            if response.status_code == 400:
                await response.aread()
            self._check_response(response, body)
            async for line in response.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:]  # Remove "data: " prefix
                if data_str == "[DONE]":
                    break
                try:
                    import json

                    data = json.loads(data_str)
                    yield self._parse_stream_chunk(data)
                except Exception:
                    continue

    def _parse_response(self, data: dict[str, Any]) -> GenerateResponse:
        """Parse final answer content, never provider reasoning fields."""
        choices = data.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else {}
        if not isinstance(choice, dict):
            choice = {}
        message = choice.get("message", {})
        if not isinstance(message, dict):
            message = {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            content = None

        usage = data.get("usage", {})
        usage_dict = None
        usage_verified = False
        if (
            isinstance(usage, dict)
            and all(
                key not in usage or token_counts_present(usage[key])
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            )
            and usage
        ):
            usage_verified = token_usage_reconciles(
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            )
            usage_dict = {
                "prompt_tokens": usage.get("prompt_tokens", 0) or 0,
                "completion_tokens": usage.get("completion_tokens", 0) or 0,
                "total_tokens": usage.get("total_tokens", 0) or 0,
            }
            prompt_token_details = usage.get("prompt_tokens_details")
            usage_verified = usage_verified and (
                prompt_token_details is None or isinstance(prompt_token_details, dict)
            )
            raw_cached = (
                prompt_token_details.get("cached_tokens")
                if isinstance(prompt_token_details, dict)
                else getattr(prompt_token_details, "cached_tokens", None)
            )
            cache_valid = cache_read_reconciles(usage.get("prompt_tokens"), raw_cached)
            usage_verified = usage_verified and cache_valid
            cached_tokens = 0
            if isinstance(prompt_token_details, dict):
                cached_tokens = _positive_int(prompt_token_details.get("cached_tokens"))
            else:
                cached_tokens = _positive_int(getattr(prompt_token_details, "cached_tokens", 0))
            nested_write = (
                prompt_token_details.get("cache_write_tokens")
                if isinstance(prompt_token_details, dict)
                else getattr(prompt_token_details, "cache_write_tokens", None)
            )
            legacy_write = usage.get("cache_write_tokens")
            write_values = [value for value in (nested_write, legacy_write) if value is not None]
            write_valid = all(token_counts_present(value) for value in write_values) and (
                len(write_values) < 2 or write_values[0] == write_values[1]
            )
            usage_verified = usage_verified and write_valid
            if cache_valid and token_counts_present(raw_cached):
                usage_dict["cache_read_tokens"] = cached_tokens
            if write_valid and write_values:
                usage_dict["cache_creation_tokens"] = write_values[0]

        return GenerateResponse(
            text=content,
            content=content,
            tool_calls=message.get("tool_calls"),
            usage=usage_dict,
            usage_verified=usage_verified,
            model=data.get("model"),
            finish_reason=choice.get("finish_reason"),
            raw=data,
        )

    def _parse_stream_chunk(self, data: dict[str, Any]) -> GenerateResponse:
        """Parse a streaming chunk from OpenRouter API."""
        choices = data.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else {}
        if not isinstance(choice, dict):
            choice = {}
        delta = choice.get("delta", {})
        if not isinstance(delta, dict):
            delta = {}
        content = delta.get("content")
        if not isinstance(content, str):
            content = None

        usage_response = self._parse_response(data)
        return GenerateResponse(
            usage=usage_response.usage,
            usage_invalid=data.get("usage") is not None and not usage_response.usage_verified,
            usage_verified=usage_response.usage_verified,
            text=content,
            content=content,
            tool_calls=delta.get("tool_calls"),
            finish_reason=choice.get("finish_reason"),
            raw=data,
        )

    async def supports(self, capability: str) -> bool:
        """Check if the provider supports a capability.

        Args:
            capability: Capability name (e.g., 'streaming', 'tool_use').

        Returns:
            True if the capability is supported.
        """
        return self.supports_capability(capability)

    async def doctor(self) -> DoctorResult:
        """Perform a health check on the OpenRouter API.

        Returns:
            DoctorResult with status and diagnostics.
        """
        start_time = time.time()

        # Check for API key
        if not self._api_key:
            return DoctorResult(
                ok=False,
                message="OPENROUTER_API_KEY environment variable not set",
                details={"error": "missing_api_key"},
            )

        try:
            client = await self._get_client()

            # Make a minimal API call to verify connectivity
            response = await client.get(
                f"{self._base_url}/models",
                headers=self._get_headers(),
            )
            response.raise_for_status()

            latency_ms = (time.time() - start_time) * 1000

            return DoctorResult(
                ok=True,
                message="OpenRouter API is accessible",
                latency_ms=latency_ms,
                details={"models_available": True},
            )

        except httpx.HTTPStatusError as e:
            latency_ms = (time.time() - start_time) * 1000
            return DoctorResult(
                ok=False,
                message=f"API error: {e.response.status_code}",
                latency_ms=latency_ms,
                details={"status_code": e.response.status_code},
            )
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            return DoctorResult(
                ok=False,
                message=f"Connection error: {str(e)}",
                latency_ms=latency_ms,
                details={"error": str(e)},
            )


def create_openrouter_for_model(model: str) -> OpenRouterProvider:
    """Create an OpenRouter provider instance configured for a specific model.

    This factory function is used to create multiple provider instances
    for multi-model council runs.

    Args:
        model: OpenRouter model ID (e.g., "anthropic/claude-3.5-sonnet").

    Returns:
        Configured OpenRouterProvider instance.

    Example:
        >>> provider = create_openrouter_for_model("openai/gpt-4o")
        >>> # This provider will always use gpt-4o for requests
    """
    return OpenRouterProvider(default_model=model)


# Register the provider
def _register() -> None:
    """Register the OpenRouter provider with the global registry."""
    from llm_council.providers.registry import get_registry

    registry = get_registry()
    try:
        registry.register_provider("openrouter", OpenRouterProvider)
    except ValueError:
        pass  # Already registered


_register()
