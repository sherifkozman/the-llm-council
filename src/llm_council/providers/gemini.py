"""
Gemini API provider adapter.

Direct integration with the Gemini API via Google's ``google-genai`` SDK.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Any, ClassVar, cast

from llm_council.providers.base import (
    DoctorResult,
    GenerateRequest,
    GenerateResponse,
    ProviderAdapter,
    ProviderCapabilities,
    ReasoningConfig,
    cache_read_reconciles,
    token_counts_present,
)

DEFAULT_MODEL = "gemini-3.1-pro-preview"
ENV_MODEL = "GEMINI_MODEL"
LEGACY_ENV_MODEL = "GOOGLE_MODEL"
ENV_TIMEOUT_MS = "GEMINI_TIMEOUT_MS"
LEGACY_ENV_TIMEOUT_MS = "GOOGLE_TIMEOUT_MS"
ENV_RETRY_ATTEMPTS = "GEMINI_RETRY_ATTEMPTS"
LEGACY_ENV_RETRY_ATTEMPTS = "GOOGLE_RETRY_ATTEMPTS"
DEFAULT_TIMEOUT_MS = 15000
DEFAULT_RETRY_ATTEMPTS = 1

# Model prefixes that support structured output with response_schema
# See: https://ai.google.dev/gemini-api/docs/structured-output
# Gemini 2.0+ models support structured output
STRUCTURED_OUTPUT_MODEL_PREFIXES = (
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    # Gemini 3.x family (December 2025+)
    "gemini-3",  # All Gemini 3.x models (gemini-3-pro, gemini-3-flash, etc.)
    "gemini-3.0",  # Explicit 3.0 version
    "gemini-3-preview",  # Gemini 3 preview models
    # Gemini 2.x family
    "gemini-2.5",  # Gemini 2.5 (full support)
    "gemini-2.0",  # Gemini 2.0 (full support)
    "gemini-2",  # Catch-all for Gemini 2.x
    # Experimental/preview models
    "gemini-exp",  # Experimental models (gemini-exp-1206, etc.)
)

# Gemini 1.5 and older models only support simple JSON mode (no schema)
LEGACY_MODEL_PREFIXES = (
    "gemini-1.5",
    "gemini-1.0",
    "gemini-pro",  # Original Gemini Pro (1.0)
)


def _normalize_gemini_model(model: str) -> str:
    normalized = model.split("@", 1)[0].rsplit("/models/", 1)[-1]
    return normalized.removeprefix("models/")


def _validate_gemini4_thinking(model: str, reasoning: ReasoningConfig | None) -> None:
    normalized = _normalize_gemini_model(model)
    if not normalized.startswith("gemini-4") or not reasoning or not reasoning.enabled:
        return
    if reasoning.thinking_level == "minimal":
        raise ValueError("Gemini 4 does not support minimal thinking_level; use low")
    if not reasoning.thinking_level and reasoning.budget_tokens:
        raise ValueError("Gemini 4 requires thinking_level instead of thinking_budget")


def _strip_schema_meta_fields(
    schema: dict[str, Any], *, _inside_properties: bool = False
) -> dict[str, Any]:
    """Strip fields from JSON schema that Google's SDK doesn't accept.

    Google's protos.Schema only accepts a limited subset of JSON Schema fields:
    - type, properties, required, items, enum, description

    It rejects standard JSON Schema fields like $schema, title, additionalProperties.
    This function recursively removes unsupported fields.

    IMPORTANT: "title" is only stripped when it's a schema meta field, NOT when it's
    a property name inside "properties". For example:
    - {"title": "MySchema", "type": "object"} -> "title" is stripped (meta field)
    - {"properties": {"title": {"type": "string"}}} -> "title" is kept (property name)

    Args:
        schema: The original JSON schema.
        _inside_properties: Internal flag - True when processing children of "properties".

    Returns:
        A new schema with only Google-supported fields.
    """
    # Fields NOT supported by Google's Schema protobuf
    # Note: "title" is handled specially - only stripped at schema level, not as property name
    unsupported_fields = {
        "$schema",
        "$id",
        "$ref",
        "$comment",
        "additionalProperties",
        "default",
        "examples",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "pattern",
        "format",
        # Array validation fields (Issue #14)
        "minItems",
        "maxItems",
        "uniqueItems",
    }

    result: dict[str, Any] = {}

    for key, value in schema.items():
        # Skip unsupported fields
        if key in unsupported_fields:
            continue

        # "title" is only a meta field at the schema level, not inside properties
        # e.g., {"properties": {"title": {"type": "string"}}} - "title" is a property name
        if key == "title" and not _inside_properties:
            continue

        if key == "properties" and isinstance(value, dict):
            # Process properties - children are property names, not schema fields
            result[key] = {
                prop_name: _strip_schema_meta_fields(prop_schema, _inside_properties=True)
                if isinstance(prop_schema, dict)
                else prop_schema
                for prop_name, prop_schema in value.items()
            }
        elif isinstance(value, dict):
            # Recursively process nested objects
            result[key] = _strip_schema_meta_fields(value, _inside_properties=False)
        elif isinstance(value, list):
            # Process arrays that might contain schemas
            result[key] = [
                _strip_schema_meta_fields(item, _inside_properties=False)
                if isinstance(item, dict)
                else item
                for item in value
            ]
        else:
            result[key] = value

    return result


logger = logging.getLogger(__name__)


def _positive_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 0


def _cache_ttl_seconds(ttl: str) -> str:
    return "3600s" if ttl == "1h" else "300s"


def _cache_billing_warning() -> str:
    return (
        "Gemini cached-content resources can incur storage-duration billing until "
        "TTL expiry or successful cleanup."
    )


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _is_cached_content_expiry_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "cached" in message and (
        "expired" in message or "not found" in message or "404" in message
    )


async def _close_request_client(client: Any, shared: Any) -> None:
    """The SDK allocates new transports for non-default request timeouts."""
    if client is shared:
        return
    try:
        await _maybe_await(client.aio.aclose())
    finally:
        client.close()


def _google_contents(
    request: GenerateRequest, config: dict[str, Any]
) -> str | list[dict[str, Any]]:
    """Keep system instructions out of generated model history on both Google routes."""
    if not request.messages:
        if not request.prompt:
            raise ValueError("Either 'messages' or 'prompt' must be provided")
        return request.prompt
    system = []
    contents = []
    for message in request.messages:
        if message.role == "system":
            if not isinstance(message.content, str):
                raise ValueError("Google system instructions require text")
            system.append(message.content)
            continue
        role = "user" if message.role == "user" else "model"
        contents.append({"role": role, "parts": [{"text": message.content}]})
    if system:
        cache = request.prompt_cache
        if cache and cache.enabled and cache.mode == "cached_content":
            if cache.cached_content_name:
                raise ValueError("An existing Google cache cannot receive a new system instruction")
            # The cache owns the instruction. Google rejects it on generation.
        else:
            config["system_instruction"] = "\n\n".join(system)
    return contents


class GeminiProvider(ProviderAdapter):
    """Gemini API provider adapter.

    Direct access to Gemini models via the Gemini API.
    Uses the new google-genai SDK.

    Environment variables:
        GOOGLE_API_KEY or GEMINI_API_KEY: Required. Your Google AI API key.

    Requires the 'gemini' extra:
        pip install the-llm-council[gemini]
    """

    name: ClassVar[str] = "gemini"
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities(
        streaming=True,
        tool_use=True,
        structured_output=True,
        multimodal=True,
        max_tokens=8192,
    )

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str | None = None,
        timeout_ms: int | None = None,
        retry_attempts: int | None = None,
    ) -> None:
        """Initialize the Gemini API provider.

        Args:
            api_key: Google AI API key. Falls back to GOOGLE_API_KEY or GEMINI_API_KEY env var.
            default_model: Default model to use if not specified in request.
        """
        self._api_key = (
            api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        )
        self._default_model = (
            default_model
            or os.environ.get(ENV_MODEL)
            or os.environ.get(LEGACY_ENV_MODEL)
            or DEFAULT_MODEL
        )
        env_timeout = os.environ.get(ENV_TIMEOUT_MS) or os.environ.get(LEGACY_ENV_TIMEOUT_MS)
        self._timeout_ms = (
            timeout_ms
            if timeout_ms is not None
            else int(env_timeout)
            if env_timeout is not None
            else DEFAULT_TIMEOUT_MS
        )
        env_retry_attempts = os.environ.get(ENV_RETRY_ATTEMPTS) or os.environ.get(
            LEGACY_ENV_RETRY_ATTEMPTS
        )
        self._retry_attempts = (
            retry_attempts
            if retry_attempts is not None
            else int(env_retry_attempts)
            if env_retry_attempts is not None
            else DEFAULT_RETRY_ATTEMPTS
        )
        self._client: Any = None

    def _client_timeout_ms(self, request: GenerateRequest | None = None) -> int:
        """Resolve the SDK timeout for a request."""
        if request and request.timeout_seconds is not None:
            return max(int(request.timeout_seconds * 1000), 1)
        return self._timeout_ms

    def _build_client(self, *, timeout_ms: int) -> Any:
        """Build a Google GenAI client with the requested timeout."""
        try:
            from google import genai
        except ImportError as e:
            raise ImportError(
                "The 'google-genai' package is required for the Gemini provider. "
                "Install it with: pip install the-llm-council[gemini]"
            ) from e

        if not self._api_key:
            raise ValueError(
                "Google AI API key not configured. "
                "Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable or pass api_key."
            )

        api_version = os.environ.get("GOOGLE_GENAI_API_VERSION") or "v1beta"
        if api_version == "beta":
            api_version = "v1beta"

        return genai.Client(
            api_key=self._api_key,
            http_options=genai.types.HttpOptions(
                api_version=api_version,
                timeout=timeout_ms,
                retry_options=genai.types.HttpRetryOptions(
                    attempts=self._retry_attempts,
                ),
            ),
        )

    def _get_client(self, *, timeout_ms: int | None = None) -> Any:
        """Get or create the Google GenAI client."""
        resolved_timeout = timeout_ms or self._timeout_ms
        if resolved_timeout != self._timeout_ms:
            return self._build_client(timeout_ms=resolved_timeout)
        if self._client is None:
            self._client = self._build_client(timeout_ms=resolved_timeout)
        return self._client

    def _cache_client(self, client: Any) -> Any:
        aio_client = getattr(client, "aio", None)
        caches = getattr(aio_client, "caches", None)
        if caches is not None:
            return caches
        return client.caches

    def _cache_create_config(self, request: GenerateRequest) -> dict[str, Any]:
        prompt_cache = request.prompt_cache
        if prompt_cache is None or prompt_cache.source_text is None:
            raise ValueError("cached-content creation requires source_text.")

        config: dict[str, Any] = {
            "contents": prompt_cache.source_text,
            "ttl": _cache_ttl_seconds(prompt_cache.ttl),
        }
        instructions = [str(msg.content) for msg in request.messages or () if msg.role == "system"]
        if instructions:
            config["system_instruction"] = "\n\n".join(instructions)
        if prompt_cache.display_name:
            config["display_name"] = prompt_cache.display_name
        return config

    async def _create_cached_content(
        self, client: Any, model: str, request: GenerateRequest
    ) -> str:
        cache = await _maybe_await(
            self._cache_client(client).create(
                model=model,
                config=self._cache_create_config(request),
            )
        )
        cache_name = getattr(cache, "name", None)
        if not cache_name:
            raise ValueError("cached-content create response did not include a resource name.")
        return cast(str, cache_name)

    async def _refresh_cached_content_ttl(
        self, client: Any, cache_name: str, request: GenerateRequest
    ) -> None:
        prompt_cache = request.prompt_cache
        if prompt_cache is None:
            return
        await _maybe_await(
            self._cache_client(client).update(
                name=cache_name,
                config={"ttl": _cache_ttl_seconds(prompt_cache.ttl)},
            )
        )

    async def _delete_cached_content(self, client: Any, cache_name: str) -> None:
        await _maybe_await(self._cache_client(client).delete(name=cache_name))

    def _new_cache_metadata(self, cache_name: str | None) -> dict[str, Any]:
        return {
            "cache_name": cache_name,
            "created": False,
            "refreshed": False,
            "deleted": None,
            "recreated_after_expiry": False,
            "warnings": [],
            "billing_warning": _cache_billing_warning(),
        }

    async def _prepare_cached_content(
        self,
        client: Any,
        model: str,
        request: GenerateRequest,
        config: dict[str, Any],
    ) -> dict[str, Any] | None:
        prompt_cache = request.prompt_cache
        if (
            prompt_cache is None
            or not prompt_cache.enabled
            or prompt_cache.mode != "cached_content"
        ):
            return None

        metadata = self._new_cache_metadata(prompt_cache.cached_content_name)
        cache_name = prompt_cache.cached_content_name
        if not cache_name and prompt_cache.create_if_missing:
            cache_name = await self._create_cached_content(client, model, request)
            metadata["cache_name"] = cache_name
            metadata["created"] = True

        if cache_name and prompt_cache.refresh_ttl:
            try:
                await self._refresh_cached_content_ttl(client, cache_name, request)
                metadata["refreshed"] = True
            except Exception as exc:
                metadata["warnings"].append(f"ttl refresh failed: {exc}")

        if cache_name:
            config["cached_content"] = cache_name
        return metadata

    async def _cleanup_cached_content(
        self, client: Any, request: GenerateRequest, metadata: dict[str, Any] | None
    ) -> None:
        prompt_cache = request.prompt_cache
        if metadata is None or prompt_cache is None or not prompt_cache.delete_after:
            return
        cache_name = metadata.get("cache_name")
        if not cache_name:
            return
        try:
            await self._delete_cached_content(client, str(cache_name))
            metadata["deleted"] = True
        except Exception as exc:
            metadata["deleted"] = False
            metadata["warnings"].append(f"cleanup failed: {exc}")

    async def generate(
        self, request: GenerateRequest
    ) -> GenerateResponse | AsyncIterator[GenerateResponse]:
        """Generate a response using the Gemini API."""
        model = request.model or self._default_model
        _validate_gemini4_thinking(model, request.reasoning)

        config: dict[str, Any] = {}
        contents = _google_contents(request, config)
        if request.max_tokens is not None:
            config["max_output_tokens"] = request.max_tokens
        if request.temperature is not None:
            config["temperature"] = request.temperature
        if request.top_p is not None:
            config["top_p"] = request.top_p
        if request.stop:
            config["stop_sequences"] = list(request.stop)

        # Handle structured output - requires response_mime_type and response_schema
        # See: https://ai.google.dev/gemini-api/docs/structured-output
        if request.structured_output:
            if self._model_supports_structured_output(model):
                config["response_mime_type"] = "application/json"
                # Strip $schema and other meta fields Google doesn't accept
                config["response_schema"] = _strip_schema_meta_fields(
                    dict(request.structured_output.json_schema)
                )
            elif self._is_legacy_model(model):
                # Fall back to simple JSON mode for older models (no schema enforcement)
                config["response_mime_type"] = "application/json"
            # else: model doesn't support structured output, skip

        # Handle reasoning/thinking configuration
        # Gemini 3.x uses thinking_level, Gemini 2.5 uses thinking_budget
        if request.reasoning and request.reasoning.enabled:
            if request.reasoning.thinking_level:
                # Gemini 3.x style: minimal, low, medium, high
                config["thinking_config"] = {
                    "thinking_level": request.reasoning.thinking_level.upper(),
                }
            elif request.reasoning.budget_tokens:
                # Gemini 2.5 style: token budget (max 24576)
                max_budget = 24576
                budget = min(request.reasoning.budget_tokens, max_budget)
                if request.reasoning.budget_tokens > max_budget:
                    logger.warning(
                        "Google thinking_budget capped from %d to %d (provider maximum)",
                        request.reasoning.budget_tokens,
                        max_budget,
                    )
                config["thinking_config"] = {
                    "thinking_budget": budget,
                }
            else:
                # Default: medium thinking level
                config["thinking_config"] = {
                    "thinking_level": "MEDIUM",
                }

        client = self._get_client(timeout_ms=self._client_timeout_ms(request))
        try:
            cache_metadata = await self._prepare_cached_content(client, model, request, config)
        except BaseException:
            await _close_request_client(client, self._client)
            raise

        if request.stream:
            return self._generate_stream_with_cache_lifecycle(
                client, model, contents, config, request, cache_metadata
            )

        # Use async client for generate_content
        try:
            try:
                response = await client.aio.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config if config else None,
                )
            except Exception as exc:
                prompt_cache = request.prompt_cache
                if (
                    cache_metadata is not None
                    and prompt_cache is not None
                    and prompt_cache.create_if_missing
                    and prompt_cache.source_text
                    and _is_cached_content_expiry_error(exc)
                ):
                    cache_name = await self._create_cached_content(client, model, request)
                    cache_metadata["cache_name"] = cache_name
                    cache_metadata["created"] = True
                    cache_metadata["recreated_after_expiry"] = True
                    cache_metadata["warnings"].append(
                        "cached-content resource expired or was unavailable; recreated once"
                    )
                    config["cached_content"] = cache_name
                    response = await client.aio.models.generate_content(
                        model=model,
                        contents=contents,
                        config=config if config else None,
                    )
                else:
                    raise
        finally:
            try:
                await self._cleanup_cached_content(client, request, cache_metadata)
            finally:
                await _close_request_client(client, self._client)
        return self._parse_response(response, prompt_cache=cache_metadata)

    async def _generate_stream_with_cache_lifecycle(
        self,
        client: Any,
        model: str,
        contents: Any,
        config: dict[str, Any],
        request: GenerateRequest,
        cache_metadata: dict[str, Any] | None,
    ) -> AsyncIterator[GenerateResponse]:
        """Stream with cached-content expiry retry and cleanup."""
        completed = False
        yielded_chunk = False
        try:
            try:
                async for chunk in self._generate_stream(client, model, contents, config):
                    yielded_chunk = True
                    yield chunk
                completed = True
            except Exception as exc:
                prompt_cache = request.prompt_cache
                if (
                    not yielded_chunk
                    and cache_metadata is not None
                    and prompt_cache is not None
                    and prompt_cache.create_if_missing
                    and prompt_cache.source_text
                    and _is_cached_content_expiry_error(exc)
                ):
                    cache_name = await self._create_cached_content(client, model, request)
                    cache_metadata["cache_name"] = cache_name
                    cache_metadata["created"] = True
                    cache_metadata["recreated_after_expiry"] = True
                    cache_metadata["warnings"].append(
                        "cached-content resource expired or was unavailable; recreated once"
                    )
                    config["cached_content"] = cache_name
                    async for chunk in self._generate_stream(client, model, contents, config):
                        yielded_chunk = True
                        yield chunk
                    completed = True
                else:
                    raise
        finally:
            try:
                await self._cleanup_cached_content(client, request, cache_metadata)
            finally:
                await _close_request_client(client, self._client)
        if completed and cache_metadata is not None:
            yield GenerateResponse(prompt_cache=cache_metadata)

    async def _generate_stream(
        self, client: Any, model: str, contents: Any, config: dict[str, Any]
    ) -> AsyncIterator[GenerateResponse]:
        """Stream responses from the Gemini API."""
        # The new SDK's stream method is a coroutine that returns an async iterator
        stream = await client.aio.models.generate_content_stream(
            model=model,
            contents=contents,
            config=config if config else None,
        )
        async for chunk in stream:
            parsed = self._parse_response(chunk).model_copy(update={"raw": None})
            if parsed.text or parsed.usage or parsed.finish_reason:
                yield parsed

    def _parse_response(
        self, response: Any, *, prompt_cache: dict[str, Any] | None = None
    ) -> GenerateResponse:
        """Parse Gemini API response."""
        text = ""
        try:
            text = response.text
        except Exception:
            # Try to extract text from parts if .text fails
            if hasattr(response, "candidates") and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, "content") and candidate.content:
                    parts = candidate.content.parts
                    if parts:
                        text = "".join(part.text for part in parts if hasattr(part, "text"))

        usage = None
        usage_verified = False
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            um = response.usage_metadata
            counts = [
                getattr(um, "prompt_token_count", None),
                getattr(um, "candidates_token_count", None),
            ]
            total = getattr(um, "total_token_count", None)
            thoughts = getattr(um, "thoughts_token_count", None)

            def valid(n: Any) -> bool:
                return isinstance(n, int) and not isinstance(n, bool) and n >= 0

            usage_verified = (
                all(valid(n) for n in counts)
                and valid(total)
                and (thoughts is None or valid(thoughts))
                and total == sum(cast(int, n) for n in counts) + (thoughts or 0)
            )

            def safe_count(field: str) -> int:
                value = getattr(um, field, None)
                return cast(int, value) if token_counts_present(value) else 0

            usage = {
                "prompt_tokens": safe_count("prompt_token_count"),
                "completion_tokens": safe_count("candidates_token_count"),
                "total_tokens": safe_count("total_token_count"),
            }
            reasoning_tokens = _positive_int(getattr(um, "thoughts_token_count", 0))
            if reasoning_tokens:
                usage["reasoning_tokens"] = reasoning_tokens
            cached = getattr(um, "cached_content_token_count", None)
            cache_valid = cache_read_reconciles(getattr(um, "prompt_token_count", None), cached)
            usage_verified = usage_verified and cache_valid
            if cache_valid and token_counts_present(cached):
                usage["cache_read_tokens"] = cast(int, cached)

        finish_reason = None
        if hasattr(response, "candidates") and response.candidates:
            fr = getattr(response.candidates[0], "finish_reason", None)
            if fr:
                finish_reason = str(getattr(fr, "value", fr))

        return GenerateResponse(
            text=text,
            content=text,
            usage=usage,
            usage_invalid=usage is not None and not usage_verified,
            usage_verified=usage_verified,
            finish_reason=finish_reason,
            raw=response,
            prompt_cache=prompt_cache,
        )

    def _model_supports_structured_output(self, model: str) -> bool:
        """Check if a specific model supports structured output with response_schema.

        Gemini 2.0+ models support structured output with JSON schema.
        Gemini 1.5 and older only support simple JSON mode.

        Args:
            model: The model identifier to check.

        Returns:
            True if the model supports response_schema in generation_config.
        """
        # Check if model starts with any supported prefix (Gemini 2.0+)
        return any(
            _normalize_gemini_model(model).startswith(prefix)
            for prefix in STRUCTURED_OUTPUT_MODEL_PREFIXES
        )

    def _is_legacy_model(self, model: str) -> bool:
        """Check if a model is a legacy model that only supports JSON mode.

        Args:
            model: The model identifier to check.

        Returns:
            True if the model only supports simple JSON mode (no schema).
        """
        return any(
            _normalize_gemini_model(model).startswith(prefix) for prefix in LEGACY_MODEL_PREFIXES
        )

    async def supports(self, capability: str) -> bool:
        """Check if the provider supports a capability."""
        return self.supports_capability(capability)

    async def doctor(self) -> DoctorResult:
        """Perform a health check on the Gemini API."""
        start_time = time.time()

        if not self._api_key:
            return DoctorResult(
                ok=False,
                message="GOOGLE_API_KEY environment variable not set",
                details={"error": "missing_api_key"},
            )

        try:
            from google import genai
        except ImportError:
            return DoctorResult(
                ok=False,
                message="google-genai not installed. Run: pip install the-llm-council[gemini]",
                details={"error": "missing_package"},
            )

        try:
            client = self._get_client()
            # List models to verify API key works
            # The new SDK uses client.models.list()
            list(client.models.list())
            latency_ms = (time.time() - start_time) * 1000

            return DoctorResult(
                ok=True,
                message="Gemini API is accessible",
                latency_ms=latency_ms,
            )
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            return DoctorResult(
                ok=False,
                message=f"API error: {str(e)}",
                latency_ms=latency_ms,
                details={"error": str(e)},
            )


def _register() -> None:
    """Register the Gemini API provider with the global registry."""
    from llm_council.providers.registry import get_registry

    registry = get_registry()
    with contextlib.suppress(ValueError):
        registry.register_provider("gemini", GeminiProvider)


_register()

# Backwards-compatible import alias. Provider name compatibility is handled in
# the registry aliases, but older import sites may still import GoogleProvider.
GoogleProvider = GeminiProvider
