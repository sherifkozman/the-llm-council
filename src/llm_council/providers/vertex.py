"""
Vertex AI provider adapter.

Enterprise access to Google Cloud's AI models through Vertex AI.
Supports both Gemini and Claude models with automatic SDK routing.

Gemini models: Uses google-genai SDK with Vertex AI backend.
Claude models: Uses anthropic[vertex] SDK.

Supports both Application Default Credentials (ADC) and service account authentication.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Any, ClassVar, cast

from llm_council.providers.anthropic import (
    STRUCTURED_OUTPUT_MODEL_PREFIXES as ANTHROPIC_STRUCTURED_OUTPUT_PREFIXES,
)
from llm_council.providers.anthropic import (
    STRUCTURED_OUTPUT_MODELS as ANTHROPIC_STRUCTURED_OUTPUT_MODELS,
)

# Import shared schema normalization from anthropic provider
from llm_council.providers.anthropic import (
    STRUCTURED_OUTPUTS_BETA,
    _adapt_sdk_kwargs,
    _anthropic_temperature_unsupported_reason,
    _beta_messages,
    _prepare_schema_for_anthropic,
)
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

# Import shared schema stripping logic from Gemini API provider
from llm_council.providers.gemini import (
    LEGACY_MODEL_PREFIXES,
    STRUCTURED_OUTPUT_MODEL_PREFIXES,
    _close_request_client,
    _google_contents,
    _normalize_gemini_model,
    _strip_schema_meta_fields,
    _validate_gemini4_thinking,
)

DEFAULT_MODEL = "gemini-3.1-pro-preview"
DEFAULT_LOCATION = "global"
DEFAULT_CLAUDE_REGION = "global"
DEFAULT_TIMEOUT_MS = 15000
DEFAULT_RETRY_ATTEMPTS = 1

# Environment variable names
ENV_VERTEX_MODEL = "VERTEX_AI_MODEL"
ENV_ANTHROPIC_MODEL = "ANTHROPIC_MODEL"
ENV_ANTHROPIC_PROJECT = "ANTHROPIC_VERTEX_PROJECT_ID"
ENV_CLAUDE_REGION = "CLOUD_ML_REGION"
ENV_TIMEOUT_MS = "VERTEX_AI_TIMEOUT_MS"
ENV_RETRY_ATTEMPTS = "VERTEX_AI_RETRY_ATTEMPTS"

# Model prefixes for detection
CLAUDE_MODEL_PREFIXES = ("claude-",)

logger = logging.getLogger(__name__)


def _normalize_vertex_model(model: str) -> str:
    normalized = model.split("@", 1)[0]
    if "/models/" in normalized:
        normalized = normalized.rsplit("/models/", 1)[1]
    return normalized


def _positive_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 0


def _cache_ttl_seconds(ttl: str) -> str:
    return "3600s" if ttl == "1h" else "300s"


def _cache_billing_warning() -> str:
    return (
        "Vertex Gemini cached-content resources can incur storage-duration billing until "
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


def _cache_control_for_request(request: GenerateRequest) -> dict[str, str] | None:
    if request.prompt_cache is None or not request.prompt_cache.enabled:
        return None
    if request.prompt_cache.mode != "auto":
        return None

    cache_control = {"type": "ephemeral"}
    if request.prompt_cache.ttl == "1h":
        cache_control["ttl"] = "1h"
    return cache_control


class VertexAIProvider(ProviderAdapter):
    """Vertex AI provider adapter.

    Enterprise access to Gemini and Claude models via Google Cloud's Vertex AI platform.
    Automatically routes to the appropriate SDK based on model type:
    - Gemini models: Uses google-genai SDK (region: global)
    - Claude models: Uses anthropic[vertex] SDK (region: global)

    Authentication (in order of priority):
        1. Explicit credentials passed to constructor
        2. Service account JSON file via GOOGLE_APPLICATION_CREDENTIALS env var
        3. Application Default Credentials (ADC) via gcloud CLI

    Environment variables for Gemini:
        GOOGLE_CLOUD_PROJECT: Required. Your GCP project ID.
        GOOGLE_CLOUD_LOCATION: Optional. Region (default: global).
        VERTEX_AI_MODEL: Optional. Default Gemini model ID.

    Environment variables for Claude:
        ANTHROPIC_VERTEX_PROJECT_ID: Required for Claude. Your GCP project ID.
        CLOUD_ML_REGION: Optional. Region for Claude (default: global).
        ANTHROPIC_MODEL: Optional. Default Claude model ID (e.g., claude-opus-4-6@20260301).

    Requires the 'vertex' extra for Gemini:
        pip install the-llm-council[vertex]

    Requires anthropic[vertex] for Claude:
        pip install anthropic[vertex]

    Usage:
        # Gemini models
        export GOOGLE_CLOUD_PROJECT=my-project
        export VERTEX_AI_MODEL=gemini-3-flash-preview
        council run drafter --mode arch "Design a cache" --providers vertex-ai

        # Claude models
        export ANTHROPIC_VERTEX_PROJECT_ID=my-project
        export ANTHROPIC_MODEL=claude-opus-4-6@20260301
        council run drafter --mode arch "Design a cache" --providers vertex-ai
    """

    name: ClassVar[str] = "vertex-ai"
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities(
        streaming=True,
        tool_use=True,
        structured_output=True,
        multimodal=True,
        max_tokens=8192,
    )

    def __init__(
        self,
        project: str | None = None,
        location: str | None = None,
        credentials: Any = None,
        default_model: str | None = None,
        timeout_ms: int | None = None,
        retry_attempts: int | None = None,
    ) -> None:
        """Initialize the Vertex AI provider.

        Args:
            project: GCP project ID. Falls back to GOOGLE_CLOUD_PROJECT env var.
            location: GCP region. Falls back to GOOGLE_CLOUD_LOCATION or 'global'.
            credentials: Optional google.auth.credentials.Credentials object.
                        If not provided, uses ADC or GOOGLE_APPLICATION_CREDENTIALS.
            default_model: Default model to use if not specified in request.
        """
        # Gemini configuration
        self._project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        self._location = location or os.environ.get("GOOGLE_CLOUD_LOCATION", DEFAULT_LOCATION)
        self._credentials = credentials

        # Claude configuration (separate project/region)
        self._claude_project = os.environ.get(ENV_ANTHROPIC_PROJECT)
        self._claude_region = os.environ.get(ENV_CLAUDE_REGION, DEFAULT_CLAUDE_REGION)

        # Check ANTHROPIC_MODEL for Claude, then VERTEX_AI_MODEL for Gemini
        anthropic_model = os.environ.get(ENV_ANTHROPIC_MODEL)
        vertex_model = os.environ.get(ENV_VERTEX_MODEL)

        if default_model:
            self._default_model = default_model
        elif anthropic_model:
            # Claude model configured
            self._default_model = anthropic_model
        elif vertex_model:
            # Gemini model configured
            self._default_model = vertex_model
        else:
            self._default_model = DEFAULT_MODEL

        env_timeout = os.environ.get(ENV_TIMEOUT_MS)
        self._timeout_ms = (
            timeout_ms
            if timeout_ms is not None
            else int(env_timeout)
            if env_timeout is not None
            else DEFAULT_TIMEOUT_MS
        )
        env_retry_attempts = os.environ.get(ENV_RETRY_ATTEMPTS)
        self._retry_attempts = (
            retry_attempts
            if retry_attempts is not None
            else int(env_retry_attempts)
            if env_retry_attempts is not None
            else DEFAULT_RETRY_ATTEMPTS
        )

        # Clients for each model type
        self._gemini_client: Any = None
        self._claude_client: Any = None

    def _is_claude_model(self, model: str) -> bool:
        """Check if a model is a Claude model."""
        normalized = _normalize_vertex_model(model)
        return any(normalized.startswith(prefix) for prefix in CLAUDE_MODEL_PREFIXES)

    def _client_timeout_ms(self, request: GenerateRequest | None = None) -> int:
        """Resolve the SDK timeout for a request."""
        if request and request.timeout_seconds is not None:
            return max(int(request.timeout_seconds * 1000), 1)
        return self._timeout_ms

    def _build_gemini_client(self, *, timeout_ms: int) -> Any:
        """Build a Gemini Vertex AI client with the requested timeout."""
        try:
            from google import genai
        except ImportError as e:
            raise ImportError(
                "The 'google-genai' package is required for Gemini on Vertex AI. "
                "Install it with: pip install the-llm-council[vertex]"
            ) from e

        if not self._project:
            raise ValueError(
                "Google Cloud project not configured for Gemini. "
                "Set GOOGLE_CLOUD_PROJECT environment variable or pass project parameter."
            )

        credentials = self._credentials
        if credentials is None:
            credentials = self._load_credentials()

        return genai.Client(
            vertexai=True,
            project=self._project,
            location=self._location,
            credentials=credentials,
            http_options=genai.types.HttpOptions(
                timeout=timeout_ms,
                retry_options=genai.types.HttpRetryOptions(
                    attempts=self._retry_attempts,
                ),
            ),
        )

    def _get_gemini_client(self, *, timeout_ms: int | None = None) -> Any:
        """Get or create the Gemini Vertex AI client."""
        resolved_timeout = timeout_ms or self._timeout_ms
        if resolved_timeout != self._timeout_ms:
            return self._build_gemini_client(timeout_ms=resolved_timeout)
        if self._gemini_client is None:
            self._gemini_client = self._build_gemini_client(timeout_ms=resolved_timeout)
        return self._gemini_client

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

    def _get_claude_client(self) -> Any:
        """Get or create the Claude Vertex AI client."""
        if self._claude_client is None:
            try:
                from anthropic import AsyncAnthropicVertex
            except ImportError as e:
                raise ImportError(
                    "The 'anthropic[vertex]' package is required for Claude on Vertex AI. "
                    "Install it with: pip install anthropic[vertex]"
                ) from e

            if not self._claude_project:
                raise ValueError(
                    "GCP project not configured for Claude on Vertex AI. "
                    "Set ANTHROPIC_VERTEX_PROJECT_ID environment variable."
                )

            self._claude_client = AsyncAnthropicVertex(
                project_id=self._claude_project,
                region=self._claude_region,
            )

        return self._claude_client

    def _load_credentials(self) -> Any:
        """Load credentials from environment or ADC.

        The google-genai SDK handles credential loading automatically:
        1. Checks GOOGLE_APPLICATION_CREDENTIALS (service account or ADC file)
        2. Falls back to Application Default Credentials (ADC)

        We only need to explicitly load credentials if we want to use
        a specific service account file that's NOT in the standard location.

        Returns:
            google.auth.credentials.Credentials or None (let SDK handle it)
        """
        # Let the SDK handle credential loading automatically
        # It supports both service account files and ADC
        return None

    async def generate(
        self, request: GenerateRequest
    ) -> GenerateResponse | AsyncIterator[GenerateResponse]:
        """Generate a response using Vertex AI.

        Routes to the appropriate SDK based on model type:
        - Claude models: Uses anthropic[vertex] SDK
        - Gemini models: Uses google-genai SDK
        """
        model = request.model or self._default_model

        # Route to appropriate implementation based on model type
        if self._is_claude_model(model):
            return await self._generate_claude(request, model)
        else:
            return await self._generate_gemini(request, model)

    async def _generate_gemini(
        self, request: GenerateRequest, model: str
    ) -> GenerateResponse | AsyncIterator[GenerateResponse]:
        """Generate response using Gemini via google-genai SDK."""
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

        # Handle structured output
        if request.structured_output:
            if self._model_supports_structured_output(model):
                config["response_mime_type"] = "application/json"
                config["response_schema"] = _strip_schema_meta_fields(
                    dict(request.structured_output.json_schema)
                )
            elif self._is_legacy_model(model):
                config["response_mime_type"] = "application/json"

        # Handle reasoning/thinking configuration
        if request.reasoning and request.reasoning.enabled:
            if request.reasoning.thinking_level:
                config["thinking_config"] = {
                    "thinking_level": request.reasoning.thinking_level.upper(),
                }
            elif request.reasoning.budget_tokens:
                max_budget = 24576
                budget = min(request.reasoning.budget_tokens, max_budget)
                if request.reasoning.budget_tokens > max_budget:
                    logger.warning(
                        "Vertex AI thinking_budget capped from %d to %d (provider maximum)",
                        request.reasoning.budget_tokens,
                        max_budget,
                    )
                config["thinking_config"] = {
                    "thinking_budget": budget,
                }
            else:
                config["thinking_config"] = {
                    "thinking_level": "MEDIUM",
                }

        client = self._get_gemini_client(timeout_ms=self._client_timeout_ms(request))
        try:
            cache_metadata = await self._prepare_cached_content(client, model, request, config)
        except BaseException:
            await _close_request_client(client, self._gemini_client)
            raise

        if request.stream:
            return self._generate_stream_with_cache_lifecycle(
                client, model, contents, config, request, cache_metadata
            )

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
                await _close_request_client(client, self._gemini_client)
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
                await _close_request_client(client, self._gemini_client)
        if completed and cache_metadata is not None:
            yield GenerateResponse(prompt_cache=cache_metadata)

    async def _generate_stream(
        self, client: Any, model: str, contents: Any, config: dict[str, Any]
    ) -> AsyncIterator[GenerateResponse]:
        """Stream responses from Vertex AI."""
        stream = await client.aio.models.generate_content_stream(
            model=model,
            contents=contents,
            config=config if config else None,
        )
        async for chunk in stream:
            yield self._parse_response(chunk, preserve_whitespace=True)

    def _parse_response(
        self,
        response: Any,
        *,
        prompt_cache: dict[str, Any] | None = None,
        preserve_whitespace: bool = False,
    ) -> GenerateResponse:
        """Parse Vertex AI response."""
        candidates = getattr(response, "candidates", None) or []
        candidate = candidates[0] if candidates else None
        candidate_content = getattr(candidate, "content", None)
        parts = getattr(candidate_content, "parts", None) or []
        text_parts = []
        tool_calls = []
        # SDK .text drops non-text parts and can log warnings. Read parts directly
        # so tool-only responses remain diagnosable without exposing thoughts.
        for part in parts:
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str) and not getattr(part, "thought", False):
                text_parts.append(part_text)
            function_call = getattr(part, "function_call", None)
            if function_call is not None:
                tool_calls.append(
                    {
                        "id": getattr(function_call, "id", None),
                        "type": "function",
                        "function": {
                            "name": function_call.name,
                            "arguments": function_call.args or {},
                        },
                    }
                )
        text = "".join(text_parts)
        # Stream separators must survive concatenation; only whole answers can
        # normalize whitespace-only text to an empty response.
        answer_text = text if text_parts and (preserve_whitespace or text.strip()) else None

        usage = None
        usage_verified = False
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            um = response.usage_metadata
            usage_verified = token_usage_reconciles(
                getattr(um, "prompt_token_count", None),
                getattr(um, "candidates_token_count", None),
                getattr(um, "total_token_count", None),
                0 if getattr(um, "thoughts_token_count", None) is None else um.thoughts_token_count,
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
        fr = getattr(candidate, "finish_reason", None)
        if fr:
            finish_reason = str(getattr(fr, "value", fr))

        return GenerateResponse(
            text=answer_text,
            content=answer_text,
            tool_calls=tool_calls or None,
            usage=usage,
            usage_invalid=usage is not None and not usage_verified,
            usage_verified=usage_verified,
            finish_reason=finish_reason,
            raw=response,
            prompt_cache=prompt_cache,
        )

    async def _generate_claude(
        self, request: GenerateRequest, model: str
    ) -> GenerateResponse | AsyncIterator[GenerateResponse]:
        """Generate response using Claude via anthropic[vertex] SDK."""
        client = self._get_claude_client()
        thinking_enabled = bool(request.reasoning and request.reasoning.enabled)
        unsupported_temperature = _anthropic_temperature_unsupported_reason(
            _normalize_vertex_model(model),
            request.temperature,
            thinking_enabled=thinking_enabled,
        )
        if unsupported_temperature and not thinking_enabled:
            raise ValueError(unsupported_temperature)
        if unsupported_temperature:
            logger.warning("Dropping Vertex Claude temperature: %s", unsupported_temperature)

        # Build messages
        messages = []
        system = None
        if request.messages:
            for m in request.messages:
                if m.role == "system":
                    system = m.content
                else:
                    messages.append({"role": m.role, "content": m.content})
        elif request.prompt:
            messages = [{"role": "user", "content": request.prompt}]
        else:
            raise ValueError("Either 'messages' or 'prompt' must be provided")

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": request.max_tokens or 4096,
        }

        if system:
            kwargs["system"] = system
        if request.temperature is not None and not thinking_enabled:
            kwargs["temperature"] = request.temperature
        if request.stop:
            kwargs["stop_sequences"] = list(request.stop)
        if request.tools:
            kwargs["tools"] = list(request.tools)
        cache_control = _cache_control_for_request(request)
        if cache_control is not None:
            kwargs["extra_body"] = {"cache_control": cache_control}

        # Handle structured output for Claude 4.x models
        use_beta = False
        if request.structured_output:
            if self._claude_model_supports_structured_output(model):
                use_beta = True
                kwargs["output_format"] = {
                    "type": "json_schema",
                    "schema": _prepare_schema_for_anthropic(
                        dict(request.structured_output.json_schema)
                    ),
                }

        # Handle reasoning/thinking for Claude
        if request.reasoning and request.reasoning.enabled:
            use_beta = True
            budget = request.reasoning.budget_tokens or 8192
            budget = max(min(budget, 128000), 1024)  # Clamp to valid range
            if request.reasoning.budget_tokens and request.reasoning.budget_tokens != budget:
                logger.warning(
                    "Anthropic budget_tokens clamped from %d to %d (valid range: 1024-128000)",
                    request.reasoning.budget_tokens,
                    budget,
                )
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": budget,
            }

        if request.stream:
            return self._generate_claude_stream(client, kwargs, use_beta=use_beta)

        if use_beta:
            beta_messages = _beta_messages(client)
            kwargs = _adapt_sdk_kwargs(beta_messages.create, kwargs)
            response = await beta_messages.create(
                betas=[STRUCTURED_OUTPUTS_BETA],
                **kwargs,
            )
        else:
            kwargs = _adapt_sdk_kwargs(client.messages.create, kwargs)
            response = await client.messages.create(**kwargs)
        return self._parse_claude_response(response)

    async def _generate_claude_stream(
        self, client: Any, kwargs: dict[str, Any], *, use_beta: bool = False
    ) -> AsyncIterator[GenerateResponse]:
        """Stream responses from Claude on Vertex AI."""
        if use_beta:
            beta_messages = _beta_messages(client)
            kwargs = _adapt_sdk_kwargs(beta_messages.stream, kwargs)
            async with beta_messages.stream(betas=[STRUCTURED_OUTPUTS_BETA], **kwargs) as stream:
                async for text in stream.text_stream:
                    yield GenerateResponse(text=text, content=text)
                final_message = getattr(stream, "get_final_message", None)
                if callable(final_message):
                    final = self._parse_claude_response(await final_message())
                    yield GenerateResponse(
                        usage=final.usage,
                        usage_verified=final.usage_verified,
                        finish_reason=final.finish_reason,
                    )
        else:
            kwargs = _adapt_sdk_kwargs(client.messages.stream, kwargs)
            async with client.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    yield GenerateResponse(text=text, content=text)
                final_message = getattr(stream, "get_final_message", None)
                if callable(final_message):
                    final = self._parse_claude_response(await final_message())
                    yield GenerateResponse(
                        usage=final.usage,
                        usage_verified=final.usage_verified,
                        finish_reason=final.finish_reason,
                    )

    def _parse_claude_response(self, response: Any) -> GenerateResponse:
        """Parse Claude API response."""
        text = ""
        tool_calls = None

        for block in response.content:
            if hasattr(block, "text"):
                text += block.text
            elif hasattr(block, "type") and block.type == "tool_use":
                if tool_calls is None:
                    tool_calls = []
                tool_calls.append(
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {"name": block.name, "arguments": block.input},
                    }
                )

        usage = None
        usage_verified = False
        if hasattr(response, "usage") and response.usage:
            usage_verified = token_counts_present(
                getattr(response.usage, "input_tokens", None),
                getattr(response.usage, "output_tokens", None),
                getattr(response.usage, "cache_read_input_tokens", None),
                getattr(response.usage, "cache_creation_input_tokens", None),
            )
            input_tokens = response.usage.input_tokens or 0
            cache_read_tokens = getattr(response.usage, "cache_read_input_tokens", 0) or 0
            cache_creation_tokens = getattr(response.usage, "cache_creation_input_tokens", 0) or 0
            output_tokens = response.usage.output_tokens or 0
            prompt_tokens = input_tokens + cache_read_tokens + cache_creation_tokens
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": prompt_tokens + output_tokens,
            }
            if token_counts_present(getattr(response.usage, "cache_read_input_tokens", None)):
                usage["cache_read_tokens"] = cache_read_tokens
            if token_counts_present(getattr(response.usage, "cache_creation_input_tokens", None)):
                usage["cache_creation_tokens"] = cache_creation_tokens

        return GenerateResponse(
            text=text,
            content=text,
            tool_calls=tool_calls,
            usage=usage,
            usage_verified=usage_verified,
            model=response.model,
            finish_reason=response.stop_reason,
            raw=response,
        )

    def _claude_model_supports_structured_output(self, model: str) -> bool:
        """Check if a Claude model supports structured output."""
        # Strip version suffix (e.g., "claude-opus-4-5@20251101" -> "claude-opus-4-5")
        base_model = model.split("@")[0] if "@" in model else model
        if base_model in ANTHROPIC_STRUCTURED_OUTPUT_MODELS:
            return True
        return any(base_model.startswith(prefix) for prefix in ANTHROPIC_STRUCTURED_OUTPUT_PREFIXES)

    def _model_supports_structured_output(self, model: str) -> bool:
        """Check if a Gemini model supports structured output with response_schema."""
        return any(
            _normalize_gemini_model(model).startswith(prefix)
            for prefix in STRUCTURED_OUTPUT_MODEL_PREFIXES
        )

    def _is_legacy_model(self, model: str) -> bool:
        """Check if a model only supports simple JSON mode (no schema)."""
        return any(
            _normalize_gemini_model(model).startswith(prefix) for prefix in LEGACY_MODEL_PREFIXES
        )

    async def supports(self, capability: str) -> bool:
        """Check if the provider supports a capability."""
        return self.supports_capability(capability)

    async def doctor(self) -> DoctorResult:
        """Perform a health check on Vertex AI.

        Checks the appropriate backend based on the configured default model:
        - Claude models: Checks anthropic[vertex] SDK
        - Gemini models: Checks google-genai SDK
        """
        start_time = time.time()
        model = self._default_model

        if self._is_claude_model(model):
            return await self._doctor_claude(start_time)
        else:
            return await self._doctor_gemini(start_time)

    async def _doctor_gemini(self, start_time: float) -> DoctorResult:
        """Health check for Gemini on Vertex AI."""
        if not self._project:
            return DoctorResult(
                ok=False,
                message="GOOGLE_CLOUD_PROJECT environment variable not set",
                details={"error": "missing_project"},
            )

        try:
            from google import genai
        except ImportError:
            return DoctorResult(
                ok=False,
                message=("google-genai not installed. Run: pip install the-llm-council[vertex]"),
                details={"error": "missing_package"},
            )

        try:
            client = self._get_gemini_client()
            # List models to verify credentials work
            list(client.models.list())
            latency_ms = (time.time() - start_time) * 1000

            msg = (
                f"Vertex AI Gemini is accessible "
                f"(project: {self._project}, "
                f"location: {self._location}, "
                f"model: {self._default_model})"
            )
            return DoctorResult(
                ok=True,
                message=msg,
                latency_ms=latency_ms,
            )
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            error_msg = str(e)

            if "credentials" in error_msg.lower() or "authentication" in error_msg.lower():
                help_msg = (
                    "Authentication failed. Either:\n"
                    "  1. Run 'gcloud auth application-default login', or\n"
                    "  2. Set GOOGLE_APPLICATION_CREDENTIALS"
                )
            elif "permission" in error_msg.lower():
                help_msg = (
                    "Permission denied. Ensure credentials have "
                    f"Vertex AI access in project '{self._project}'"
                )
            else:
                help_msg = error_msg

            return DoctorResult(
                ok=False,
                message=f"API error: {help_msg}",
                latency_ms=latency_ms,
                details={"error": error_msg},
            )

    async def _doctor_claude(self, start_time: float) -> DoctorResult:
        """Health check for Claude on Vertex AI."""
        if not self._claude_project:
            return DoctorResult(
                ok=False,
                message=("ANTHROPIC_VERTEX_PROJECT_ID environment variable not set"),
                details={"error": "missing_project"},
            )

        try:
            from anthropic import AsyncAnthropicVertex
        except ImportError:
            return DoctorResult(
                ok=False,
                message=("anthropic[vertex] not installed. Run: pip install anthropic[vertex]"),
                details={"error": "missing_package"},
            )

        try:
            client = self._get_claude_client()
            # Minimal API call to verify credentials
            await client.messages.create(
                model=self._default_model,
                max_tokens=1,
                messages=[{"role": "user", "content": "Hi"}],
            )
            latency_ms = (time.time() - start_time) * 1000

            msg = (
                f"Vertex AI Claude is accessible "
                f"(project: {self._claude_project}, "
                f"region: {self._claude_region}, "
                f"model: {self._default_model})"
            )
            return DoctorResult(
                ok=True,
                message=msg,
                latency_ms=latency_ms,
            )
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            error_msg = str(e)

            if "credentials" in error_msg.lower() or "authentication" in error_msg.lower():
                help_msg = (
                    "Authentication failed. Either:\n"
                    "  1. Run 'gcloud auth application-default login', or\n"
                    "  2. Set GOOGLE_APPLICATION_CREDENTIALS"
                )
            elif "permission" in error_msg.lower():
                help_msg = (
                    "Permission denied. Ensure credentials have "
                    "Vertex AI access in project "
                    f"'{self._claude_project}'"
                )
            else:
                help_msg = error_msg

            return DoctorResult(
                ok=False,
                message=f"API error: {help_msg}",
                latency_ms=latency_ms,
                details={"error": error_msg},
            )


def _register() -> None:
    """Register the Vertex AI provider with the global registry."""
    from llm_council.providers.registry import get_registry

    registry = get_registry()
    with contextlib.suppress(ValueError):
        registry.register_provider("vertex-ai", VertexAIProvider)


_register()
