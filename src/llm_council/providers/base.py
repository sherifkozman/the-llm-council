"""Base provider adapter definitions for llm-council."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping, Sequence
from enum import Enum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ErrorType(str, Enum):
    """Classification of provider invocation errors.

    Used to determine retry behavior and provide actionable error messages.
    Non-retryable errors (BILLING, AUTH, CLI_NOT_FOUND) should fail fast.
    """

    NONE = "none"
    TIMEOUT = "timeout"
    PROVIDER_BUSY = "provider_busy"
    CLI_NOT_FOUND = "cli_not_found"
    BILLING = "billing"  # Credits exhausted, payment required
    RATE_LIMIT = "rate_limit"  # Too many requests (429)
    AUTH = "auth"  # API key invalid or missing
    MODEL_UNAVAILABLE = "model_unavailable"
    NETWORK = "network"
    EMPTY_RESPONSE = "empty_response"
    COMPATIBILITY = "compatibility"
    RECORD_UNAVAILABLE = "record_unavailable"
    BAD_REQUEST = "bad_request"
    SCHEMA_UNSUPPORTED = "schema_unsupported"
    CONFIGURATION = "configuration"
    UNKNOWN = "unknown"


# Error types for which repeating the same call is not useful.
NON_RETRYABLE_ERRORS = frozenset(
    {
        ErrorType.BILLING,
        ErrorType.AUTH,
        ErrorType.CLI_NOT_FOUND,
        ErrorType.EMPTY_RESPONSE,
        ErrorType.PROVIDER_BUSY,
        ErrorType.COMPATIBILITY,
        ErrorType.RECORD_UNAVAILABLE,
        ErrorType.BAD_REQUEST,
        ErrorType.SCHEMA_UNSUPPORTED,
        ErrorType.CONFIGURATION,
    }
)

# Patterns to detect specific error types from error messages
_BILLING_PATTERNS = (
    "insufficient_quota",
    "billing",
    "payment",
    "exceeded your current quota",
    "insufficient credits",
    "requires more credits",
    "credit balance is too low",
    "account has been suspended",
    "payment required",
    "plan does not include",
    "upgrade your plan",
)

_RATE_LIMIT_PATTERNS = (
    "rate_limit",
    "rate limit",
    "too many requests",
    "429",
    "throttl",
)

_AUTH_PATTERNS = (
    "invalid_api_key",
    "invalid api key",
    "unauthorized",
    "authentication",
    "api key not found",
    "not logged in",
    "401",
)

_MODEL_UNAVAILABLE_PATTERNS = (
    "model not found",
    "model_not_found",
    "does not exist",
    "model is not supported when using codex with a chatgpt account",
    "not supported when using codex with a chatgpt account",
    "unsupported model",
    "publisher model",
    "project does not have access to it",
)

_TIMEOUT_PATTERNS = (
    "timeout",
    "timed out",
    "read timed out",
    "request timed out",
    "deadline exceeded",
    "deadline_exceeded",
    "deadline expired",
)

_NETWORK_PATTERNS = (
    "connection",
    "network",
    "dns",
    "socket",
    "ssl",
    "econnrefused",
    "econnreset",
    "etimedout",
    "did not complete",
)

# Server/API errors that are typically transient and retryable
_SERVER_ERROR_PATTERNS = (
    "500",
    "502",
    "503",
    "504",
    "internal server error",
    "bad gateway",
    "service unavailable",
    "selected model is at capacity",
    "server error",
    "overloaded_error",
    "overloaded",
    "api_error",
)


def provider_error_chain(error: BaseException | str) -> Iterator[BaseException]:
    """Visit explicit causes once, including errors wrapped by an SDK or policy."""
    seen: set[int] = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        seen.add(id(error))
        yield error
        if error.__cause__ is None:
            break
        error = error.__cause__


def provider_http_status(error: BaseException | str) -> int | None:
    """Keep provider HTTP errors recognizable after a policy abort wraps them."""
    for cause in provider_error_chain(error):
        response = getattr(cause, "response", None)
        for status in (
            getattr(response, "status_code", None),
            getattr(response, "status", None),
            getattr(cause, "status_code", None),
            getattr(cause, "code", None),
        ):
            if isinstance(status, int) and 100 <= status <= 599:
                return status
    return None


def classify_provider_error(error: Exception | str, detail: str | None = None) -> ErrorType:
    """Prefer an HTTP response status to ambiguous text from the upstream service."""
    status = provider_http_status(error)
    if status is not None:
        if status == 429:
            return ErrorType.RATE_LIMIT
        if status in (408, 504):
            return ErrorType.TIMEOUT
        if 500 <= status < 600:
            return ErrorType.NETWORK
        if status in (401, 403):
            return ErrorType.AUTH
        if status == 402:
            return ErrorType.BILLING
        if status == 400:
            return ErrorType.BAD_REQUEST
    return classify_error(detail or str(error))


def classify_error(error_text: str, return_code: int = -1) -> ErrorType:
    """Classify an error based on error text and return code.

    Args:
        error_text: Error message or stderr output
        return_code: Process return code (0 = success)

    Returns:
        ErrorType classification for the error
    """
    if not error_text and return_code == 0:
        return ErrorType.NONE

    error_lower = error_text.lower() if error_text else ""

    if "openrouter_schema_unsupported:" in error_lower:
        return ErrorType.SCHEMA_UNSUPPORTED
    if "openrouter_bad_request:" in error_lower:
        return ErrorType.BAD_REQUEST
    if "codex compatibility record unavailable" in error_lower:
        return ErrorType.RECORD_UNAVAILABLE
    if "codex" in error_lower and (
        "compatibility record" in error_lower or "requires a qualified cli version" in error_lower
    ):
        return ErrorType.COMPATIBILITY
    if any(
        text in error_lower
        for text in (
            "claude unsupported subscription gateway auth source",
            "claude unsupported gateway auth source",
            "claude contradictory api key and oauth auth sources",
            "claude unsupported backend selector",
        )
    ):
        return ErrorType.CONFIGURATION
    if "empty_response:" in error_lower:
        return ErrorType.EMPTY_RESPONSE
    if any(
        part.removeprefix("timeouterror: ").startswith("provider_busy:")
        for part in error_lower.split(" | caused by: ")
    ):
        return ErrorType.PROVIDER_BUSY

    # Check billing errors first (most critical, don't waste money retrying)
    for pattern in _BILLING_PATTERNS:
        if pattern.lower() in error_lower:
            return ErrorType.BILLING

    # Check rate limiting (retryable with backoff)
    for pattern in _RATE_LIMIT_PATTERNS:
        if pattern.lower() in error_lower:
            return ErrorType.RATE_LIMIT

    # Check auth errors (permanent, fix API key)
    for pattern in _AUTH_PATTERNS:
        if pattern.lower() in error_lower:
            return ErrorType.AUTH

    # Check model availability
    for pattern in _MODEL_UNAVAILABLE_PATTERNS:
        if pattern.lower() in error_lower:
            return ErrorType.MODEL_UNAVAILABLE

    # Check timeouts before general network issues so read/deadline failures retry correctly
    for pattern in _TIMEOUT_PATTERNS:
        if pattern in error_lower:
            return ErrorType.TIMEOUT

    # Check for network issues (retryable)
    for pattern in _NETWORK_PATTERNS:
        if pattern in error_lower:
            return ErrorType.NETWORK

    # Check for server/API errors (transient, retryable like network)
    for pattern in _SERVER_ERROR_PATTERNS:
        if pattern in error_lower:
            return ErrorType.NETWORK

    return ErrorType.UNKNOWN


def get_billing_help_url(provider: str) -> str:
    """Get the billing help URL for a provider.

    Args:
        provider: Provider name (e.g., "openai", "anthropic", "gemini")

    Returns:
        URL to the provider's billing page
    """
    urls = {
        "openai": "https://platform.openai.com/account/billing",
        "codex": "https://platform.openai.com/account/billing",
        "codex-cli": "https://platform.openai.com/account/billing",
        "anthropic": "https://console.anthropic.com/settings/billing",
        "claude": "https://console.anthropic.com/settings/billing",
        "claude-code": "https://console.anthropic.com/settings/billing",
        "google": "https://console.cloud.google.com/billing",
        "gemini": "https://console.cloud.google.com/billing",
        "gemini-cli": "https://console.cloud.google.com/billing",
        "openrouter": "https://openrouter.ai/account/credits",
    }
    return urls.get(provider.lower(), "Check your provider's billing page")


class ProviderCapabilities(BaseModel):
    """Capability flags and limits for a provider adapter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    streaming: bool = Field(default=False, description="Supports server-side streaming responses.")
    tool_use: bool = Field(default=False, description="Supports tool/function calling.")
    structured_output: bool = Field(
        default=False, description="Supports structured response formats like JSON schema."
    )
    multimodal: bool = Field(default=False, description="Supports non-text inputs like images.")
    max_tokens: int | None = Field(
        default=None, description="Maximum tokens per response if enforced by the provider."
    )
    prompt_caching: Literal["none", "implicit", "explicit", "context_object", "passthrough"] = (
        Field(
            default="none",
            description=(
                "Prompt-cache support shape: none, implicit, explicit, context_object, or passthrough."
            ),
        )
    )


ProviderCapabilityName = Literal[
    "streaming",
    "tool_use",
    "structured_output",
    "multimodal",
    "max_tokens",
    "prompt_caching",
]


class Message(BaseModel):
    """Canonical message format used across providers."""

    model_config = ConfigDict(extra="allow", frozen=True)

    role: str = Field(..., description="Message role (e.g. system, user, assistant, tool).")
    content: Any = Field(..., description="Message content, usually string or structured blocks.")
    name: str | None = Field(default=None, description="Optional name for the message author.")


class StructuredOutputConfig(BaseModel):
    """Configuration for structured output (JSON schema) requests.

    This provides a provider-agnostic representation that each provider
    transforms to their native API format:
    - OpenAI/OpenRouter: response_format.json_schema wrapper
    - Anthropic: output_format with beta header
    - Google: generation_config.responseJsonSchema
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    json_schema: Mapping[str, Any] = Field(..., description="The JSON Schema to enforce.")
    name: str = Field(
        default="council_output",
        description="Schema name (required by OpenAI/OpenRouter, ignored by others).",
    )
    strict: bool = Field(
        default=True,
        description="Enforce strict schema adherence where supported.",
    )


class PromptCacheConfig(BaseModel):
    """Configuration for provider-managed prompt caching.

    Automatic cache controls are used by Anthropic-style providers. Cached-content
    mode targets Google Gemini/Vertex cached-content resources. Callers may
    provide an existing resource name or ask the adapter to create a temporary
    resource from explicit stable source text.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(
        default=True,
        description="Enable provider-managed prompt caching for this request.",
    )
    mode: Literal["auto", "cached_content"] = Field(
        default="auto",
        description="Prompt-cache mode. cached_content requires cached_content_name.",
    )
    ttl: Literal["5m", "1h"] = Field(
        default="5m",
        description="Requested cache lifetime where supported.",
    )
    cached_content_name: str | None = Field(
        default=None,
        description="Provider cache resource name for Gemini/Vertex cached-content mode.",
    )
    create_if_missing: bool = Field(
        default=False,
        description="Create a cached-content resource when cached_content_name is absent.",
    )
    refresh_ttl: bool = Field(
        default=False,
        description="Refresh cached-content TTL before generation where supported.",
    )
    delete_after: bool = Field(
        default=False,
        description="Best-effort delete of the cached-content resource after generation.",
    )
    source_text: str | None = Field(
        default=None,
        description="Stable source text used when creating a cached-content resource.",
    )
    display_name: str | None = Field(
        default=None,
        description="Optional provider display name for created cached-content resources.",
    )

    @model_validator(mode="after")
    def _validate_cached_content(self) -> PromptCacheConfig:
        if self.mode == "cached_content":
            if self.cached_content_name and "cachedContents/" not in self.cached_content_name:
                raise ValueError("cached_content_name must be a cachedContents resource name.")
            if self.create_if_missing and not self.source_text:
                raise ValueError("cached_content create_if_missing requires explicit source_text.")
            if not self.cached_content_name and not self.create_if_missing:
                raise ValueError(
                    "cached_content mode requires cached_content_name or create_if_missing."
                )
        elif (
            self.cached_content_name is not None
            or self.create_if_missing
            or self.refresh_ttl
            or self.delete_after
            or self.source_text is not None
            or self.display_name is not None
        ):
            raise ValueError("cached-content lifecycle fields require mode='cached_content'.")
        return self


class ReasoningConfig(BaseModel):
    """Configuration for reasoning/thinking mode.

    This provides a provider-agnostic representation for extended reasoning
    that each provider transforms to their native API format:
    - OpenAI: reasoning_effort parameter for o-series models
    - Anthropic: thinking block with budget_tokens
    - Google: thinking_config with thinking_level or thinking_budget
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Enable reasoning/thinking mode for this request.",
    )
    effort: Literal["low", "medium", "high", "none"] | None = Field(
        default=None,
        description="OpenAI reasoning effort level (low/medium/high, 'none' for GPT-5.2+).",
    )
    budget_tokens: int | None = Field(
        default=None,
        ge=1024,
        le=128000,
        description="Anthropic thinking budget in tokens (1024-128000).",
    )
    thinking_level: Literal["minimal", "low", "medium", "high"] | None = Field(
        default=None,
        description="Google Gemini 3.x thinking level.",
    )


class GenerateRequest(BaseModel):
    """Input parameters for a text generation request."""

    model_config = ConfigDict(extra="allow")

    model: str | None = Field(default=None, description="Provider model identifier.")
    prompt: str | None = Field(default=None, description="Prompt string for simple use cases.")
    messages: Sequence[Message] | None = Field(
        default=None, description="Chat-style message sequence."
    )
    timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Optional provider request timeout in seconds.",
    )
    max_tokens: int | None = Field(default=None, description="Maximum tokens to generate.")
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stop: Sequence[str] | None = Field(default=None, description="Stop sequences.")
    stream: bool = Field(default=False, description="Request server-side streaming.")
    tools: Sequence[Mapping[str, Any]] | None = Field(
        default=None, description="Tool definitions for tool-use capable models."
    )
    tool_choice: Any | None = Field(default=None, description="Tool choice preference.")
    response_format: Mapping[str, Any] | None = Field(
        default=None,
        description="Legacy structured output constraints (use structured_output instead).",
    )
    structured_output: StructuredOutputConfig | None = Field(
        default=None,
        description=(
            "Structured output configuration. Each provider transforms this to their native format."
        ),
    )
    prompt_cache: PromptCacheConfig | None = Field(
        default=None,
        description=(
            "Optional provider-managed prompt-cache request. Only implemented providers honor it."
        ),
    )
    reasoning: ReasoningConfig | None = Field(
        default=None,
        description=(
            "Reasoning/thinking configuration. Each provider transforms this"
            " to their native format."
        ),
    )
    metadata: Mapping[str, Any] | None = Field(default=None, description="Arbitrary metadata.")

    @model_validator(mode="after")
    def _validate_input(self) -> GenerateRequest:
        """Ensure at least one input modality (prompt or messages) is provided."""

        if not self.prompt and not self.messages:
            raise ValueError("Either 'prompt' or 'messages' must be provided.")
        return self


def token_counts_present(*counts: Any) -> bool:
    """Check that source counters are explicit nonnegative integers."""
    return all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in counts)


def cache_read_reconciles(prompt: Any, cached: Any) -> bool:
    """Cached prompt tokens must be an explicit subset of the prompt when reported."""
    return cached is None or (token_counts_present(prompt, cached) and cached <= prompt)


def token_usage_reconciles(prompt: Any, completion: Any, total: Any, reasoning: Any = 0) -> bool:
    """Verify explicit nonnegative counters reconcile without inventing missing usage."""
    counts = (prompt, completion, total, reasoning)
    if not token_counts_present(*counts):
        return False
    return bool(total == prompt + completion + reasoning)


class GenerateResponse(BaseModel):
    """Provider-agnostic response payload for a generation call."""

    model_config = ConfigDict(extra="allow")

    text: str | None = Field(default=None, description="Primary text response.")
    content: Any | None = Field(
        default=None, description="Structured content payload for non-text outputs."
    )
    tool_calls: Any | None = Field(default=None, description="Tool call payloads if applicable.")
    usage: Mapping[str, int] | None = Field(
        default=None, description="Token usage information (prompt/completion/total)."
    )
    usage_invalid: bool = Field(
        default=False, description="Provider supplied malformed or incomplete usage."
    )
    usage_verified: bool = Field(
        default=False,
        description="Both input and output token counts were present in the source usage.",
    )
    model: str | None = Field(default=None, description="Resolved model identifier.")
    finish_reason: str | None = Field(default=None, description="Stop reason.")
    raw: Any | None = Field(default=None, description="Raw provider response for debugging.")
    prompt_cache: Mapping[str, Any] | None = Field(
        default=None,
        description="Provider prompt-cache lifecycle metadata, when returned by the adapter.",
    )


GenerateResult = GenerateResponse | AsyncIterator[GenerateResponse]


def ensure_text_response(response: GenerateResponse, *, provider: str, phase: str) -> None:
    """Reject empty generation without disclosing raw responses or tool arguments."""
    if (response.text or "").strip():
        return
    finish_reason = (response.finish_reason or "unknown").lower()
    if finish_reason not in {
        "unknown",
        "stop",
        "length",
        "max_tokens",
        "end_turn",
        "tool_use",
        "tool_calls",
        "safety",
        "recitation",
        "content_filter",
        "error",
        "malformed_function_call",
        "unexpected_tool_call",
        "other",
    }:
        finish_reason = "unrecognized"
    usage_details = ""
    if (
        finish_reason in {"length", "max_tokens"}
        and response.usage
        and response.usage_verified
        and not response.usage_invalid
    ):
        for key in ("reasoning_tokens", "completion_tokens"):
            count = response.usage.get(key)
            if token_counts_present(count):
                usage_details += f"; {key}={count}"
    raise RuntimeError(
        f"empty_response: {provider} {phase} returned no usable text; "
        f"finish_reason={finish_reason}; "
        f"tool_calls_present={str(bool(response.tool_calls)).lower()}{usage_details}"
    )


class DoctorResult(BaseModel):
    """Health check result for providers."""

    model_config = ConfigDict(extra="allow", frozen=True)

    ok: bool = Field(..., description="Whether the provider is healthy.")
    message: str | None = Field(default=None, description="Optional status message.")
    latency_ms: float | None = Field(
        default=None, description="Measured latency in milliseconds for the health check."
    )
    details: Mapping[str, Any] | None = Field(
        default=None, description="Additional diagnostic details."
    )


class ProviderAdapter(ABC):
    """Abstract base class for LLM provider adapters.

    Implementations should:
    - set :attr:`name` to a stable, unique provider identifier (e.g. "openai", "anthropic")
    - set :attr:`capabilities` to a :class:`ProviderCapabilities` instance
    - implement async :meth:`generate`, async :meth:`supports`, and async :meth:`doctor`

    Capability semantics:
    - Boolean capabilities (e.g. ``streaming``) are supported when the
      corresponding flag is ``True``.
    - ``max_tokens`` is treated as supported when it is not ``None``
      (i.e. the provider exposes a known limit).
    - ``prompt_caching`` is treated as supported when its support shape is
      not ``"none"``.
    """

    name: ClassVar[str]
    capabilities: ClassVar[ProviderCapabilities]

    def resolve_model(self, requested: str | None) -> str | None:
        """Resolve the instantiated adapter's model without I/O or changing defaults.

        Built-ins keep their selected default in ``_default_model``. Other adapters
        may override this hook; an unknown default remains unknown.
        """
        if requested:
            return requested
        default = getattr(self, "_default_model", None)
        return default if isinstance(default, str) else None

    @abstractmethod
    async def generate(self, request: GenerateRequest) -> GenerateResult:
        """Generate a response for the given request."""

    @abstractmethod
    async def supports(self, capability: ProviderCapabilityName | str) -> bool:
        """Return True if the provider supports the given capability name.

        Implementations typically check :attr:`capabilities`. For consistent behavior across
        adapters (notably for ``max_tokens``), consider delegating to
        :meth:`supports_capability`.
        """

    @abstractmethod
    async def doctor(self) -> DoctorResult:
        """Perform a provider health check and return the result."""

    @classmethod
    def capability_names(cls) -> Iterable[str]:
        """Return supported capability attribute names."""

        return ProviderCapabilities.model_fields.keys()

    @classmethod
    def supports_capability_name(cls, capability: str) -> bool:
        """Return True if *capability* is a known capability field name."""

        return capability in ProviderCapabilities.model_fields

    @classmethod
    def supports_capability(cls, capability: ProviderCapabilityName | str) -> bool:
        """Return True if *capability* is supported by this adapter's declared capabilities.

        This helper provides consistent semantics across capability types, especially for
        ``max_tokens`` which is a numeric limit rather than a boolean flag.
        """

        capability_name = str(capability)
        if not cls.supports_capability_name(capability_name):
            return False
        if capability_name == "max_tokens":
            return cls.capabilities.max_tokens is not None
        if capability_name == "prompt_caching":
            return cls.capabilities.prompt_caching != "none"
        return bool(getattr(cls.capabilities, capability_name, False))
