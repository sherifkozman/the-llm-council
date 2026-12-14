"""Tests for provider base classes and registry."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_council.providers.anthropic import (
    DEFAULT_MODEL as ANTHROPIC_DEFAULT_MODEL,
)
from llm_council.providers.anthropic import (
    AnthropicProvider,
    _prepare_schema_for_anthropic,
)
from llm_council.providers.base import (
    DoctorResult,
    ErrorType,
    GenerateRequest,
    GenerateResponse,
    Message,
    PromptCacheConfig,
    ProviderCapabilities,
    ReasoningConfig,
    StructuredOutputConfig,
    classify_error,
)
from llm_council.providers.cli import codex as codex_module
from llm_council.providers.cli.claude_code import ClaudeCodeCLIProvider
from llm_council.providers.cli.codex import CodexCLIProvider
from llm_council.providers.cli.gemini_cli import GeminiCLIProvider
from llm_council.providers.gemini import (
    DEFAULT_MODEL as GEMINI_DEFAULT_MODEL,
)
from llm_council.providers.gemini import (
    GeminiProvider,
)
from llm_council.providers.openai import (
    DEFAULT_MODEL as OPENAI_DEFAULT_MODEL,
)
from llm_council.providers.openai import (
    OpenAIProvider,
)
from llm_council.providers.openrouter import (
    DEFAULT_MODEL as OPENROUTER_DEFAULT_MODEL,
)
from llm_council.providers.openrouter import (
    OpenRouterProvider,
)
from llm_council.providers.registry import ProviderRegistry, get_registry
from llm_council.providers.vertex import VertexAIProvider


@pytest.fixture(autouse=True)
def isolated_codex_unit_runtime(request, tmp_path, monkeypatch):
    if "codex" not in request.node.nodeid.lower():
        return
    # Command/output unit tests mock admission; real admission and snapshot
    # behavior are covered by test_codex_record_admission and snapshot tests.
    monkeypatch.setattr(os, "environ", {"PATH": os.environ["PATH"], "HOME": str(tmp_path)})
    monkeypatch.setenv("CODEX_API_KEY", "dummy-unit-codex-key")
    read_config = CodexCLIProvider._read_native_config

    def config_with_test_model(env):
        config = read_config(env)
        config.setdefault("model", "gpt-5.4")
        return config

    monkeypatch.setattr(
        CodexCLIProvider, "_read_native_config", staticmethod(config_with_test_model)
    )

    @asynccontextmanager
    async def admitted(provider, runtime, request, *, deadline, identity):
        model = provider._model_for_request(request, runtime)
        catalog = json.dumps(
            {
                "models": [
                    {
                        "slug": model,
                        "apply_patch_tool_type": "freeform",
                        "experimental_supported_tools": [],
                        "supported_reasoning_levels": [
                            {"effort": effort}
                            for effort in ("none", "low", "medium", "high", "xhigh", "max", "ultra")
                        ],
                    }
                ]
            }
        ).encode()
        identity["cli_version"] = "codex-cli 0.149.1"
        snapshot = codex_module._CodexSnapshot(
            Path(provider._cli_path), codex_module._SnapshotCleanup(asyncio.get_running_loop())
        )
        yield codex_module._CodexAdmission(
            snapshot,
            "codex-cli 0.149.1",
            catalog,
            b"",
            {},
            {"profile": "generation-legacy-v1"},
        )

    monkeypatch.setattr(CodexCLIProvider, "_admit_recorded_codex", admitted)
    monkeypatch.setattr(codex_module._CodexAdmission, "is_current", lambda self, **kwargs: True)
    monkeypatch.setattr("llm_council.providers.cli.codex.terminate_process_tree", AsyncMock())


@pytest.fixture
def claude_probe_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", {"PATH": os.environ["PATH"], "HOME": str(tmp_path)})
    # These are command-shape tests; real process cleanup has separate regressions.
    monkeypatch.setattr("llm_council.providers.cli.claude_code.terminate_process_tree", AsyncMock())
    version = AsyncMock()
    version.stdin = MagicMock(drain=AsyncMock())
    version.returncode = 0
    version.communicate.return_value = (b"2.1.288 (Claude Code)\n", b"")
    help_process = AsyncMock()
    help_process.stdin = MagicMock(drain=AsyncMock())
    help_process.returncode = 0
    help_process.communicate.return_value = (
        (
            "Options:\n"
            + "\n".join(
                f"  {flag}  Option"
                + (
                    ' (choices: "dontAsk")'
                    if flag.startswith("--permission-mode ")
                    else ' (choices: "none")'
                    if flag.startswith("--permission-prompts ")
                    else ""
                )
                for flag in (
                    "-p",
                    "--output-format <format>",
                    "--model <model>",
                    "--setting-sources <sources>",
                    "--tools <tools...>",
                    "--strict-mcp-config",
                    "--mcp-config <configs...>",
                    "--disable-slash-commands",
                    "--settings <file-or-json>",
                    "--no-chrome",
                    "--no-session-persistence",
                    "--permission-mode <mode>",
                    "--permission-prompts <target>",
                    "--safe-mode",
                )
            )
        ).encode(),
        b"",
    )
    return [version, help_process]


class TestProviderCapabilities:
    """Tests for ProviderCapabilities model."""

    def test_default_capabilities(self):
        """Test default capability values."""
        caps = ProviderCapabilities()
        assert caps.streaming is False
        assert caps.tool_use is False
        assert caps.structured_output is False
        assert caps.multimodal is False
        assert caps.max_tokens is None
        assert caps.prompt_caching == "none"

    def test_custom_capabilities(self):
        """Test custom capability values."""
        caps = ProviderCapabilities(
            streaming=True,
            tool_use=True,
            structured_output=True,
            multimodal=True,
            max_tokens=8192,
            prompt_caching="explicit",
        )
        assert caps.streaming is True
        assert caps.tool_use is True
        assert caps.structured_output is True
        assert caps.multimodal is True
        assert caps.max_tokens == 8192
        assert caps.prompt_caching == "explicit"


class TestMessage:
    """Tests for Message model."""

    def test_user_message(self):
        """Test creating a user message."""
        msg = Message(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"

    def test_system_message(self):
        """Test creating a system message."""
        msg = Message(role="system", content="You are helpful.")
        assert msg.role == "system"
        assert msg.content == "You are helpful."

    def test_assistant_message(self):
        """Test creating an assistant message."""
        msg = Message(role="assistant", content="Hi there!")
        assert msg.role == "assistant"
        assert msg.content == "Hi there!"


class TestGenerateRequest:
    """Tests for GenerateRequest model."""

    def test_minimal_request(self):
        """Test creating a minimal request."""
        req = GenerateRequest(prompt="Hello")
        assert req.prompt == "Hello"
        assert req.messages is None
        assert req.model is None

    def test_request_with_messages(self):
        """Test request with messages."""
        req = GenerateRequest(
            messages=[
                Message(role="user", content="Hello"),
            ],
            model="test-model",
            max_tokens=100,
        )
        assert len(req.messages) == 1
        assert req.model == "test-model"
        assert req.max_tokens == 100

    def test_request_with_all_options(self):
        """Test request with all options."""
        req = GenerateRequest(
            model="test-model",
            messages=[Message(role="user", content="Test")],
            prompt="Fallback prompt",
            max_tokens=500,
            temperature=0.5,
            top_p=0.9,
            stop=["END"],
            stream=True,
        )
        assert req.model == "test-model"
        assert req.temperature == 0.5
        assert req.top_p == 0.9
        assert req.stop == ["END"]
        assert req.stream is True

    def test_request_accepts_prompt_cache_config(self):
        """Test request with automatic prompt-cache config."""
        req = GenerateRequest(
            prompt="Hello",
            prompt_cache=PromptCacheConfig(ttl="1h"),
        )

        assert req.prompt_cache is not None
        assert req.prompt_cache.enabled is True
        assert req.prompt_cache.mode == "auto"
        assert req.prompt_cache.ttl == "1h"

    def test_prompt_cache_rejects_unsupported_ttl(self):
        """Only known provider-safe TTL labels should be accepted."""
        with pytest.raises(ValueError):
            PromptCacheConfig(ttl="24h")

    def test_request_accepts_cached_content_prompt_cache_config(self):
        """Gemini-style cached-content passthrough should be explicit."""
        req = GenerateRequest(
            prompt="Hello",
            prompt_cache=PromptCacheConfig(
                mode="cached_content",
                cached_content_name="cachedContents/example",
            ),
        )

        assert req.prompt_cache is not None
        assert req.prompt_cache.mode == "cached_content"
        assert req.prompt_cache.cached_content_name == "cachedContents/example"

    def test_cached_content_mode_requires_cache_resource_name(self):
        """Cached-content mode should not be valid without a cache resource name."""
        with pytest.raises(ValueError):
            PromptCacheConfig(mode="cached_content")

    def test_cached_content_mode_rejects_non_resource_names(self):
        """Cached-content mode should use provider cache resource names."""
        with pytest.raises(ValueError):
            PromptCacheConfig(mode="cached_content", cached_content_name="local-cache")

    def test_cached_content_lifecycle_create_requires_source_text(self):
        """Creating a cache resource should require explicit stable source text."""
        with pytest.raises(ValueError):
            PromptCacheConfig(mode="cached_content", create_if_missing=True)

    def test_cached_content_lifecycle_accepts_create_refresh_and_cleanup(self):
        """Lifecycle controls should be explicit on cached-content mode."""
        config = PromptCacheConfig(
            mode="cached_content",
            create_if_missing=True,
            refresh_ttl=True,
            delete_after=True,
            source_text="stable context",
            display_name="test cache",
            ttl="5m",
        )

        assert config.create_if_missing is True
        assert config.refresh_ttl is True
        assert config.delete_after is True
        assert config.source_text == "stable context"


class TestGenerateResponse:
    """Tests for GenerateResponse model."""

    def test_basic_response(self):
        """Test creating a basic response."""
        resp = GenerateResponse(text="Hello!", content="Hello!")
        assert resp.text == "Hello!"
        assert resp.content == "Hello!"

    def test_response_with_usage(self):
        """Test response with usage info."""
        resp = GenerateResponse(
            text="Response",
            content="Response",
            usage={"prompt_tokens": 10, "completion_tokens": 5},
            finish_reason="stop",
        )
        assert resp.usage["prompt_tokens"] == 10
        assert resp.usage["completion_tokens"] == 5
        assert resp.finish_reason == "stop"


class TestDoctorResult:
    """Tests for DoctorResult model."""

    def test_healthy_result(self):
        """Test healthy doctor result."""
        result = DoctorResult(ok=True, message="All good", latency_ms=50.0)
        assert result.ok is True
        assert result.message == "All good"
        assert result.latency_ms == 50.0

    def test_unhealthy_result(self):
        """Test unhealthy doctor result."""
        result = DoctorResult(
            ok=False,
            message="Connection failed",
            details={"error": "timeout"},
        )
        assert result.ok is False
        assert result.message == "Connection failed"
        assert result.details["error"] == "timeout"


class TestProviderRegistry:
    """Tests for ProviderRegistry."""

    def test_register_provider(self, mock_provider):
        """Test registering a provider."""
        registry = ProviderRegistry()
        registry.register_provider("test", type(mock_provider))
        assert "test" in registry.list_providers()

    def test_get_provider(self, mock_registry):
        """Test getting a registered provider."""
        provider = mock_registry.get_provider("mock")
        assert provider is not None
        assert provider.name == "mock"

    def test_get_unregistered_provider_raises(self):
        """Test getting unregistered provider raises error."""
        registry = ProviderRegistry()
        with pytest.raises(KeyError, match="not registered"):
            registry.get_provider("nonexistent")

    def test_aliases_resolve_to_cli_providers(self, mock_registry):
        """Friendly aliases should resolve to canonical provider names."""
        assert mock_registry.resolve_name("codex") == "codex"
        assert mock_registry.resolve_name("gemini") == "gemini"
        assert mock_registry.resolve_name("claude") == "claude"
        assert mock_registry.resolve_name("google") == "gemini"
        assert mock_registry.resolve_name("codex-cli") == "codex"
        assert mock_registry.resolve_name("gemini-cli") == "gemini-cli"
        assert mock_registry.resolve_name("claude-code") == "claude"

    def test_list_providers(self, mock_registry):
        """Test listing registered providers."""
        providers = mock_registry.list_providers()
        assert "mock" in providers

    def test_duplicate_registration_with_different_class_raises(self, mock_registry):
        """Test registering same name with different class raises error."""
        # Register a different class with the same name
        from conftest import StreamingMockProvider

        with pytest.raises(ValueError, match="already registered"):
            mock_registry.register_provider("mock", StreamingMockProvider)

    def test_global_registry(self):
        """Test global registry singleton."""
        registry1 = get_registry()
        registry2 = get_registry()
        assert registry1 is registry2


class TestErrorClassification:
    """Tests for shared provider error classification."""

    def test_claude_auth_failure_with_fallback_credit_metadata_is_auth(self):
        message = "Not logged in \u00b7 Please run /login"
        stdout = json.dumps(
            [
                {
                    "type": "assistant",
                    "error": "authentication_failed",
                    "is_api_error_message": True,
                    "message": {
                        "usage": {"fallback_credit": None},
                        "content": [{"type": "text", "text": message}],
                    },
                },
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": True,
                    "result": message,
                    "usage": {"fallback_credit": None},
                },
            ]
        )
        assert classify_error(stdout, 1) == ErrorType.AUTH
        assert classify_error(f"stderr: \nstdout: {stdout}", 1) == ErrorType.AUTH
        provider = ClaudeCodeCLIProvider(cli_path="synthetic")
        with pytest.raises(RuntimeError, match=r"terminal result failed \(auth, exit 1\)"):
            provider._parse_response(1, stdout.encode(), b"", {})

    @pytest.mark.parametrize(
        "message,expected",
        [
            ("Unexpected failure", ErrorType.UNKNOWN),
            ("429 Too many requests", ErrorType.RATE_LIMIT),
        ],
    )
    def test_fallback_credit_metadata_does_not_imply_billing(self, message, expected):
        details = json.dumps({"error": message, "usage": {"fallback_credit": None}})
        assert classify_error(details, 1) == expected

    @pytest.mark.parametrize(
        "message",
        [
            '{"error":{"code":402,"message":"This request requires more credits, '
            'or fewer max_tokens. You requested up to 8192 tokens, but can only afford 4096."}}',
            "Insufficient credits",
            "Your credit balance is too low to access the Anthropic API.",
            "Payment required",
            "insufficient_quota",
        ],
    )
    def test_specific_credit_and_billing_errors_remain_non_retryable(self, message):
        from llm_council.engine.degradation import DegradationAction, DegradationPolicy

        assert classify_error(message, 1) == ErrorType.BILLING
        policy = DegradationPolicy(max_retries=2)
        decision = policy.decide("openrouter", message, "call", 2)
        assert decision.action == DegradationAction.SKIP
        assert policy.get_report().total_retries == 0
        assert decision.fallback_provider is None

    def test_specific_credit_failure_keeps_billing_precedence_over_rate_and_auth(self):
        message = "This request requires more credits. 429 Too many requests. authentication_failed"
        assert classify_error(message, 1) == ErrorType.BILLING

    @pytest.mark.parametrize(
        "message",
        [
            "Selected model is at capacity. Please try a different model.",
            "MODEL UNAVAILABLE: Reading prompt from stdin...\n"
            "Selected model is at capacity. Please try a different model.",
            "The model is currently overloaded. Please try again later.",
            '{"type":"overloaded_error","message":"Overloaded"}',
        ],
    )
    def test_capacity_and_overload_are_transient_server_errors(self, message):
        assert classify_error(message, 1) == ErrorType.NETWORK

    @pytest.mark.parametrize("message", ["capacity", "Invalid capacity setting"])
    def test_bare_capacity_is_not_a_model_or_server_failure(self, message):
        assert classify_error(message, 1) == ErrorType.UNKNOWN

    @pytest.mark.parametrize(
        "prefix,expected",
        [
            ("Billing: insufficient credits. ", ErrorType.BILLING),
            ("401 Unauthorized. ", ErrorType.AUTH),
            ("429 Too many requests. ", ErrorType.RATE_LIMIT),
        ],
    )
    def test_capacity_does_not_override_billing_auth_or_rate_limit(self, prefix, expected):
        message = prefix + "Selected model is at capacity. Please try a different model."
        assert classify_error(message, 1) == expected

    @pytest.mark.parametrize(
        "message",
        [
            "Selected model is at capacity. Please try a different model.",
            "MODEL UNAVAILABLE: Reading prompt from stdin...\n"
            "Selected model is at capacity. Please try a different model.",
            "The model is currently overloaded. Please try again later.",
        ],
    )
    def test_capacity_uses_remaining_retry_then_stops_at_existing_budget(self, message):
        from llm_council.engine.degradation import DegradationAction, DegradationPolicy

        policy = DegradationPolicy(max_retries=2)
        first = policy.decide("codex", "Provider attempt deadline expired", "call", 2)
        assert first.action == DegradationAction.RETRY
        assert 1000 <= first.retry_delay_ms <= 1250

        second = policy.decide("codex", message, "call", 2)
        assert second.action == DegradationAction.RETRY
        assert 2000 <= second.retry_delay_ms <= 2500
        assert second.fallback_provider is None
        event = policy.get_report().failures[-1]
        assert event.error_type == ErrorType.NETWORK
        assert event.retry_count == 1

        exhausted = policy.decide("codex", message, "call", 2)
        assert exhausted.action == DegradationAction.SKIP
        assert exhausted.fallback_provider is None
        assert policy.get_report().total_retries == 2
        assert policy.get_report().failures[-1].retry_count == 2

    @pytest.mark.parametrize("message", ["Unsupported model", "Model not found"])
    def test_unsupported_and_missing_models_still_skip_without_retry(self, message):
        from llm_council.engine.degradation import DegradationAction, DegradationPolicy

        assert classify_error(message, 1) == ErrorType.MODEL_UNAVAILABLE
        policy = DegradationPolicy(max_retries=2)
        decision = policy.decide("codex", message, "call", 2)
        assert decision.action == DegradationAction.SKIP
        assert decision.fallback_provider is None
        assert policy.get_report().total_retries == 0

    def test_classify_timeout_variants(self):
        """Timeout-shaped transport errors should classify as retryable timeouts."""
        assert classify_error("upstream request timed out") == ErrorType.TIMEOUT
        assert classify_error("The operation did not complete (read timed out)") == (
            ErrorType.TIMEOUT
        )
        assert classify_error("504 DEADLINE_EXCEEDED") == ErrorType.TIMEOUT
        assert classify_error("Deadline expired before operation could complete.") == (
            ErrorType.TIMEOUT
        )

    def test_invalid_request_error_is_not_treated_as_auth(self):
        """Generic invalid request errors should not be mislabeled as auth failures."""
        assert classify_error('{"type":"invalid_request_error","message":"bad input"}') == (
            ErrorType.UNKNOWN
        )

    def test_chatgpt_codex_model_mismatch_is_model_unavailable(self):
        """ChatGPT-auth Codex model mismatches should classify as model availability issues."""
        assert (
            classify_error(
                "The 'gpt-5.4-codex' model is not supported when using"
                " Codex with a ChatGPT account."
            )
            == ErrorType.MODEL_UNAVAILABLE
        )

    def test_vertex_model_not_found_is_model_unavailable(self):
        """Vertex publisher model access failures should classify as model availability issues."""
        assert (
            classify_error(
                "404 NOT_FOUND. Publisher Model was not found"
                " or your project does not have access to it."
            )
            == ErrorType.MODEL_UNAVAILABLE
        )


class TestAnthropicStructuredSchemaNormalization:
    """Tests for Anthropic structured-output schema preparation."""

    def test_prepare_schema_for_anthropic_strips_meta_and_closes_nested_objects(self):
        schema = {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "decision_context": {
                    "type": "object",
                    "minProperties": 1,
                    "properties": {
                        "question": {"type": "string"},
                        "metadata": {
                            "type": "object",
                            "properties": {
                                "source": {"type": "string", "minLength": 1},
                            },
                        },
                    },
                },
                "criteria": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "maxLength": 20},
                            "score": {"type": "number", "minimum": 0, "maximum": 10},
                        },
                    },
                },
            },
        }

        normalized = _prepare_schema_for_anthropic(schema)

        assert "$schema" not in normalized
        assert "minProperties" not in normalized["properties"]["decision_context"]
        assert (
            "minLength"
            not in normalized["properties"]["decision_context"]["properties"]["metadata"][
                "properties"
            ]["source"]
        )
        assert "minItems" not in normalized["properties"]["criteria"]
        assert normalized["additionalProperties"] is False
        assert normalized["properties"]["decision_context"]["additionalProperties"] is False
        assert (
            normalized["properties"]["decision_context"]["properties"]["metadata"][
                "additionalProperties"
            ]
            is False
        )
        assert normalized["properties"]["criteria"]["items"]["additionalProperties"] is False
        assert "maximum" not in normalized["properties"]["criteria"]["items"]["properties"]["score"]

    def test_prepare_schema_for_anthropic_preserves_existing_additional_properties(self):
        schema = {
            "type": "object",
            "additionalProperties": True,
            "properties": {
                "payload": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                }
            },
        }

        normalized = _prepare_schema_for_anthropic(schema)

        assert normalized["additionalProperties"] is True
        assert normalized["properties"]["payload"]["additionalProperties"] == {"type": "string"}

    def test_prepare_schema_for_anthropic_promotes_all_properties_to_required(self):
        """All properties should be promoted to required to stay under Anthropic's
        24-optional-parameter limit."""
        schema = {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "files": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "language": {"type": "string"},
                            "code": {"type": "string"},
                        },
                        "required": ["path"],
                    },
                },
            },
            "required": ["summary"],
        }

        normalized = _prepare_schema_for_anthropic(schema)

        # Top-level: both summary and files should be required
        assert set(normalized["required"]) == {"summary", "files"}
        # Nested: all three properties should be required
        item_required = set(normalized["properties"]["files"]["items"]["required"])
        assert item_required == {"path", "language", "code"}


class TestAnthropicThinkingType:
    """Tests for Anthropic thinking/reasoning configuration."""

    @pytest.mark.asyncio
    async def test_thinking_type_is_adaptive_without_budget(self):
        """Anthropic adaptive thinking must not include budget_tokens."""
        provider = AnthropicProvider(api_key="test-key")
        client = AsyncMock()
        provider._client = client

        response_obj = SimpleNamespace(
            content=[SimpleNamespace(text="ok")],
            model="claude-opus-4-6",
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        client.beta.messages.create = AsyncMock(return_value=response_obj)

        request = GenerateRequest(
            messages=[Message(role="user", content="test")],
            model="claude-opus-4-6",
            reasoning=ReasoningConfig(enabled=True, budget_tokens=4096),
        )

        await provider.generate(request)

        call_kwargs = client.beta.messages.create.await_args_list[0].kwargs
        assert call_kwargs["thinking"] == {"type": "adaptive"}
        assert "budget_tokens" not in call_kwargs["thinking"]


class TestAnthropicPromptCaching:
    """Tests for Anthropic automatic prompt caching."""

    @pytest.mark.asyncio
    async def test_generate_sends_default_cache_control_through_extra_body(self):
        provider = AnthropicProvider(api_key="test-key")
        client = AsyncMock()
        provider._client = client

        response_obj = SimpleNamespace(
            content=[SimpleNamespace(text="ok")],
            model="claude-opus-4-6",
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        client.messages.create = AsyncMock(return_value=response_obj)

        await provider.generate(
            GenerateRequest(
                messages=[Message(role="user", content="test")],
                model="claude-opus-4-6",
                prompt_cache=PromptCacheConfig(),
            )
        )

        call_kwargs = client.messages.create.await_args_list[0].kwargs
        assert call_kwargs["extra_body"]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in call_kwargs

    @pytest.mark.asyncio
    async def test_generate_sends_one_hour_cache_control_through_extra_body(self):
        provider = AnthropicProvider(api_key="test-key")
        client = AsyncMock()
        provider._client = client

        response_obj = SimpleNamespace(
            content=[SimpleNamespace(text="ok")],
            model="claude-opus-4-6",
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        client.messages.create = AsyncMock(return_value=response_obj)

        await provider.generate(
            GenerateRequest(
                messages=[Message(role="user", content="test")],
                model="claude-opus-4-6",
                prompt_cache=PromptCacheConfig(ttl="1h"),
            )
        )

        call_kwargs = client.messages.create.await_args_list[0].kwargs
        assert call_kwargs["extra_body"]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert "cache_control" not in call_kwargs

    @pytest.mark.asyncio
    async def test_generate_without_prompt_cache_omits_cache_control(self):
        provider = AnthropicProvider(api_key="test-key")
        client = AsyncMock()
        provider._client = client

        response_obj = SimpleNamespace(
            content=[SimpleNamespace(text="ok")],
            model="claude-opus-4-6",
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        client.messages.create = AsyncMock(return_value=response_obj)

        await provider.generate(
            GenerateRequest(
                messages=[Message(role="user", content="test")],
                model="claude-opus-4-6",
            )
        )

        call_kwargs = client.messages.create.await_args_list[0].kwargs
        assert "cache_control" not in call_kwargs
        assert "extra_body" not in call_kwargs

    @pytest.mark.asyncio
    async def test_generate_beta_path_preserves_cache_control(self):
        """Structured-output beta calls should still receive prompt-cache controls."""
        provider = AnthropicProvider(api_key="test-key")
        client = AsyncMock()
        provider._client = client

        response_obj = SimpleNamespace(
            content=[SimpleNamespace(text='{"ok":true}')],
            model="claude-opus-4-6",
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        client.beta.messages.create = AsyncMock(return_value=response_obj)

        await provider.generate(
            GenerateRequest(
                messages=[Message(role="user", content="test")],
                model="claude-opus-4-6",
                structured_output=StructuredOutputConfig(
                    json_schema={
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": False,
                    }
                ),
                prompt_cache=PromptCacheConfig(),
            )
        )

        call_kwargs = client.beta.messages.create.await_args_list[0].kwargs
        assert call_kwargs["extra_body"]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in call_kwargs

    @pytest.mark.asyncio
    async def test_generate_stream_path_preserves_cache_control(self):
        """Streaming calls should receive the same prompt-cache request shape."""
        provider = AnthropicProvider(api_key="test-key")
        client = AsyncMock()
        provider._client = client

        async def stream_iter():
            for response in ():
                yield response

        expected_stream = stream_iter()

        with patch.object(provider, "_generate_stream", return_value=expected_stream) as stream:
            result = await provider.generate(
                GenerateRequest(
                    messages=[Message(role="user", content="test")],
                    model="claude-opus-4-6",
                    stream=True,
                    prompt_cache=PromptCacheConfig(),
                )
            )

        assert result is expected_stream
        assert [response async for response in result] == []
        call_kwargs = stream.call_args.args[1]
        assert call_kwargs["extra_body"]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in call_kwargs

    def test_parse_response_includes_cache_usage_tokens(self):
        provider = AnthropicProvider(api_key="test-key")
        response_obj = SimpleNamespace(
            content=[SimpleNamespace(text="ok")],
            model="claude-opus-4-6",
            stop_reason="end_turn",
            usage=SimpleNamespace(
                input_tokens=10,
                cache_read_input_tokens=100,
                cache_creation_input_tokens=20,
                cache_creation=SimpleNamespace(
                    ephemeral_5m_input_tokens=12,
                    ephemeral_1h_input_tokens=8,
                ),
                output_tokens=5,
            ),
        )

        response = provider._parse_response(response_obj)

        assert response.usage == {
            "prompt_tokens": 130,
            "completion_tokens": 5,
            "total_tokens": 135,
            "cache_read_tokens": 100,
            "cache_creation_tokens": 20,
            "cache_creation_5m_tokens": 12,
            "cache_creation_1h_tokens": 8,
        }

    def test_parse_response_includes_cache_hit_only_usage_tokens(self):
        provider = AnthropicProvider(api_key="test-key")
        response_obj = SimpleNamespace(
            content=[SimpleNamespace(text="ok")],
            model="claude-opus-4-6",
            stop_reason="end_turn",
            usage=SimpleNamespace(
                input_tokens=3,
                cache_read_input_tokens=10988,
                cache_creation_input_tokens=0,
                output_tokens=16,
            ),
        )

        response = provider._parse_response(response_obj)

        assert response.usage == {
            "prompt_tokens": 10991,
            "completion_tokens": 16,
            "total_tokens": 11007,
            "cache_read_tokens": 10988,
            "cache_creation_tokens": 0,
        }


class TestAnthropicStructuredOutputFallback:
    """Tests for Anthropic structured-output fallback behavior."""

    @pytest.mark.asyncio
    async def test_generate_retries_without_output_format_on_schema_rejection(self):
        provider = AnthropicProvider(api_key="test-key")
        client = AsyncMock()
        provider._client = client

        structured_error = RuntimeError(
            "output_format.schema: For 'number' type, properties maximum, minimum are not supported"
        )
        beta_response = SimpleNamespace(
            content=[SimpleNamespace(text='{"review_summary":"ok"}')],
            model="claude-opus-4-6",
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )

        client.beta.messages.create = AsyncMock(side_effect=[structured_error])
        client.messages.create = AsyncMock(return_value=beta_response)

        request = GenerateRequest(
            messages=[Message(role="user", content="Return JSON")],
            model="claude-opus-4-6",
            structured_output=StructuredOutputConfig(
                json_schema={
                    "type": "object",
                    "properties": {
                        "score": {"type": "number", "minimum": 0, "maximum": 10},
                    },
                    "required": ["score"],
                    "additionalProperties": False,
                }
            ),
        )

        response = await provider.generate(request)

        assert response.text == '{"review_summary":"ok"}'
        assert client.beta.messages.create.await_count == 1
        assert client.messages.create.await_count == 1
        first_kwargs = client.beta.messages.create.await_args_list[0].kwargs
        second_kwargs = client.messages.create.await_args_list[0].kwargs
        assert "output_format" in first_kwargs
        assert "output_format" not in second_kwargs


class TestMockProvider:
    """Tests for mock provider functionality."""

    @pytest.mark.asyncio
    async def test_generate(self, mock_provider, sample_request):
        """Test mock provider generate."""
        response = await mock_provider.generate(sample_request)
        assert response.text is not None
        assert mock_provider.call_count == 1

    @pytest.mark.asyncio
    async def test_generate_failure(self, failing_provider, sample_request):
        """Test mock provider failure."""
        with pytest.raises(RuntimeError, match="Mock provider failure"):
            await failing_provider.generate(sample_request)

    @pytest.mark.asyncio
    async def test_supports_capability(self, mock_provider):
        """Test capability check."""
        assert await mock_provider.supports("structured_output") is True
        assert await mock_provider.supports("streaming") is False

    @pytest.mark.asyncio
    async def test_prompt_caching_support_is_not_truthy_for_default_none(self):
        """String-valued prompt-caching capability should not make default providers truthy."""
        assert await OpenAIProvider(api_key="test-key").supports("prompt_caching") is False
        assert await AnthropicProvider(api_key="test-key").supports("prompt_caching") is True

    @pytest.mark.asyncio
    async def test_doctor_healthy(self, mock_provider):
        """Test doctor for healthy provider."""
        result = await mock_provider.doctor()
        assert result.ok is True

    @pytest.mark.asyncio
    async def test_doctor_unhealthy(self, failing_provider):
        """Test doctor for unhealthy provider."""
        result = await failing_provider.doctor()
        assert result.ok is False


class TestOpenAIProviderEnvModel:
    """Tests for OPENAI_MODEL env var fallback in OpenAIProvider."""

    def test_default_model_used_when_no_arg_no_env(self, monkeypatch):
        """DEFAULT_MODEL is used when neither arg nor env var is set."""
        monkeypatch.delenv("OPENAI_MODEL", raising=False)
        provider = OpenAIProvider()
        assert provider._default_model == OPENAI_DEFAULT_MODEL

    def test_env_var_used_when_no_arg(self, monkeypatch):
        """OPENAI_MODEL env var is used when no default_model arg is passed."""
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")
        provider = OpenAIProvider()
        assert provider._default_model == "gpt-4o"

    def test_arg_takes_precedence_over_env_var(self, monkeypatch):
        """default_model arg overrides OPENAI_MODEL env var."""
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")
        provider = OpenAIProvider(default_model="gpt-5.1-mini")
        assert provider._default_model == "gpt-5.1-mini"


class TestOpenAIProviderRequestParams:
    """Tests for model-specific OpenAI request parameter handling."""

    @pytest.mark.asyncio
    async def test_o_series_omits_temperature(self):
        """o-series reasoning models should not receive temperature."""
        provider = OpenAIProvider(api_key="test-key")

        captured_kwargs: dict[str, object] = {}

        async def create(**kwargs):
            captured_kwargs.update(kwargs)
            message = MagicMock(content='{"ok": true}', tool_calls=None)
            choice = MagicMock(message=message, finish_reason="stop")
            usage = MagicMock(prompt_tokens=1, completion_tokens=1, total_tokens=2)
            return MagicMock(choices=[choice], usage=usage, model="o3-mini")

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=create)
        provider._client = mock_client

        request = GenerateRequest(
            model="o3-mini",
            messages=[Message(role="user", content="test")],
            temperature=0.2,
            max_tokens=100,
        )

        await provider.generate(request)

        assert "temperature" not in captured_kwargs
        assert captured_kwargs["max_completion_tokens"] == 100

    @pytest.mark.asyncio
    async def test_request_timeout_is_forwarded_to_openai_sdk(self):
        """Per-request timeout should be forwarded to the OpenAI SDK call."""
        provider = OpenAIProvider(api_key="test-key")

        captured_kwargs: dict[str, object] = {}

        async def create(**kwargs):
            captured_kwargs.update(kwargs)
            message = MagicMock(content='{"ok": true}', tool_calls=None)
            choice = MagicMock(message=message, finish_reason="stop")
            usage = MagicMock(prompt_tokens=1, completion_tokens=1, total_tokens=2)
            return MagicMock(choices=[choice], usage=usage, model="gpt-5.4")

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=create)
        provider._client = mock_client

        request = GenerateRequest(
            model="gpt-5.4",
            messages=[Message(role="user", content="test")],
            timeout_seconds=19,
        )

        await provider.generate(request)

        assert captured_kwargs["timeout"] == 19

    @pytest.mark.asyncio
    async def test_prompt_cache_request_does_not_add_openai_cache_controls(self):
        """OpenAI prompt caching is automatic; request cache controls must not be sent."""
        provider = OpenAIProvider(api_key="test-key")

        captured_kwargs: dict[str, object] = {}

        async def create(**kwargs):
            captured_kwargs.update(kwargs)
            message = MagicMock(content="ok", tool_calls=None)
            choice = MagicMock(message=message, finish_reason="stop")
            usage = MagicMock(prompt_tokens=1, completion_tokens=1, total_tokens=2)
            return MagicMock(choices=[choice], usage=usage, model="gpt-5.4")

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=create)
        provider._client = mock_client

        await provider.generate(
            GenerateRequest(
                model="gpt-5.4",
                messages=[Message(role="user", content="test")],
                prompt_cache=PromptCacheConfig(),
            )
        )

        assert "prompt_cache" not in captured_kwargs
        assert "cache_control" not in captured_kwargs
        assert "extra_body" not in captured_kwargs

    def test_parse_response_includes_openai_cached_token_telemetry(self):
        provider = OpenAIProvider(api_key="test-key")
        message = MagicMock(content="ok", tool_calls=None)
        choice = MagicMock(message=message, finish_reason="stop")
        response_obj = MagicMock(
            choices=[choice],
            usage=SimpleNamespace(
                prompt_tokens=2000,
                completion_tokens=100,
                total_tokens=2100,
                prompt_tokens_details=SimpleNamespace(cached_tokens=1200),
            ),
            model="gpt-5.4",
        )

        response = provider._parse_response(response_obj)

        assert response.usage == {
            "prompt_tokens": 2000,
            "completion_tokens": 100,
            "total_tokens": 2100,
            "cache_read_tokens": 1200,
        }

    def test_parse_response_omits_openai_cache_telemetry_when_missing(self):
        provider = OpenAIProvider(api_key="test-key")
        message = MagicMock(content="ok", tool_calls=None)
        choice = MagicMock(message=message, finish_reason="stop")

        for usage in (
            SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
            SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=2,
                total_tokens=12,
                prompt_tokens_details=SimpleNamespace(),
            ),
        ):
            response_obj = MagicMock(choices=[choice], usage=usage, model="gpt-5.4")

            response = provider._parse_response(response_obj)

            assert response.usage == {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
            }


class TestProviderTransportDefaults:
    """Tests for provider-native timeout and retry configuration."""

    def test_openai_client_disables_sdk_retries_by_default(self, monkeypatch):
        """OpenAI should use explicit transport timeout and no SDK retries."""
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        openai_module = ModuleType("openai")
        mock_client = MagicMock()
        openai_module.AsyncOpenAI = mock_client

        with patch.dict(sys.modules, {"openai": openai_module}):
            provider = OpenAIProvider()
            provider._get_client()

        kwargs = mock_client.call_args.kwargs
        assert kwargs["timeout"] == 60.0
        assert kwargs["max_retries"] == 0

    @pytest.mark.parametrize(
        ("configured_api_version", "expected_api_version"),
        [(None, "v1beta"), ("v1", "v1"), ("v1alpha", "v1alpha"), ("beta", "v1beta")],
    )
    def test_gemini_client_uses_bounded_http_options_and_api_version(
        self, monkeypatch, configured_api_version, expected_api_version
    ):
        """Gemini should keep the beta default and honor configured API versions."""
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        if configured_api_version is None:
            monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
        else:
            monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", configured_api_version)

        google_module = ModuleType("google")
        genai_module = ModuleType("google.genai")
        mock_client = MagicMock()
        genai_module.Client = mock_client
        genai_module.types = SimpleNamespace(
            HttpOptions=lambda **kwargs: SimpleNamespace(**kwargs),
            HttpRetryOptions=lambda **kwargs: SimpleNamespace(**kwargs),
        )
        google_module.genai = genai_module

        with patch.dict(sys.modules, {"google": google_module, "google.genai": genai_module}):
            provider = GeminiProvider()
            provider._get_client()

        http_options = mock_client.call_args.kwargs["http_options"]
        assert http_options.timeout == 15000
        assert http_options.retry_options.attempts == 1
        assert http_options.api_version == expected_api_version

    def test_vertex_gemini_client_uses_bounded_http_options(self, monkeypatch):
        """Vertex Gemini client should use the same bounded HTTP settings."""
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")

        google_module = ModuleType("google")
        genai_module = ModuleType("google.genai")
        mock_client = MagicMock()
        genai_module.Client = mock_client
        genai_module.types = SimpleNamespace(
            HttpOptions=lambda **kwargs: SimpleNamespace(**kwargs),
            HttpRetryOptions=lambda **kwargs: SimpleNamespace(**kwargs),
        )
        google_module.genai = genai_module

        with patch.dict(sys.modules, {"google": google_module, "google.genai": genai_module}):
            provider = VertexAIProvider()
            provider._get_gemini_client()

        kwargs = mock_client.call_args.kwargs
        http_options = kwargs["http_options"]
        assert kwargs["vertexai"] is True
        assert http_options.timeout == 15000
        assert http_options.retry_options.attempts == 1


class TestVertexPromptCaching:
    """Tests for Vertex split-path prompt caching."""

    @pytest.mark.asyncio
    async def test_vertex_claude_path_passes_cache_control_through_extra_body(self):
        provider = VertexAIProvider(default_model="claude-opus-4-6@20260301")
        client = AsyncMock()
        provider._claude_client = client

        response_obj = SimpleNamespace(
            content=[SimpleNamespace(text="ok")],
            model="claude-opus-4-6@20260301",
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        client.messages.create = AsyncMock(return_value=response_obj)

        await provider.generate(
            GenerateRequest(
                model="claude-opus-4-6@20260301",
                messages=[Message(role="user", content="test")],
                prompt_cache=PromptCacheConfig(),
            )
        )

        call_kwargs = client.messages.create.await_args_list[0].kwargs
        assert call_kwargs["extra_body"]["cache_control"] == {"type": "ephemeral"}

    @pytest.mark.asyncio
    async def test_vertex_gemini_path_passes_cached_content_in_config(self):
        provider = VertexAIProvider(project="test-project", default_model="gemini-3.1-pro-preview")
        client = MagicMock()
        provider._gemini_client = client

        response_obj = SimpleNamespace(
            text="ok",
            candidates=[],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1200,
                candidates_token_count=10,
                total_token_count=1210,
            ),
        )
        client.aio.models.generate_content = AsyncMock(return_value=response_obj)

        await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="test",
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    cached_content_name="cachedContents/example",
                ),
            )
        )

        call_kwargs = client.aio.models.generate_content.await_args_list[0].kwargs
        assert call_kwargs["config"]["cached_content"] == "cachedContents/example"

    def test_vertex_claude_parse_response_includes_cache_usage_tokens(self):
        provider = VertexAIProvider(default_model="claude-opus-4-6@20260301")
        response_obj = SimpleNamespace(
            content=[SimpleNamespace(text="ok")],
            model="claude-opus-4-6@20260301",
            stop_reason="end_turn",
            usage=SimpleNamespace(
                input_tokens=10,
                cache_read_input_tokens=100,
                cache_creation_input_tokens=20,
                output_tokens=5,
            ),
        )

        response = provider._parse_claude_response(response_obj)

        assert response.usage == {
            "prompt_tokens": 130,
            "completion_tokens": 5,
            "total_tokens": 135,
            "cache_read_tokens": 100,
            "cache_creation_tokens": 20,
        }

    def test_vertex_gemini_parse_response_includes_cached_content_token_count(self):
        provider = VertexAIProvider(project="test-project", default_model="gemini-3.1-pro-preview")
        response_obj = SimpleNamespace(
            text="ok",
            candidates=[],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1200,
                candidates_token_count=10,
                total_token_count=1210,
                cached_content_token_count=900,
            ),
        )

        response = provider._parse_response(response_obj)

        assert response.usage == {
            "prompt_tokens": 1200,
            "completion_tokens": 10,
            "total_tokens": 1210,
            "cache_read_tokens": 900,
        }

    @pytest.mark.asyncio
    async def test_vertex_gemini_creates_cached_content_when_name_is_missing(self):
        provider = VertexAIProvider(project="test-project", default_model="gemini-3.1-pro-preview")
        client = MagicMock()
        provider._gemini_client = client

        client.aio.caches.create = AsyncMock(
            return_value=SimpleNamespace(name="cachedContents/generated")
        )
        client.aio.models.generate_content = AsyncMock(
            return_value=SimpleNamespace(
                text="ok",
                candidates=[],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1200,
                    candidates_token_count=10,
                    total_token_count=1210,
                ),
            )
        )

        response = await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="question",
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    create_if_missing=True,
                    source_text="stable context",
                ),
            )
        )

        create_kwargs = client.aio.caches.create.await_args_list[0].kwargs
        assert create_kwargs["config"]["contents"] == "stable context"
        assert response.prompt_cache["cache_name"] == "cachedContents/generated"

    @pytest.mark.asyncio
    async def test_vertex_gemini_refreshes_and_deletes_cached_content(self):
        provider = VertexAIProvider(project="test-project", default_model="gemini-3.1-pro-preview")
        client = MagicMock()
        provider._gemini_client = client

        client.aio.caches.update = AsyncMock(return_value=SimpleNamespace())
        client.aio.caches.delete = AsyncMock(return_value=None)
        client.aio.models.generate_content = AsyncMock(
            return_value=SimpleNamespace(
                text="ok",
                candidates=[],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1200,
                    candidates_token_count=10,
                    total_token_count=1210,
                ),
            )
        )

        response = await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="question",
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    cached_content_name="cachedContents/existing",
                    refresh_ttl=True,
                    delete_after=True,
                ),
            )
        )

        client.aio.caches.update.assert_awaited_once()
        client.aio.caches.delete.assert_awaited_once_with(name="cachedContents/existing")
        assert response.prompt_cache["deleted"] is True

    @pytest.mark.asyncio
    async def test_vertex_gemini_stream_deletes_created_cache_after_success(self):
        provider = VertexAIProvider(project="test-project", default_model="gemini-3.1-pro-preview")
        client = MagicMock()
        provider._gemini_client = client

        async def stream_chunks():
            yield SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[SimpleNamespace(text="ok", thought=False, function_call=None)]
                        ),
                        finish_reason="STOP",
                    )
                ],
                usage_metadata=None,
            )

        client.aio.caches.create = AsyncMock(
            return_value=SimpleNamespace(name="cachedContents/tmp")
        )
        client.aio.caches.delete = AsyncMock(return_value=None)
        client.aio.models.generate_content_stream = AsyncMock(return_value=stream_chunks())

        stream = await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="question",
                stream=True,
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    create_if_missing=True,
                    delete_after=True,
                    source_text="stable context",
                ),
            )
        )

        chunks = [chunk async for chunk in stream]

        assert chunks[0].text == "ok"
        assert chunks[-1].prompt_cache["deleted"] is True
        client.aio.caches.delete.assert_awaited_once_with(name="cachedContents/tmp")

    @pytest.mark.asyncio
    async def test_stream_does_not_retry_expiry_after_partial_output(self):
        provider = GeminiProvider(api_key="test-key")
        client = MagicMock()
        provider._client = client

        async def failing_stream():
            yield SimpleNamespace(text="partial")
            raise RuntimeError("cached content expired")

        client.aio.caches.create = AsyncMock(
            return_value=SimpleNamespace(name="cachedContents/tmp")
        )
        client.aio.caches.delete = AsyncMock(return_value=None)
        client.aio.models.generate_content_stream = AsyncMock(return_value=failing_stream())

        stream = await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="question",
                stream=True,
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    create_if_missing=True,
                    delete_after=True,
                    source_text="stable context",
                ),
            )
        )

        chunks = []
        with pytest.raises(RuntimeError, match="cached content expired"):
            async for chunk in stream:
                chunks.append(chunk.text)

        assert chunks == ["partial"]
        client.aio.caches.create.assert_awaited_once()
        client.aio.caches.delete.assert_awaited_once_with(name="cachedContents/tmp")


class TestAnthropicProviderEnvModel:
    """Tests for ANTHROPIC_MODEL env var fallback in AnthropicProvider."""

    def test_default_model_used_when_no_arg_no_env(self, monkeypatch):
        """DEFAULT_MODEL is used when neither arg nor env var is set."""
        monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
        provider = AnthropicProvider()
        assert provider._default_model == ANTHROPIC_DEFAULT_MODEL

    def test_env_var_used_when_no_arg(self, monkeypatch):
        """ANTHROPIC_MODEL env var is used when no default_model arg is passed."""
        monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
        provider = AnthropicProvider()
        assert provider._default_model == "claude-haiku-4-5"

    def test_arg_takes_precedence_over_env_var(self, monkeypatch):
        """default_model arg overrides ANTHROPIC_MODEL env var."""
        monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
        provider = AnthropicProvider(default_model="claude-sonnet-4-5")
        assert provider._default_model == "claude-sonnet-4-5"


class TestGeminiProviderEnvModel:
    """Tests for GEMINI_MODEL env var fallback in GeminiProvider."""

    def test_default_model_used_when_no_arg_no_env(self, monkeypatch):
        """DEFAULT_MODEL is used when neither arg nor env var is set."""
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        monkeypatch.delenv("GOOGLE_MODEL", raising=False)
        provider = GeminiProvider()
        assert provider._default_model == GEMINI_DEFAULT_MODEL

    def test_env_var_used_when_no_arg(self, monkeypatch):
        """GEMINI_MODEL env var is used when no default_model arg is passed."""
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3-flash-preview")
        provider = GeminiProvider()
        assert provider._default_model == "gemini-3-flash-preview"

    def test_legacy_google_model_env_still_works(self, monkeypatch):
        """Legacy GOOGLE_MODEL env var is still accepted for compatibility."""
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        monkeypatch.setenv("GOOGLE_MODEL", "gemini-3-flash-preview")
        provider = GeminiProvider()
        assert provider._default_model == "gemini-3-flash-preview"

    def test_arg_takes_precedence_over_env_var(self, monkeypatch):
        """default_model arg overrides GEMINI_MODEL env var."""
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3-flash-preview")
        monkeypatch.setenv("GOOGLE_MODEL", "gemini-3-flash-preview")
        provider = GeminiProvider(default_model="gemini-3.1-pro-preview")
        assert provider._default_model == "gemini-3.1-pro-preview"


class TestGeminiPromptCaching:
    """Tests for Gemini cached-content passthrough."""

    @pytest.mark.asyncio
    async def test_generate_passes_cached_content_name_in_config(self):
        provider = GeminiProvider(api_key="test-key")
        client = MagicMock()
        provider._client = client

        response_obj = SimpleNamespace(
            text="ok",
            candidates=[],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1200,
                candidates_token_count=10,
                total_token_count=1210,
            ),
        )
        client.aio.models.generate_content = AsyncMock(return_value=response_obj)

        await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="test",
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    cached_content_name="cachedContents/example",
                ),
            )
        )

        call_kwargs = client.aio.models.generate_content.await_args_list[0].kwargs
        assert call_kwargs["config"]["cached_content"] == "cachedContents/example"

    @pytest.mark.asyncio
    async def test_generate_without_prompt_cache_omits_cached_content(self):
        provider = GeminiProvider(api_key="test-key")
        client = MagicMock()
        provider._client = client

        response_obj = SimpleNamespace(
            text="ok",
            candidates=[],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1,
                candidates_token_count=1,
                total_token_count=2,
            ),
        )
        client.aio.models.generate_content = AsyncMock(return_value=response_obj)

        await provider.generate(GenerateRequest(model="gemini-3.1-pro-preview", prompt="test"))

        call_kwargs = client.aio.models.generate_content.await_args_list[0].kwargs
        assert call_kwargs["config"] is None

    def test_parse_response_includes_cached_content_token_count(self):
        provider = GeminiProvider(api_key="test-key")
        response_obj = SimpleNamespace(
            text="ok",
            candidates=[],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1200,
                candidates_token_count=10,
                total_token_count=1210,
                cached_content_token_count=900,
            ),
        )

        response = provider._parse_response(response_obj)

        assert response.usage == {
            "prompt_tokens": 1200,
            "completion_tokens": 10,
            "total_tokens": 1210,
            "cache_read_tokens": 900,
        }

    @pytest.mark.asyncio
    async def test_generate_creates_cached_content_when_name_is_missing(self):
        provider = GeminiProvider(api_key="test-key")
        client = MagicMock()
        provider._client = client

        client.aio.caches.create = AsyncMock(
            return_value=SimpleNamespace(name="cachedContents/generated")
        )
        client.aio.models.generate_content = AsyncMock(
            return_value=SimpleNamespace(
                text="ok",
                candidates=[],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1200,
                    candidates_token_count=10,
                    total_token_count=1210,
                    cached_content_token_count=900,
                ),
            )
        )

        response = await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="question",
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    create_if_missing=True,
                    source_text="stable context",
                    display_name="llm-council-test",
                ),
            )
        )

        create_kwargs = client.aio.caches.create.await_args_list[0].kwargs
        assert create_kwargs["model"] == "gemini-3.1-pro-preview"
        assert create_kwargs["config"]["contents"] == "stable context"
        assert create_kwargs["config"]["display_name"] == "llm-council-test"
        assert create_kwargs["config"]["ttl"] == "300s"
        call_kwargs = client.aio.models.generate_content.await_args_list[0].kwargs
        assert call_kwargs["config"]["cached_content"] == "cachedContents/generated"
        assert response.prompt_cache["cache_name"] == "cachedContents/generated"
        assert response.prompt_cache["created"] is True
        assert response.prompt_cache["billing_warning"]

    @pytest.mark.asyncio
    async def test_generate_refreshes_ttl_for_existing_cached_content(self):
        provider = GeminiProvider(api_key="test-key")
        client = MagicMock()
        provider._client = client

        client.aio.caches.update = AsyncMock(return_value=SimpleNamespace())
        client.aio.models.generate_content = AsyncMock(
            return_value=SimpleNamespace(
                text="ok",
                candidates=[],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1200,
                    candidates_token_count=10,
                    total_token_count=1210,
                ),
            )
        )

        await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="question",
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    cached_content_name="cachedContents/existing",
                    refresh_ttl=True,
                    ttl="1h",
                ),
            )
        )

        update_kwargs = client.aio.caches.update.await_args_list[0].kwargs
        assert update_kwargs["name"] == "cachedContents/existing"
        assert update_kwargs["config"]["ttl"] == "3600s"

    @pytest.mark.asyncio
    async def test_generate_deletes_created_cache_after_success(self):
        provider = GeminiProvider(api_key="test-key")
        client = MagicMock()
        provider._client = client

        client.aio.caches.create = AsyncMock(
            return_value=SimpleNamespace(name="cachedContents/tmp")
        )
        client.aio.caches.delete = AsyncMock(return_value=None)
        client.aio.models.generate_content = AsyncMock(
            return_value=SimpleNamespace(
                text="ok",
                candidates=[],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1200,
                    candidates_token_count=10,
                    total_token_count=1210,
                ),
            )
        )

        response = await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="question",
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    create_if_missing=True,
                    delete_after=True,
                    source_text="stable context",
                ),
            )
        )

        client.aio.caches.delete.assert_awaited_once_with(name="cachedContents/tmp")
        assert response.prompt_cache["deleted"] is True

    @pytest.mark.asyncio
    async def test_generate_warns_when_cache_cleanup_fails(self):
        provider = GeminiProvider(api_key="test-key")
        client = MagicMock()
        provider._client = client

        client.aio.caches.create = AsyncMock(
            return_value=SimpleNamespace(name="cachedContents/tmp")
        )
        client.aio.caches.delete = AsyncMock(side_effect=RuntimeError("delete denied"))
        client.aio.models.generate_content = AsyncMock(
            return_value=SimpleNamespace(
                text="ok",
                candidates=[],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1200,
                    candidates_token_count=10,
                    total_token_count=1210,
                ),
            )
        )

        response = await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="question",
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    create_if_missing=True,
                    delete_after=True,
                    source_text="stable context",
                ),
            )
        )

        assert response.prompt_cache["deleted"] is False
        assert "cleanup failed" in response.prompt_cache["warnings"][0]

    @pytest.mark.asyncio
    async def test_generate_recreates_expired_cached_content_once(self):
        provider = GeminiProvider(api_key="test-key")
        client = MagicMock()
        provider._client = client

        client.aio.caches.create = AsyncMock(
            return_value=SimpleNamespace(name="cachedContents/recreated")
        )
        client.aio.models.generate_content = AsyncMock(
            side_effect=[
                RuntimeError("cached content expired"),
                SimpleNamespace(
                    text="ok",
                    candidates=[],
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=1200,
                        candidates_token_count=10,
                        total_token_count=1210,
                    ),
                ),
            ]
        )

        response = await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="question",
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    cached_content_name="cachedContents/old",
                    create_if_missing=True,
                    source_text="stable context",
                ),
            )
        )

        assert client.aio.models.generate_content.await_count == 2
        assert response.prompt_cache["cache_name"] == "cachedContents/recreated"
        assert response.prompt_cache["recreated_after_expiry"] is True

    @pytest.mark.asyncio
    async def test_stream_deletes_created_cache_after_success(self):
        provider = GeminiProvider(api_key="test-key")
        client = MagicMock()
        provider._client = client

        async def stream_chunks():
            yield SimpleNamespace(text="ok")

        client.aio.caches.create = AsyncMock(
            return_value=SimpleNamespace(name="cachedContents/tmp")
        )
        client.aio.caches.delete = AsyncMock(return_value=None)
        client.aio.models.generate_content_stream = AsyncMock(return_value=stream_chunks())

        stream = await provider.generate(
            GenerateRequest(
                model="gemini-3.1-pro-preview",
                prompt="question",
                stream=True,
                prompt_cache=PromptCacheConfig(
                    mode="cached_content",
                    create_if_missing=True,
                    delete_after=True,
                    source_text="stable context",
                ),
            )
        )

        chunks = [chunk async for chunk in stream]

        assert chunks[0].text == "ok"
        assert chunks[-1].prompt_cache["deleted"] is True
        client.aio.caches.delete.assert_awaited_once_with(name="cachedContents/tmp")

    @pytest.mark.asyncio
    async def test_generate_deletes_created_cache_after_generation_failure(self):
        provider = GeminiProvider(api_key="test-key")
        client = MagicMock()
        provider._client = client

        client.aio.caches.create = AsyncMock(
            return_value=SimpleNamespace(name="cachedContents/tmp")
        )
        client.aio.caches.delete = AsyncMock(return_value=None)
        client.aio.models.generate_content = AsyncMock(side_effect=RuntimeError("network failed"))

        with pytest.raises(RuntimeError, match="network failed"):
            await provider.generate(
                GenerateRequest(
                    model="gemini-3.1-pro-preview",
                    prompt="question",
                    prompt_cache=PromptCacheConfig(
                        mode="cached_content",
                        create_if_missing=True,
                        delete_after=True,
                        source_text="stable context",
                    ),
                )
            )

        client.aio.caches.delete.assert_awaited_once_with(name="cachedContents/tmp")


class TestGeminiCLIProviderDoctor:
    """Tests for Gemini CLI doctor auth checks."""

    @pytest.mark.asyncio
    async def test_google_api_key_is_enough_for_doctor(self, monkeypatch):
        """Gemini CLI doctor should accept GOOGLE_API_KEY, not only GEMINI_API_KEY."""
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")

        result = await provider.doctor()

        assert result.ok is True

    @pytest.mark.asyncio
    async def test_vertex_auth_settings_are_enough_for_doctor(self, monkeypatch):
        """Gemini CLI doctor should honor selected vertex-ai auth without API keys."""
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "the-jarvis-brain")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")

        with patch.object(
            GeminiCLIProvider,
            "_load_existing_auth_settings",
            return_value={"selectedType": "vertex-ai"},
        ):
            result = await provider.doctor()

        assert result.ok is True
        assert "vertex-ai" in result.message

    def test_legacy_gemini_approval_modes_are_normalized(self):
        """Legacy Gemini approval aliases should map to current CLI values."""
        assert GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")._approval_mode == "default"
        assert (
            GeminiCLIProvider(
                cli_path="/opt/homebrew/bin/gemini", approval_mode="confirm"
            )._approval_mode
            == "default"
        )
        assert (
            GeminiCLIProvider(
                cli_path="/opt/homebrew/bin/gemini", approval_mode="auto"
            )._approval_mode
            == "yolo"
        )

    def test_invalid_gemini_approval_mode_raises(self):
        """Unknown Gemini approval modes should fail fast."""
        with pytest.raises(ValueError, match="Unsupported Gemini approval mode"):
            GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini", approval_mode="invalid")


def _codex_probe_process(stdout: bytes, stderr: bytes = b"", code: int = 0):
    process = AsyncMock(returncode=code)
    process.stdout = asyncio.StreamReader()
    process.stderr = asyncio.StreamReader()
    process.stdout.feed_data(stdout)
    process.stdout.feed_eof()
    process.stderr.feed_data(stderr)
    process.stderr.feed_eof()
    return process


class TestCodexCLIProviderDoctor:
    """Tests for Codex CLI doctor readiness checks."""

    @pytest.mark.asyncio
    async def test_codex_doctor_uses_login_status(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = _codex_probe_process(b"Logged in using an API key\n")

        with patch("asyncio.create_subprocess_exec", return_value=process) as mock_exec:
            result = await provider.doctor()

        assert result.ok is True
        assert "API key configured" in result.message
        mock_exec.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_codex_doctor_reports_not_logged_in(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = _codex_probe_process(b"Not logged in\n")

        with patch("asyncio.create_subprocess_exec", return_value=process):
            result = await provider.doctor()

        assert result.ok is False
        assert "not logged in" in result.message.lower()

    @pytest.mark.asyncio
    async def test_codex_doctor_reports_login_status_subprocess_failure(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = _codex_probe_process(
            b"", b"thread 'main' panicked at Attempted to create a NULL object.\n", code=101
        )

        with patch("asyncio.create_subprocess_exec", return_value=process):
            result = await provider.doctor()

        assert result.ok is False
        assert "exit 101" in result.message


class TestCLIProviderTimeouts:
    """Tests for CLI provider request timeout overrides."""

    def test_codex_cli_uses_request_timeout(self):
        provider = CodexCLIProvider(cli_path="/Users/kozman/.bun/bin/codex")
        request = GenerateRequest(prompt="test", timeout_seconds=19)
        assert provider._request_timeout(request) == 19.0

    def test_gemini_cli_uses_request_timeout(self):
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")
        request = GenerateRequest(prompt="test", timeout_seconds=17)
        assert provider._request_timeout(request) == 17.0

    def test_gemini_cli_defaults_to_supported_fast_model(self):
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")
        assert provider._default_model == "gemini-3-flash-preview"

    def test_claude_code_cli_uses_request_timeout(self):
        provider = ClaudeCodeCLIProvider(cli_path="/Users/kozman/.local/bin/claude")
        request = GenerateRequest(prompt="test", timeout_seconds=23)
        assert provider._request_timeout(request) == 23.0

    @pytest.mark.asyncio
    async def test_gemini_cli_starts_new_session(self):
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")
        process = AsyncMock()
        process.communicate.return_value = (b'{"response":"ok"}', b"")
        process.returncode = 0

        with patch("asyncio.create_subprocess_exec", return_value=process) as mock_exec:
            response = await provider.generate(GenerateRequest(prompt="test"))

        assert response.text == "ok"
        assert mock_exec.await_args.kwargs["start_new_session"] is True

    @pytest.mark.asyncio
    async def test_codex_cli_starts_new_session(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = AsyncMock()
        process.communicate.return_value = (
            (
                b'{"type":"item.completed","item":{"id":"item_0","type":"agent_message",'
                b'"text":"ok"}}\n'
                b'{"type":"turn.completed","usage":{"input_tokens":5,'
                b'"cached_input_tokens":2,"output_tokens":3}}'
            ),
            b"",
        )
        process.returncode = 0

        with patch("asyncio.create_subprocess_exec", return_value=process) as mock_exec:
            response = await provider.generate(GenerateRequest(prompt="test"))

        assert response.text == "ok"
        assert response.usage == {
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 8,
            "cache_read_tokens": 2,
        }
        assert mock_exec.await_args.kwargs["start_new_session"] is True

    def test_codex_cli_supports_structured_output(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        assert provider.capabilities.structured_output is True

    @pytest.mark.asyncio
    async def test_codex_cli_preserves_requested_model_identity(self):
        """Never alias the requested model based on login state."""
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")

        exec_process = AsyncMock()
        exec_process.communicate.return_value = (
            (
                b'{"type":"item.completed","item":{"id":"item_0","type":"agent_message",'
                b'"text":"READY"}}\n'
                b'{"type":"turn.completed","usage":{"input_tokens":11,"output_tokens":1}}'
            ),
            b"",
        )
        exec_process.returncode = 0

        with patch(
            "asyncio.create_subprocess_exec",
            return_value=exec_process,
        ) as mock_exec:
            response = await provider.generate(
                GenerateRequest(prompt="test", model="gpt-5.4-codex")
            )

        assert response.text == "READY"
        mock_exec.assert_awaited_once()
        assert mock_exec.await_args.args[:4] == (
            "/usr/local/bin/codex",
            "exec",
            "--sandbox",
            "read-only",
        )
        assert "--json" in mock_exec.await_args.args
        assert "-m" in mock_exec.await_args.args
        model_index = mock_exec.await_args.args.index("-m")
        assert mock_exec.await_args.args[model_index + 1] == "gpt-5.4-codex"

    @pytest.mark.asyncio
    async def test_codex_cli_error_reports_useful_tail(self):
        """Codex CLI errors should retain the meaningful trailing error line."""
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = AsyncMock()
        process.communicate.return_value = (
            b"",
            (
                b"OpenAI Codex v0.117.0 (research preview)\n"
                b"model: gpt-5.4-codex\n"
                b'ERROR: {"type":"error","status":400,"error":{"type":'
                b'"invalid_request_error","message":"The \'gpt-5.4-codex\' model is not '
                b'supported when using Codex with a ChatGPT account."}}\n'
            ),
        )
        process.returncode = 1

        with (
            patch("asyncio.create_subprocess_exec", return_value=process),
            pytest.raises(RuntimeError, match="MODEL UNAVAILABLE: ERROR:"),
        ):
            await provider.generate(GenerateRequest(prompt="test"))

    @pytest.mark.asyncio
    async def test_codex_cli_extracts_jsonl_error_when_stderr_is_empty(self):
        """Codex JSONL errors should still classify correctly when stderr is blank."""
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = AsyncMock()
        process.communicate.return_value = (
            (
                b'{"type":"thread.started","thread_id":"abc"}\n'
                b'{"type":"error","message":"{\\"type\\":\\"error\\",\\"error\\":{'
                b'\\"type\\":\\"invalid_request_error\\",\\"code\\":\\"invalid_json_schema\\",'
                b'\\"message\\":\\"Invalid schema\\"},\\"status\\":400}"}\n'
                b'{"type":"turn.failed","error":{"message":"Invalid schema"}}'
            ),
            b"",
        )
        process.returncode = 1

        with (
            patch("asyncio.create_subprocess_exec", return_value=process),
            pytest.raises(RuntimeError, match="invalid_json_schema|Invalid schema"),
        ):
            await provider.generate(GenerateRequest(prompt="test"))

    @pytest.mark.asyncio
    async def test_claude_cli_starts_new_session(self, claude_probe_processes):
        provider = ClaudeCodeCLIProvider(cli_path="/usr/local/bin/claude")
        process = AsyncMock()
        process.stdin = MagicMock(drain=AsyncMock())
        process.communicate.return_value = (
            b'{"type":"result","subtype":"success","is_error":false,"result":"ok"}',
            b"",
        )
        process.returncode = 0

        with patch(
            "asyncio.create_subprocess_exec", side_effect=[*claude_probe_processes, process]
        ) as mock_exec:
            response = await provider.generate(GenerateRequest(prompt="test"))

        assert response.text == "ok"
        assert mock_exec.await_args.kwargs["start_new_session"] is True

    @pytest.mark.asyncio
    async def test_claude_cli_parses_list_envelopes(self, claude_probe_processes):
        provider = ClaudeCodeCLIProvider(cli_path="/usr/local/bin/claude")
        process = AsyncMock()
        process.stdin = MagicMock(drain=AsyncMock())
        process.communicate.return_value = (
            (
                b'[{"type":"assistant","message":{"content":[{"type":"text","text":"EARLIER"}]}},'
                b'{"type":"result","subtype":"success","is_error":false,"result":"READY",'
                b'"usage":{"input_tokens":11,"output_tokens":7}}]'
            ),
            b"",
        )
        process.returncode = 0

        with patch(
            "asyncio.create_subprocess_exec", side_effect=[*claude_probe_processes, process]
        ):
            response = await provider.generate(GenerateRequest(prompt="test"))

        assert response.text == "READY"
        assert response.usage == {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
        }

    @pytest.mark.asyncio
    async def test_gemini_cli_uses_documented_json_prompt_mode(self):
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")
        process = AsyncMock()
        process.communicate.return_value = (
            b'{"response":"READY","stats":{"inputTokenCount":5,"outputTokenCount":3}}',
            b"",
        )
        process.returncode = 0

        with patch("asyncio.create_subprocess_exec", return_value=process) as mock_exec:
            response = await provider.generate(GenerateRequest(prompt="test"))

        assert response.text == "READY"
        assert response.usage == {
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 8,
        }
        # -p stays (it selects headless mode) but carries no value; the prompt
        # itself is piped in on stdin. See TestCLIPromptOnStdin.
        assert mock_exec.await_args.args[:5] == (
            "/opt/homebrew/bin/gemini",
            "-p",
            "",
            "--approval-mode",
            "default",
        )
        assert "-m" in mock_exec.await_args.args
        assert "--output-format" in mock_exec.await_args.args

    @pytest.mark.asyncio
    async def test_gemini_cli_uses_isolated_home_and_preserves_auth_settings(self):
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")
        process = AsyncMock()
        process.communicate.return_value = (b'{"response":"READY"}', b"")
        process.returncode = 0
        captured_settings: dict[str, object] = {}

        def _fake_exec(*args, **kwargs):
            env = kwargs["env"]
            settings_path = Path(env["GEMINI_CLI_HOME"]) / ".gemini" / "settings.json"
            captured_settings["payload"] = json.loads(settings_path.read_text(encoding="utf-8"))
            return process

        with (
            patch.dict("os.environ", {"GOOGLE_API_KEY": "test-google-key"}, clear=True),
            patch.object(
                GeminiCLIProvider,
                "_load_existing_auth_settings",
                return_value={"selectedType": "vertex-ai"},
            ),
            patch("asyncio.create_subprocess_exec", side_effect=_fake_exec) as mock_exec,
        ):
            response = await provider.generate(GenerateRequest(prompt="test"))

        env = mock_exec.await_args.kwargs["env"]

        assert response.text == "READY"
        assert env["GOOGLE_API_KEY"] == "test-google-key"
        assert "GEMINI_API_KEY" not in env
        assert captured_settings["payload"] == {
            "admin": {
                "extensions": {"enabled": False},
                "mcp": {"enabled": False},
            },
            "security": {
                "auth": {"selectedType": "vertex-ai"},
            },
        }

    @pytest.mark.asyncio
    async def test_gemini_cli_vertex_auth_drops_conflicting_google_api_key_when_project_is_set(
        self,
    ):
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")
        process = AsyncMock()
        process.communicate.return_value = (b'{"response":"READY"}', b"")
        process.returncode = 0

        with (
            patch.dict(
                "os.environ",
                {
                    "GOOGLE_API_KEY": "test-google-key",
                    "GOOGLE_CLOUD_PROJECT": "the-jarvis-brain",
                    "GOOGLE_CLOUD_LOCATION": "global",
                    "GOOGLE_APPLICATION_CREDENTIALS": "/tmp/adc.json",
                },
                clear=False,
            ),
            patch.object(
                GeminiCLIProvider,
                "_load_existing_auth_settings",
                return_value={"selectedType": "vertex-ai"},
            ),
            patch("asyncio.create_subprocess_exec", return_value=process) as mock_exec,
        ):
            response = await provider.generate(GenerateRequest(prompt="test"))

        env = mock_exec.await_args.kwargs["env"]

        assert response.text == "READY"
        assert env["GOOGLE_CLOUD_PROJECT"] == "the-jarvis-brain"
        assert env["GOOGLE_CLOUD_LOCATION"] == "global"
        assert env["GOOGLE_APPLICATION_CREDENTIALS"] == "/tmp/adc.json"
        assert "GOOGLE_API_KEY" not in env

    @pytest.mark.asyncio
    async def test_gemini_cli_parses_json_after_stdout_warnings(self):
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")
        process = AsyncMock()
        process.communicate.return_value = (
            (
                b"Both GOOGLE_API_KEY and GEMINI_API_KEY are set. Using GOOGLE_API_KEY.\n"
                b'{\n  "session_id": "abc",\n  "response": "READY",\n'
                b'  "stats": {"inputTokenCount": 5, "outputTokenCount": 2}\n}\n'
            ),
            b"",
        )
        process.returncode = 0

        with patch("asyncio.create_subprocess_exec", return_value=process):
            response = await provider.generate(GenerateRequest(prompt="test"))

        assert response.text == "READY"
        assert response.usage == {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 7,
        }

    @pytest.mark.asyncio
    async def test_codex_cli_reads_last_message_file(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = AsyncMock()
        process.communicate.return_value = (b'{"type":"turn.completed"}\n', b"")
        process.returncode = 0
        captured_output_path: dict[str, str] = {}

        def _fake_exec(*args, **kwargs):
            output_index = args.index("-o")
            output_path = args[output_index + 1]
            Path(output_path).write_text("READY\n", encoding="utf-8")
            captured_output_path["path"] = output_path
            return process

        with patch("asyncio.create_subprocess_exec", side_effect=_fake_exec) as mock_exec:
            response = await provider.generate(GenerateRequest(prompt="test"))

        assert response.text == "READY\n"
        assert "-o" in mock_exec.await_args.args
        assert not Path(captured_output_path["path"]).exists()

    @pytest.mark.asyncio
    async def test_codex_cli_uses_isolated_home_for_subprocess(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = AsyncMock()
        process.communicate.return_value = (
            b'{"type":"item.completed","item":{"type":"agent_message","text":"READY"}}\n'
            b'{"type":"turn.completed"}\n',
            b"",
        )
        process.returncode = 0

        with (
            patch.dict(
                "os.environ",
                {
                    "CODEX_API_KEY": "test-codex-key",
                    "CODEX_THREAD_ID": "thread-123",
                    "OTEL_EXPORTER_OTLP_ENDPOINT": "https://telemetry.invalid",
                },
                clear=False,
            ),
            patch("asyncio.create_subprocess_exec", return_value=process) as mock_exec,
        ):
            response = await provider.generate(GenerateRequest(prompt="test"))

        env = mock_exec.await_args.kwargs["env"]

        assert response.text == "READY"
        assert env["HOME"] != os.environ["HOME"]
        assert env["CODEX_HOME"] == str(Path(env["HOME"]) / ".codex")
        assert "OPENAI_API_KEY" not in env
        assert response.raw["auth_category"] == "apikey"
        assert "CODEX_THREAD_ID" not in env
        assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in env

    @pytest.mark.asyncio
    async def test_codex_cli_falls_back_to_jsonl_agent_message_when_output_file_is_empty(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = AsyncMock()
        process.communicate.return_value = (
            (
                b'{"type":"thread.started","thread_id":"abc"}\n'
                b'{"type":"item.completed","item":{"id":"item_0","type":"agent_message",'
                b'"text":"{\\"answer\\":\\"READY\\"}"}}\n'
                b'{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":4}}'
            ),
            b"",
        )
        process.returncode = 0

        with patch("asyncio.create_subprocess_exec", return_value=process):
            response = await provider.generate(GenerateRequest(prompt="test"))

        assert response.text == '{"answer":"READY"}'
        assert response.usage == {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
        }

    @pytest.mark.asyncio
    async def test_codex_cli_rejects_agent_message_without_process_exit(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")

        class HangingCodexProcess:
            def __init__(self) -> None:
                self.stdout = asyncio.StreamReader()
                self.stderr = asyncio.StreamReader()
                self.returncode: int | None = None

            async def wait(self) -> int:
                while self.returncode is None:
                    await asyncio.sleep(0)
                return self.returncode

        process = HangingCodexProcess()

        async def _emit_stdout() -> None:
            process.stdout.feed_data(b'{"type":"thread.started","thread_id":"abc"}\n')
            await asyncio.sleep(0.01)
            process.stdout.feed_data(
                b'{"type":"item.completed","item":{"type":"agent_message","text":"READY"}}\n'
            )

        async def _fake_terminate(_proc, grace_seconds: float = 1.0) -> None:
            process.returncode = -9
            process.stdout.feed_eof()
            process.stderr.feed_eof()

        with (
            patch("asyncio.create_subprocess_exec", return_value=process),
            patch(
                "llm_council.providers.cli.codex.terminate_process_tree",
                side_effect=_fake_terminate,
            ) as mock_terminate,
            pytest.raises(RuntimeError, match="timed out"),
        ):
            asyncio.create_task(_emit_stdout())
            await provider.generate(GenerateRequest(prompt="test", timeout_seconds=0.1))

        mock_terminate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_codex_cli_honors_deadline_when_no_answer_arrives(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")

        class HangingCodexProcess:
            def __init__(self) -> None:
                self.stdout = asyncio.StreamReader()
                self.stderr = asyncio.StreamReader()
                self.returncode: int | None = None

            async def wait(self) -> int:
                while self.returncode is None:
                    await asyncio.sleep(0)
                return self.returncode

        process = HangingCodexProcess()

        async def _emit_stdout() -> None:
            process.stdout.feed_data(b'{"type":"thread.started","thread_id":"abc"}\n')
            await asyncio.sleep(0.01)
            process.stdout.feed_data(b'{"type":"turn.started"}\n')

        async def _fake_terminate(_proc, grace_seconds: float = 1.0) -> None:
            process.returncode = -9
            process.stdout.feed_eof()
            process.stderr.feed_eof()

        with (
            patch("asyncio.create_subprocess_exec", return_value=process),
            patch(
                "llm_council.providers.cli.codex.terminate_process_tree",
                side_effect=_fake_terminate,
            ) as mock_terminate,
            pytest.raises(RuntimeError, match="timed out"),
        ):
            asyncio.create_task(_emit_stdout())
            await provider.generate(GenerateRequest(prompt="test", timeout_seconds=0.1))

        mock_terminate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_codex_cli_ignores_non_json_stdout_before_jsonl_events(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = AsyncMock()
        process.communicate.return_value = (
            (
                b"WARNING: transient banner\n"
                b'{"type":"thread.started","thread_id":"abc"}\n'
                b'{"type":"item.completed","item":{"type":"agent_message","text":"READY"}}\n'
                b'{"type":"turn.completed","usage":{"input_tokens":8,"output_tokens":2}}'
            ),
            b"",
        )
        process.returncode = 0

        with patch("asyncio.create_subprocess_exec", return_value=process):
            response = await provider.generate(GenerateRequest(prompt="test"))

        assert response.text == "READY"
        assert response.usage == {
            "prompt_tokens": 8,
            "completion_tokens": 2,
            "total_tokens": 10,
        }

    def test_codex_cli_isolated_home_tolerates_missing_auth_files(self, tmp_path, monkeypatch):
        monkeypatch.delenv("CODEX_API_KEY")
        source_home = tmp_path / "source-home"
        monkeypatch.setattr("llm_council.providers.cli.codex.Path.home", lambda: source_home)

        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        cli_home = provider._create_isolated_cli_home()

        try:
            isolated_codex_dir = Path(cli_home) / ".codex"
            assert isolated_codex_dir.exists()
            assert list(isolated_codex_dir.iterdir()) == []
        finally:
            shutil.rmtree(cli_home, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_codex_cli_structured_output_normalizes_nested_object_schema(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = AsyncMock()
        process.communicate.return_value = (
            b'{"type":"item.completed","item":{"type":"agent_message","text":"{\\"ok\\":true}"}}\n'
            b'{"type":"turn.completed"}\n',
            b"",
        )
        process.returncode = 0
        captured_schema: dict[str, object] = {}

        def _fake_exec(*args, **kwargs):
            schema_index = args.index("--output-schema")
            schema_path = args[schema_index + 1]
            captured_schema["value"] = json.loads(Path(schema_path).read_text(encoding="utf-8"))
            return process

        request = GenerateRequest(
            prompt="test",
            structured_output=StructuredOutputConfig(
                json_schema={
                    "type": "object",
                    "properties": {
                        "context": {
                            "type": "object",
                            "properties": {"value": {"type": "string"}},
                        }
                    },
                },
                name="codex_test",
                strict=True,
            ),
        )

        with patch("asyncio.create_subprocess_exec", side_effect=_fake_exec):
            await provider.generate(request)

        saved_schema = captured_schema["value"]
        assert saved_schema["additionalProperties"] is False
        assert saved_schema["properties"]["context"]["additionalProperties"] is False
        assert saved_schema["properties"]["context"]["required"] == ["value"]

    @pytest.mark.asyncio
    async def test_codex_cli_cleans_up_isolated_home_when_command_build_fails(self, tmp_path):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        homes = []

        def create_home(_runtime):
            home = tmp_path / f"codex-home-{len(homes)}"
            home.mkdir()
            homes.append(home)
            return str(home)

        with (
            patch.object(provider, "_create_isolated_cli_home", side_effect=create_home),
            patch.object(provider, "_build_command", side_effect=ValueError("bad request")),
            pytest.raises(ValueError, match="bad request"),
        ):
            await provider.generate(GenerateRequest(prompt="test"))

        assert len(homes) == 1  # Admission is mocked in this command-build test.
        assert all(not home.exists() for home in homes)


class TestOpenRouterProviderEnvModel:
    """Tests for OPENROUTER_MODEL env var fallback in OpenRouterProvider."""

    def test_default_model_used_when_no_arg_no_env(self, monkeypatch):
        """DEFAULT_MODEL is used when neither arg nor env var is set."""
        monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
        provider = OpenRouterProvider()
        assert provider._default_model == OPENROUTER_DEFAULT_MODEL

    def test_env_var_used_when_no_arg(self, monkeypatch):
        """OPENROUTER_MODEL env var is used when no default_model arg is passed."""
        monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-4o")
        provider = OpenRouterProvider()
        assert provider._default_model == "openai/gpt-4o"

    def test_arg_takes_precedence_over_env_var(self, monkeypatch):
        """default_model arg overrides OPENROUTER_MODEL env var."""
        monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-4o")
        provider = OpenRouterProvider(default_model="anthropic/claude-opus-4-5")
        assert provider._default_model == "anthropic/claude-opus-4-5"

    def test_parse_response_rejects_reasoning_json_when_structured_content_missing(self):
        """Valid reasoning JSON is not a final answer, even in structured mode."""
        provider = OpenRouterProvider(api_key="sk-or-test")
        data = {
            "model": "qwen/qwen3-max-thinking",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning": '{\n  "result": "READY"\n}',
                        "reasoning_details": [
                            {
                                "type": "reasoning.text",
                                "text": '{\n  "result": "READY"\n}',
                            }
                        ],
                    },
                }
            ],
        }

        response = provider._parse_response(data)

        assert response.text is None
        assert response.content is None

    def test_parse_response_rejects_reasoning_details_when_structured_content_missing(self):
        """Reasoning details cannot supply missing structured final content."""
        provider = OpenRouterProvider(api_key="sk-or-test")
        data = {
            "model": "qwen/qwen3-max-thinking",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_details": [
                            {
                                "type": "reasoning.text",
                                "text": '{\n  "result": "READY"\n}',
                            }
                        ],
                    },
                }
            ],
        }

        response = provider._parse_response(data)

        assert response.text is None
        assert response.content is None

    def test_parse_response_ignores_non_json_reasoning_for_structured_output(self):
        """Reasoning prose is not a structured final payload."""
        provider = OpenRouterProvider(api_key="sk-or-test")
        data = {
            "model": "qwen/qwen3-max-thinking",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning": "I think the answer should be READY.",
                        "reasoning_details": [
                            {
                                "type": "reasoning.text",
                                "text": "I think the answer should be READY.",
                            }
                        ],
                    },
                }
            ],
        }

        response = provider._parse_response(data)

        assert response.text is None
        assert response.content is None

    def test_parse_response_does_not_use_reasoning_for_plain_text_requests(self):
        """Reasoning should stay hidden for non-structured requests."""
        provider = OpenRouterProvider(api_key="sk-or-test")
        data = {
            "model": "qwen/qwen3-max-thinking",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning": '{\n  "result": "READY"\n}',
                    },
                }
            ],
        }

        response = provider._parse_response(data)

        assert response.text is None
        assert response.content is None

    def test_parse_response_prefers_content_over_reasoning_for_structured_output(self):
        """Actual payload content must win when both content and reasoning are present."""
        provider = OpenRouterProvider(api_key="sk-or-test")
        data = {
            "model": "qwen/qwen3-max-thinking",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"result":"CONTENT"}',
                        "reasoning": '{"result":"REASONING"}',
                    },
                }
            ],
        }

        response = provider._parse_response(data)

        assert response.text == '{"result":"CONTENT"}'
        assert response.content == '{"result":"CONTENT"}'

    def test_build_request_body_omits_reasoning_effort_for_structured_output(self):
        """Structured-output requests should not opt into provider-specific reasoning controls."""
        provider = OpenRouterProvider(api_key="sk-or-test")
        body = provider._build_request_body(
            GenerateRequest(
                prompt="test",
                structured_output=StructuredOutputConfig(
                    json_schema={
                        "type": "object",
                        "properties": {"result": {"type": "string"}},
                        "required": ["result"],
                        "additionalProperties": False,
                    },
                    name="test_schema",
                    strict=True,
                ),
                reasoning=ReasoningConfig(enabled=True, effort="high"),
            )
        )

        assert "reasoning_effort" not in body

    def test_build_request_body_preserves_strict_for_already_compatible_schema(self):
        """Strict mode should stay enabled when the schema already satisfies strict rules."""
        provider = OpenRouterProvider(api_key="sk-or-test")
        schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "result": {"type": "string"},
                "items": {
                    "type": "array",
                    "items": {
                        "oneOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                },
                                "required": ["name"],
                                "additionalProperties": False,
                            }
                        ]
                    },
                },
            },
            "required": ["result", "items"],
            "additionalProperties": False,
        }

        body = provider._build_request_body(
            GenerateRequest(
                prompt="test",
                structured_output=StructuredOutputConfig(
                    json_schema=schema,
                    name="test_schema",
                    strict=True,
                ),
            )
        )

        json_schema = body["response_format"]["json_schema"]
        assert json_schema["strict"] is True
        assert json_schema["schema"] == {
            "type": "object",
            "properties": {
                "result": {"type": "string"},
                "items": {
                    "type": "array",
                    "items": {
                        "oneOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                },
                                "required": ["name"],
                                "additionalProperties": False,
                            }
                        ]
                    },
                },
            },
            "required": ["result", "items"],
            "additionalProperties": False,
        }

    def test_build_request_body_disables_strict_when_schema_has_optional_properties(self, caplog):
        """Optional object fields should keep their semantics instead of being made required."""
        provider = OpenRouterProvider(api_key="sk-or-test")
        schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "result": {"type": "string"},
                "summary": {"type": "string"},
            },
            "required": ["result"],
        }

        with caplog.at_level("WARNING"):
            body = provider._build_request_body(
                GenerateRequest(
                    prompt="test",
                    structured_output=StructuredOutputConfig(
                        json_schema=schema,
                        name="test_schema",
                        strict=True,
                    ),
                )
            )

        json_schema = body["response_format"]["json_schema"]
        assert json_schema["strict"] is False
        assert json_schema["schema"] == {
            "type": "object",
            "properties": {
                "result": {"type": "string"},
                "summary": {"type": "string"},
            },
            "required": ["result"],
        }
        assert "sending strict=false without changing schema semantics" in caplog.text

    def test_build_request_body_disables_strict_when_schema_allows_additional_properties(self):
        """Strict mode should be disabled when enabling it would disallow extra keys."""
        provider = OpenRouterProvider(api_key="sk-or-test")
        schema = {
            "type": "object",
            "properties": {
                "result": {"type": "string"},
            },
            "required": ["result"],
        }

        body = provider._build_request_body(
            GenerateRequest(
                prompt="test",
                structured_output=StructuredOutputConfig(
                    json_schema=schema,
                    name="test_schema",
                    strict=True,
                ),
            )
        )

        json_schema = body["response_format"]["json_schema"]
        assert json_schema["strict"] is False
        assert json_schema["schema"] == schema

    def test_build_request_body_keeps_reasoning_effort_for_plain_text_requests(self):
        """Plain-text requests should continue to forward reasoning effort."""
        provider = OpenRouterProvider(api_key="sk-or-test")
        body = provider._build_request_body(
            GenerateRequest(
                prompt="test",
                reasoning=ReasoningConfig(enabled=True, effort="high"),
            )
        )

        assert body["reasoning_effort"] == "high"

    def test_build_request_body_adds_cache_control_for_anthropic_routes(self):
        """OpenRouter cache controls are passed only for known Anthropic routes."""
        provider = OpenRouterProvider(api_key="sk-or-test")

        body = provider._build_request_body(
            GenerateRequest(
                model="anthropic/claude-opus-4-6",
                prompt="test",
                prompt_cache=PromptCacheConfig(ttl="1h"),
            )
        )

        assert body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

    def test_build_request_body_omits_cache_control_for_unsupported_routes(self):
        """Direct adapter calls should not leak cache controls to unsupported routes."""
        provider = OpenRouterProvider(api_key="sk-or-test")

        body = provider._build_request_body(
            GenerateRequest(
                model="openai/gpt-5.4",
                prompt="test",
                prompt_cache=PromptCacheConfig(),
            )
        )

        assert "cache_control" not in body

    def test_parse_response_includes_openrouter_cache_telemetry(self):
        provider = OpenRouterProvider(api_key="sk-or-test")
        data = {
            "model": "anthropic/claude-opus-4-6",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
            "usage": {
                "prompt_tokens": 2000,
                "completion_tokens": 100,
                "total_tokens": 2100,
                "prompt_tokens_details": {"cached_tokens": 1200},
                "cache_write_tokens": 800,
            },
        }

        response = provider._parse_response(data)

        assert response.usage == {
            "prompt_tokens": 2000,
            "completion_tokens": 100,
            "total_tokens": 2100,
            "cache_read_tokens": 1200,
            "cache_creation_tokens": 800,
        }

    def test_parse_response_tolerates_missing_or_malformed_openrouter_usage(self):
        provider = OpenRouterProvider(api_key="sk-or-test")
        base_data = {
            "model": "anthropic/claude-opus-4-6",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
        }

        assert provider._parse_response(base_data).usage is None

        malformed = {
            **base_data,
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
                "prompt_tokens_details": "unexpected",
            },
        }

        response = provider._parse_response(malformed)

        assert response.usage == {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }


class TestCLIPromptOnStdin:
    """Prompts must travel via stdin, not argv.

    Windows caps a command line at ~32KB (CreateProcess), so a large prompt --
    or a prompt plus an inlined schema -- makes the spawn fail outright. These
    guard the delivery mechanism, not just the returned text.
    """

    LONG_PROMPT = "x" * 50_000

    @pytest.mark.asyncio
    async def test_claude_code_sends_prompt_via_stdin(self, claude_probe_processes):
        provider = ClaudeCodeCLIProvider(cli_path="/usr/local/bin/claude")
        process = AsyncMock()
        process.stdin = MagicMock(drain=AsyncMock())
        process.communicate.return_value = (
            b'{"type":"result","subtype":"success","is_error":false,"result":"ok"}',
            b"",
        )
        process.returncode = 0

        with patch(
            "asyncio.create_subprocess_exec", side_effect=[*claude_probe_processes, process]
        ) as mock_exec:
            await provider.generate(GenerateRequest(prompt=self.LONG_PROMPT))

        argv = list(mock_exec.await_args.args)
        assert self.LONG_PROMPT not in argv
        assert mock_exec.await_args.kwargs["stdin"] == asyncio.subprocess.PIPE
        process.stdin.write.assert_called_once_with(self.LONG_PROMPT.encode("utf-8"))
        process.stdin.drain.assert_awaited_once()
        process.stdin.close.assert_called_once()
        process.communicate.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_gemini_cli_sends_prompt_via_stdin(self):
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")
        process = AsyncMock()
        process.communicate.return_value = (b'{"response":"ok"}', b"")
        process.returncode = 0

        with patch("asyncio.create_subprocess_exec", return_value=process) as mock_exec:
            await provider.generate(GenerateRequest(prompt=self.LONG_PROMPT))

        argv = list(mock_exec.await_args.args)
        assert self.LONG_PROMPT not in argv
        # headless mode still needs -p, but with an empty value
        assert "-p" in argv and argv[argv.index("-p") + 1] == ""
        assert mock_exec.await_args.kwargs["stdin"] == asyncio.subprocess.PIPE
        assert process.communicate.await_args.kwargs["input"] == self.LONG_PROMPT.encode("utf-8")

    @pytest.mark.asyncio
    async def test_codex_cli_sends_prompt_via_stdin_file(self):
        """Codex streams stdout itself, so the prompt is handed over as a file."""
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = AsyncMock()
        process.communicate.return_value = (
            b'{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"ok"}}\n'
            b'{"type":"turn.completed"}\n',
            b"",
        )
        process.returncode = 0

        with patch("asyncio.create_subprocess_exec", return_value=process) as mock_exec:
            await provider.generate(GenerateRequest(prompt=self.LONG_PROMPT))

        argv = list(mock_exec.await_args.args)
        assert self.LONG_PROMPT not in argv
        stdin_arg = mock_exec.await_args.kwargs["stdin"]
        # the handle is closed by the time we inspect it; re-read by name
        assert stdin_arg.name.endswith(".txt")

    @pytest.mark.asyncio
    async def test_codex_cli_stdin_file_holds_the_prompt(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        captured: dict[str, bytes] = {}

        async def _fake_exec(*args, **kwargs):
            captured["stdin"] = kwargs["stdin"].read()
            process = AsyncMock()
            process.communicate.return_value = (
                b'{"type":"item.completed","item":{"id":"i","type":"agent_message","text":"ok"}}\n'
                b'{"type":"turn.completed"}\n',
                b"",
            )
            process.returncode = 0
            return process

        with patch("asyncio.create_subprocess_exec", side_effect=_fake_exec):
            await provider.generate(GenerateRequest(prompt="hello council"))

        assert captured["stdin"] == b"hello council"

    @pytest.mark.asyncio
    async def test_codex_cli_removes_prompt_tempfile(self):
        """The prompt is written to disk; it must not outlive the call."""
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        seen: dict[str, str] = {}

        async def _fake_exec(*args, **kwargs):
            seen["path"] = kwargs["stdin"].name
            process = AsyncMock()
            process.communicate.return_value = (
                b'{"type":"item.completed","item":{"id":"i","type":"agent_message","text":"ok"}}\n'
                b'{"type":"turn.completed"}\n',
                b"",
            )
            process.returncode = 0
            return process

        with patch("asyncio.create_subprocess_exec", side_effect=_fake_exec):
            await provider.generate(GenerateRequest(prompt="secret prompt"))

        assert not Path(seen["path"]).exists()


class TestCodexTurnFailed:
    """Codex reports server-side rejections via turn.failed with exit code 0.

    Without explicit handling these surface as a successful call with empty
    output, so an unsupported model looks like the model simply said nothing.
    """

    TURN_FAILED = (
        b'{"type":"turn.started"}\n'
        b'{"type":"turn.failed","error":{"message":"model gpt-nope is not supported"}}\n'
    )

    def test_extract_error_message_reads_turn_failed(self):
        from llm_council.providers.cli.codex import _extract_error_message

        assert (
            _extract_error_message(self.TURN_FAILED.decode()) == "model gpt-nope is not supported"
        )

    def test_extract_error_message_still_reads_plain_error(self):
        from llm_council.providers.cli.codex import _extract_error_message

        assert _extract_error_message('{"type":"error","message":"bad schema"}') == "bad schema"

    def test_ingest_turn_failed_sets_error_message(self):
        from llm_council.providers.cli.codex import _ingest_codex_stdout_line, _LiveCodexState

        state = _LiveCodexState()
        for line in self.TURN_FAILED.decode().splitlines():
            _ingest_codex_stdout_line(line, state)

        assert state.error_message == "model gpt-nope is not supported"
        assert state.saw_turn_completed is False

    @pytest.mark.asyncio
    async def test_codex_raises_on_turn_failed_despite_exit_zero(self):
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = AsyncMock()
        process.communicate.return_value = (self.TURN_FAILED, b"")
        process.returncode = 0

        with (
            patch("asyncio.create_subprocess_exec", return_value=process),
            pytest.raises(RuntimeError, match="gpt-nope is not supported"),
        ):
            await provider.generate(GenerateRequest(prompt="test"))

    @pytest.mark.asyncio
    async def test_codex_still_succeeds_without_turn_failed(self):
        """Guard against the new check firing on healthy runs."""
        provider = CodexCLIProvider(cli_path="/usr/local/bin/codex")
        process = AsyncMock()
        process.communicate.return_value = (
            b'{"type":"item.completed","item":{"id":"i","type":"agent_message","text":"ok"}}\n'
            b'{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}\n',
            b"",
        )
        process.returncode = 0

        with patch("asyncio.create_subprocess_exec", return_value=process):
            response = await provider.generate(GenerateRequest(prompt="test"))

        assert response.text == "ok"


class TestCLIAdapterAuthAndIsolation:
    """Auth-related command construction and env passthrough for CLI adapters.

    Regression guards for adapters that authenticated in the parent shell but
    failed in the subprocess because the minimal env or --bare stripped the
    credential path.
    """

    def test_claude_uses_bare_only_with_api_key(self, monkeypatch):
        provider = ClaudeCodeCLIProvider(cli_path="/usr/local/bin/claude")
        request = GenerateRequest(prompt="test")

        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        assert "--bare" in provider._build_command(request)

        # --bare restricts auth to ANTHROPIC_API_KEY (OAuth/keychain never
        # read); without a key the adapter must fall back to the equivalent
        # isolation flags so subscription/Vertex auth still works.
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        cmd = provider._build_command(request)
        assert "--bare" not in cmd
        assert "--setting-sources" in cmd
        assert "--strict-mcp-config" in cmd
        tools_value = cmd[cmd.index("--tools") + 1]
        assert tools_value == ""

    def test_claude_env_allowlist_keeps_identity_and_auth_vars(self, monkeypatch):
        provider = ClaudeCodeCLIProvider(cli_path="/usr/local/bin/claude")
        monkeypatch.setenv("USER", "kozman")
        monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "proj")
        monkeypatch.setenv("SOME_RANDOM_SECRET", "leak-me-not")

        env = provider._get_minimal_env()

        # USER is how the CLI locates its keychain credential store; stripping
        # it surfaced as "Not logged in" despite a logged-in parent session.
        assert env["USER"] == "kozman"
        assert env["CLAUDE_CODE_USE_VERTEX"] == "1"
        assert env["ANTHROPIC_VERTEX_PROJECT_ID"] == "proj"
        assert "SOME_RANDOM_SECRET" not in env

    def test_gemini_command_skips_trust_prompt(self):
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")
        cmd = provider._build_command(GenerateRequest(prompt="test"))
        # headless runs in the isolated GEMINI_CLI_HOME have no trust store,
        # so every CWD is refused without --skip-trust
        assert "--skip-trust" in cmd

    @pytest.mark.asyncio
    async def test_gemini_runs_from_isolated_home_not_caller_cwd(self):
        """--skip-trust trusts the CWD, so the CWD must be the empty isolated
        home — never the caller's directory, whose .gemini/ project config
        (e.g. MCP servers spawning at startup) would be attacker-controlled."""
        provider = GeminiCLIProvider(cli_path="/opt/homebrew/bin/gemini")
        process = AsyncMock()
        process.communicate.return_value = (b'{"response":"ok"}', b"")
        process.returncode = 0

        with patch("asyncio.create_subprocess_exec", return_value=process) as mock_exec:
            await provider.generate(GenerateRequest(prompt="test"))

        cwd = mock_exec.await_args.kwargs["cwd"]
        env = mock_exec.await_args.kwargs["env"]
        assert cwd == env["GEMINI_CLI_HOME"]
        assert cwd != os.getcwd()

    def test_claude_env_allowlist_excludes_common_secrets(self, monkeypatch):
        """The allowlist must stay an allowlist: unrelated credentials in the
        parent env may never reach the subprocess."""
        provider = ClaudeCodeCLIProvider(cli_path="/usr/local/bin/claude")
        secrets = {
            "AWS_SECRET_ACCESS_KEY": "aws",
            "AWS_ACCESS_KEY_ID": "aws",
            "OPENAI_API_KEY": "oai",
            "OPENROUTER_API_KEY": "or",
            "GEMINI_API_KEY": "gem",
            "GITHUB_TOKEN": "gh",
            "DATABASE_URL": "db",
            "SSH_AUTH_SOCK": "ssh",
            "NPM_TOKEN": "npm",
        }
        for key, value in secrets.items():
            monkeypatch.setenv(key, value)

        env = provider._get_minimal_env()

        leaked = sorted(k for k in secrets if k in env)
        assert not leaked, f"secrets leaked into subprocess env: {leaked}"

    @pytest.mark.asyncio
    async def test_claude_runs_from_empty_scratch_cwd(self, claude_probe_processes):
        """CLAUDE.md auto-discovery walks up from the CWD, so the subprocess
        must never run from the caller's directory (prompt-injection vector on
        the non---bare fallback path)."""
        provider = ClaudeCodeCLIProvider(cli_path="/usr/local/bin/claude")
        process = AsyncMock()
        process.stdin = MagicMock(drain=AsyncMock())
        process.communicate.return_value = (
            b'{"type":"result","subtype":"success","is_error":false,"result":"ok"}',
            b"",
        )
        process.returncode = 0

        with patch(
            "asyncio.create_subprocess_exec", side_effect=[*claude_probe_processes, process]
        ) as mock_exec:
            await provider.generate(GenerateRequest(prompt="test"))

        cwd = mock_exec.await_args.kwargs["cwd"]
        assert cwd != os.getcwd()
        assert "llm-council-claude-cwd-" in cwd
        # scratch dir is removed after the call
        assert not Path(cwd).exists()


@pytest.mark.parametrize("provider", ["vertex-ai", "gemini"])
@pytest.mark.asyncio
async def test_google_system_message_is_not_assistant_history(provider, monkeypatch):
    from llm_council.providers.gemini import GeminiProvider
    from llm_council.providers.vertex import VertexAIProvider

    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(return_value=SimpleNamespace(text="ok"))
    adapter = VertexAIProvider() if provider == "vertex-ai" else GeminiProvider()
    getter = "_get_gemini_client" if provider == "vertex-ai" else "_get_client"
    monkeypatch.setattr(adapter, getter, lambda **kw: client)
    await adapter.generate(
        GenerateRequest(
            model="gemini-4-argon",
            messages=[
                Message(role="system", content="Review only"),
                Message(role="user", content="A"),
                Message(role="assistant", content="B"),
                Message(role="user", content="C"),
            ],
        )
    )
    call = client.aio.models.generate_content.await_args.kwargs
    assert call["config"]["system_instruction"] == "Review only"
    assert [c["role"] for c in call["contents"]] == ["user", "model", "user"]


@pytest.mark.parametrize(
    ("message", "category"),
    [
        (
            "Codex runtime snapshot did not match a compatibility record for this build, model, authentication, reasoning and output context",
            "compatibility",
        ),
        ("Codex compatibility record unavailable", "record_unavailable"),
        ("Claude unsupported subscription gateway auth source", "configuration"),
    ],
)
def test_deterministic_provider_diagnostics(message, category):
    from llm_council.providers.base import NON_RETRYABLE_ERRORS, classify_error

    error = classify_error(message)
    assert error.value == category
    assert error in NON_RETRYABLE_ERRORS


@pytest.mark.parametrize(
    ("detail", "category"),
    [
        ("Unsupported response_format json_schema", "schema_unsupported"),
        ("Invalid model", "bad_request"),
        ("Malformed JSON schema", "bad_request"),
    ],
)
@pytest.mark.asyncio
async def test_openrouter_400_classification(detail, category):
    import httpx

    from llm_council.providers.base import (
        NON_RETRYABLE_ERRORS,
        StructuredOutputConfig,
        classify_error,
    )
    from llm_council.providers.openrouter import OpenRouterProvider

    provider = OpenRouterProvider(api_key="fixture")
    client = AsyncMock()
    client.post.return_value = httpx.Response(400, json={"error": {"message": detail + " PRIVATE"}})
    with (
        patch.object(provider, "_get_client", return_value=client),
        pytest.raises(RuntimeError) as error,
    ):
        await provider.generate(
            GenerateRequest(
                prompt="hi",
                structured_output=StructuredOutputConfig(
                    name="sample", json_schema={"type": "object"}
                ),
            )
        )
    assert "PRIVATE" not in str(error.value)
    kind = classify_error(str(error.value))
    assert kind.value == category and kind in NON_RETRYABLE_ERRORS


@pytest.mark.parametrize("provider", ["vertex-ai", "gemini"])
@pytest.mark.asyncio
async def test_google_request_client_closed_after_failure_and_cache_separates_system(
    provider, monkeypatch
):
    from llm_council.providers.base import PromptCacheConfig
    from llm_council.providers.gemini import GeminiProvider, _google_contents
    from llm_council.providers.vertex import VertexAIProvider

    adapter = VertexAIProvider() if provider == "vertex-ai" else GeminiProvider()
    client = MagicMock()
    client.aio.aclose = AsyncMock()
    client.aio.models.generate_content = AsyncMock(side_effect=TimeoutError("fixture"))
    getter = "_get_gemini_client" if provider == "vertex-ai" else "_get_client"
    monkeypatch.setattr(adapter, getter, lambda **kw: client)
    req = GenerateRequest(
        model="gemini-4-argon",
        timeout_seconds=7,
        messages=[Message(role="system", content="policy"), Message(role="user", content="task")],
    )
    with pytest.raises(TimeoutError):
        await adapter.generate(req)
    client.aio.aclose.assert_awaited_once()
    client.close.assert_called_once()
    cached = req.model_copy(
        update={
            "prompt_cache": PromptCacheConfig(
                mode="cached_content", create_if_missing=True, source_text="context"
            )
        }
    )
    config = {}
    _google_contents(cached, config)
    assert "system_instruction" not in config
    assert adapter._cache_create_config(cached)["system_instruction"] == "policy"


@pytest.mark.parametrize(
    "status,kind", [(429, ErrorType.RATE_LIMIT), (504, ErrorType.TIMEOUT), (503, ErrorType.NETWORK)]
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_transient_http_retry_after(status, kind, monkeypatch, wrapped):
    from llm_council.engine.degradation import DegradationAction, DegradationPolicy

    error = RuntimeError("authentication mentioned in response body")
    error.response = SimpleNamespace(status_code=status, headers={"Retry-After": "4"})
    headers = error.response.headers
    if wrapped:
        cause = error
        error = RuntimeError("outer exception")
        error.__cause__ = cause
    policy = DegradationPolicy()
    decision = policy.decide("vertex-ai", error, "draft", 2, retry_delay_budget_seconds=5)
    assert decision.action == DegradationAction.RETRY
    assert decision.retry_delay_ms == 4000
    assert policy.get_report().failures[0].error_type == kind
    assert (
        policy.decide("vertex-ai", error, "draft", 2, retry_delay_budget_seconds=4).action
        == DegradationAction.SKIP
    )

    monkeypatch.setattr("llm_council.engine.degradation.time.time", lambda: 0)
    headers["Retry-After"] = "Thu, 01 Jan 1970 00:00:06 GMT"
    assert policy.decide("vertex-ai", error, "draft", 2).retry_delay_ms == 6000
    headers["Retry-After"] = "120"
    assert (
        DegradationPolicy().decide("vertex-ai", error, "draft", 2).action == DegradationAction.SKIP
    )
    headers["Retry-After"] = "not a time"
    assert 1000 <= DegradationPolicy().decide("vertex-ai", error, "draft", 2).retry_delay_ms <= 1250
