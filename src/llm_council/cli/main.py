"""
CLI entry point for LLM Council.

Commands:
    council run <subagent> <task>  - Run a council task
    council eval <dataset>         - Run a dataset-driven evaluation
    council eval-compare           - Compare named runtime variants on one dataset
    council eval-import-pr         - Import PR review material into local-only storage
    council storage <command>      - Inspect or migrate council artifact storage
    council doctor                  - Check provider status
    council config                  - Manage configuration
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from copy import copy
from functools import wraps
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Annotated, Any

import httpx
import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from llm_council import __version__
from llm_council.engine.orchestrator import runtime_identity
from llm_council.eval_import import import_github_pr_review
from llm_council.evaluation import (
    EvalComparisonReport,
    EvalReport,
    load_eval_dataset,
    load_eval_variants,
    run_eval_comparison,
    run_eval_dataset,
)
from llm_council.protocol.types import ReasoningProfile, RuntimeProfile
from llm_council.providers.concurrency import provider_call_slot
from llm_council.storage.artifacts import ArtifactStore

if TYPE_CHECKING:
    from llm_council.engine.orchestrator import CouncilResult
    from llm_council.protocol.types import CouncilConfig

# Global state for CLI context
_cli_state: dict[str, Any] = {
    "quiet": False,
    "debug": False,
    "no_color": False,
    "config_path": None,
}


def _get_console(*, stderr: bool = False) -> Console:
    """Get console with current settings."""
    return Console(
        no_color=_cli_state["no_color"],
        force_terminal=None if not _cli_state["no_color"] else False,
        stderr=stderr,
    )


def _print(message: str, **kwargs: Any) -> None:
    """Print message unless quiet mode is enabled."""
    if not _cli_state["quiet"]:
        _get_console().print(message, **kwargs)


def _warn(message: str, **kwargs: Any) -> None:
    """Print warnings to stderr so stdout stays machine-readable."""
    if not _cli_state["quiet"]:
        _get_console(stderr=True).print(message, **kwargs)


def _setup_logging() -> None:
    """Configure logging based on debug flag."""
    if _cli_state["debug"]:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            stream=sys.stderr,
        )
        logging.getLogger("llm_council").setLevel(logging.DEBUG)


def _version_callback(value: bool) -> None:
    """Handle --version flag."""
    if value:
        print(f"LLM Council v{__version__}")
        raise typer.Exit()


app = typer.Typer(
    name="council",
    help="Multi-LLM Council Framework - Orchestrate multiple LLM backends",
    no_args_is_help=True,
)
storage_app = typer.Typer(
    help="Inspect and migrate council artifact storage.",
    no_args_is_help=True,
)
app.add_typer(storage_app, name="storage")


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show version and exit",
        ),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress non-essential output"),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable debug logging"),
    ] = False,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Custom config file path"),
    ] = None,
    no_color: Annotated[
        bool,
        typer.Option("--no-color", help="Disable colored output"),
    ] = False,
) -> None:
    """Multi-LLM Council Framework - Orchestrate multiple LLM backends."""
    _cli_state["quiet"] = quiet
    _cli_state["debug"] = debug
    _cli_state["no_color"] = no_color
    _cli_state["config_path"] = config_path
    _setup_logging()


# Agent aliases for backwards compatibility (deprecated -> new agent, mode)
AGENT_ALIASES: dict[str, tuple[str, str | None]] = {
    "implementer": ("drafter", "impl"),
    "architect": ("drafter", "arch"),
    "test-designer": ("drafter", "test"),
    "reviewer": ("critic", "review"),
    "red-team": ("critic", "security"),
    "assessor": ("planner", "assess"),
    "shipper": ("synthesizer", None),
}


def _resolve_agent_alias(subagent: str, mode: str | None = None) -> tuple[str, str | None, bool]:
    """Resolve deprecated agent names to new consolidated agents.

    Returns:
        Tuple of (agent_name, mode, was_deprecated)
    """
    if subagent in AGENT_ALIASES:
        new_agent, default_mode = AGENT_ALIASES[subagent]
        return new_agent, mode or default_mode, True
    return subagent, mode, False


def _get_config_file() -> Path:
    """Get the config file path.

    If a custom path is specified via --config, validates it is within
    allowed directories (home dir or current working directory).
    """
    if _cli_state["config_path"]:
        custom_path = Path(_cli_state["config_path"]).resolve()
        # Security: Ensure config path is within reasonable boundaries
        home = Path.home().resolve()
        cwd = Path.cwd().resolve()
        try:
            # Check if path is under home or cwd
            custom_path.relative_to(home)
        except ValueError:
            try:
                custom_path.relative_to(cwd)
            except ValueError:
                # Path is outside allowed directories - only allow if it exists
                # and is a regular file (not a device, symlink to sensitive file, etc.)
                if not custom_path.exists():
                    raise FileNotFoundError(f"Config file not found: {custom_path}")
        return custom_path
    return Path.home() / ".config" / "llm-council" / "config.yaml"


def _load_config() -> dict[str, Any]:
    """Load full config from file if it exists."""
    config_file = _get_config_file()
    if not config_file.exists():
        return {}

    try:
        raw = config_file.read_text()
        return yaml.safe_load(os.path.expandvars(raw)) or {}
    except (yaml.YAMLError, OSError):
        return {}


def _load_config_defaults() -> dict[str, Any]:
    """Load defaults section from config file."""
    config = _load_config()
    defaults = config.get("defaults", {})
    return defaults if isinstance(defaults, dict) else {}


def _load_provider_configs() -> dict[str, dict[str, Any]]:
    """Extract per-provider configs from config file.

    Reads the ``providers`` list from config.yaml and returns a
    dict keyed by provider name with constructor kwargs
    (e.g. ``api_key`` and ``default_model``).

    Example config.yaml::

        providers:
          - name: openai
            default_model: gpt-5.4
          - name: gemini
            default_model: gemini-3.1-pro-preview

    Returns::

        {"openai": {"api_key": "sk-...", "default_model": "gpt-5.4"},
         "gemini": {"api_key": "AIza...", "default_model": "gemini-3.1-pro-preview"}}
    """
    config = _load_config()
    providers_list = config.get("providers", [])
    if not isinstance(providers_list, list):
        return {}

    result: dict[str, dict[str, Any]] = {}
    for entry in providers_list:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not name or not isinstance(name, str):
            continue
        # Forward known constructor kwargs only
        kwargs: dict[str, Any] = {}
        if "api_key" in entry:
            kwargs["api_key"] = entry["api_key"]
        if "default_model" in entry:
            kwargs["default_model"] = entry["default_model"]
        if kwargs:
            result[name] = kwargs
    return result


def _get_nested_value(data: dict[str, Any], key: str) -> Any:
    """Get a nested value using dot notation (e.g., 'defaults.timeout')."""
    parts = key.split(".")
    current = data
    for part in parts:
        if isinstance(current, dict):
            if part not in current:
                return None
            current = current[part]
        elif isinstance(current, list):
            try:
                idx = int(part)
                current = current[idx]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return current


def _set_nested_value(data: dict[str, Any], key: str, value: Any) -> None:
    """Set a nested value using dot notation."""
    parts = key.split(".")
    current = data
    for part in parts[:-1]:
        if part not in current:
            current[part] = {}
        current = current[part]

    # Parse value if it looks like JSON
    final_value = value
    if isinstance(value, str):
        try:
            final_value = json.loads(value)
        except json.JSONDecodeError:
            final_value = value

    current[parts[-1]] = final_value


def _execution_status(result: Any) -> str:
    status = getattr(result, "execution_status", None)
    if status in ("completed", "degraded", "failed", "cancelled"):
        return str(status)
    return "completed" if getattr(result, "success", False) else "failed"


def _safe_diagnostic(value: Any) -> Any:
    """Redact credential fields and known secret values, not task/output content."""
    credential_name = (
        r"(?:api[_-]?keys?|secrets?|passwords?|credentials?|authorization|cookies?|"
        r"(?:secret[_-]?access|private)[_-]?keys?|"
        r"(?:access|refresh|auth|bearer|id|session)[_-]?tokens?)"
    )
    secret_key = re.compile(
        rf"(?:^|[_-]){credential_name}$|^token$",
        re.IGNORECASE,
    )
    secrets = [
        v
        for k, v in os.environ.items()
        if (secret_key.search(k) or k.upper().endswith("_TOKEN")) and len(v) >= 4
    ]

    def clean(item: Any) -> Any:
        if isinstance(item, dict):
            return {
                key: "[REDACTED]" if secret_key.search(str(key)) else clean(val)
                for key, val in item.items()
            }
        if isinstance(item, (list, tuple)):
            return [clean(val) for val in item]
        if isinstance(item, str):
            for secret in sorted(secrets, key=len, reverse=True):
                item = item.replace(secret, "[REDACTED]")
            item = re.sub(r"(?i)\b(Bearer|Basic)\s+[^\s,;\"']+", r"\1 [REDACTED]", item)
            item = re.sub(
                rf"(?i)((?<![\w-])(?:(?:[\w-]+[_-])?{credential_name}|token)"
                r"\b[\"']?\s*[:=]\s*)"
                r"(?:\"[^\"]*\"|'[^']*'|(?!(?:Bearer|Basic)\b)[^\s,;\"']+)",
                r"\1[REDACTED]",
                item,
            )
            return item
        return item

    return clean(value)


def _prepare_report_result(result: Any) -> Any:
    # Do not revalidate/reclassify engine facts merely by attaching CLI metadata.
    prepared = copy(result)
    for key in (
        "error",
        "validation_errors",
        "provider_errors",
        "degradation_report",
        "health_report",
        "execution_plan",
        "routing_execution_plan",
    ):
        setattr(prepared, key, _safe_diagnostic(getattr(result, key, None)))
    prepared.execution_plan = {
        **(prepared.execution_plan or {}),
        "runtime_identity": runtime_identity(),
    }
    return prepared


def _result_diagnostics(result: Any) -> dict[str, Any]:
    diagnostics = {}
    for key in ("error", "validation_errors", "provider_errors", "degradation_report"):
        value = getattr(result, key, None)
        if value:
            diagnostics[key] = value
    plan = getattr(result, "execution_plan", None) or {}
    for key in (
        "context_preparation",
        "persistence",
        "warnings",
        "degraded_output",
        "provider_auto_fallback",
        "pending_capabilities",
        "cleanup_incomplete",
    ):
        if plan.get(key):
            diagnostics[key] = plan[key]
    return {key: _safe_diagnostic(value) for key, value in diagnostics.items()}


def _resolve_tiers(spec: str, config: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Expand ``--tier`` into aligned provider and model lists from the config ``tiers:``.

    ``complex`` takes every provider's model from that tier; ``claude=complex`` takes only
    that provider from it, so tiers mix per provider (``claude=complex,agy=general``).
    The engine runs one model per provider, so a provider may be selected only once.
    """
    tiers = config.get("tiers")
    if not isinstance(tiers, dict) or not tiers:
        raise ValueError("--tier needs a 'tiers:' section in the Council config file")
    chosen: dict[str, str] = {}
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        only, has_only, name = part.rpartition("=")
        tier = tiers.get(name)
        if not isinstance(tier, dict) or not tier:
            raise ValueError(f"Unknown tier '{name}'. Defined tiers: {', '.join(map(str, tiers))}")
        if has_only and only not in tier:
            raise ValueError(f"Tier '{name}' has no model for provider '{only}'")
        for provider, model in tier.items():
            if has_only and provider != only:
                continue
            if not isinstance(provider, str) or not isinstance(model, str) or not model.strip():
                raise ValueError(f"Tier '{name}' must map provider names to model ID strings")
            if provider in chosen:
                raise ValueError(
                    f"Provider '{provider}' selected twice by --tier; "
                    "use provider=tier to pick one tier per provider"
                )
            chosen[provider] = model.strip()
    if not chosen:
        raise ValueError("--tier selected no providers")
    return list(chosen), list(chosen.values())


def _parse_models(models: str | None, providers: list[str]) -> list[str] | None:
    from llm_council.providers.registry import resolve_provider_name

    model_list = [m.strip() for m in models.split(",") if m.strip()] if models else None
    known_providers = {"openai", "openrouter", "vertex-ai", "gemini", "codex", "claude"}
    known_providers.update(resolve_provider_name(p) for p in providers)
    for model in model_list or []:
        prefix, separator, _ = model.partition(":")
        if separator and prefix and resolve_provider_name(prefix) in known_providers:
            raise ValueError(
                "--models accepts positional literal model IDs, not provider:model mappings. "
                "Remove the provider prefix; order models to match --providers "
                "(or pass multiple OpenRouter model IDs for a single OpenRouter provider)."
            )
    return model_list


def _render_result_markdown(
    result: Any,
    *,
    resolved_mode: str | None = None,
    provider_list: list[str] | None = None,
    include_metrics: bool = True,
) -> str:
    """Render a CouncilResult as clean, human-readable Markdown.

    Covers the council output (or validation errors), the adversarial critique,
    and a metrics summary. Used both for stdout rendering and ``--output`` writes
    when ``--format markdown`` is requested.
    """
    lines: list[str] = []
    success = bool(getattr(result, "success", False))
    status = _execution_status(result).upper()
    lines.append(f"# Council Result: {status}")
    lines.append("")

    if success or getattr(result, "output", None) is not None:
        output = getattr(result, "output", None)
        lines.append("## Output")
        lines.append("")
        if output:
            lines.append("```json")
            lines.append(json.dumps(output, indent=2, default=str))
            lines.append("```")
        else:
            lines.append("_No output produced._")
        lines.append("")
    else:
        lines.append("## Errors")
        lines.append("")
        errors = getattr(result, "validation_errors", None) or []
        top_error = getattr(result, "error", None)
        if top_error:
            errors = [top_error, *errors]
        if errors:
            for err in errors:
                lines.append(f"- {_safe_diagnostic(err)}")
        else:
            lines.append("- Unknown error")
        lines.append("")

    diagnostics = _result_diagnostics(result)
    if diagnostics:
        lines.extend(
            [
                "## Execution Diagnostics",
                "",
                "```json",
                json.dumps(diagnostics, indent=2, default=str),
                "```",
                "",
            ]
        )

    critique = getattr(result, "critique", None)
    if critique:
        lines.append("## Critique")
        lines.append("")
        lines.append(str(critique).strip())
        lines.append("")

    if include_metrics:
        lines.append("## Metrics")
        lines.append("")
        lines.append(f"- Duration: {getattr(result, 'duration_ms', 0)}ms")
        lines.append(f"- Synthesis attempts: {getattr(result, 'synthesis_attempts', 1)}")
        cost_estimate = getattr(result, "cost_estimate", None)
        if cost_estimate is not None:
            cost = getattr(cost_estimate, "estimated_cost_usd", None)
            if cost is not None:
                lines.append(f"- Estimated cost: ${cost:.4f}")
            else:
                lines.append("- Total cost: unknown (billing data unavailable)")
            reported_cost = getattr(cost_estimate, "reported_usage_estimate_usd", None)
            if reported_cost is not None:
                lines.append(f"- Estimated cost of normalized reported usage: ${reported_cost:.8g}")
        run_id = getattr(result, "run_id", None)
        if run_id:
            lines.append(f"- Run ID: {run_id}")

        execution_plan = getattr(result, "execution_plan", None) or {}
        plan_mode = execution_plan.get("mode") or resolved_mode
        if plan_mode:
            lines.append(f"- Mode: {plan_mode}")
        plan_providers = execution_plan.get("providers") or provider_list
        if plan_providers:
            lines.append(f"- Providers: {', '.join(plan_providers)}")
        lines.append("")

    routing_decision = getattr(result, "routing_decision", None)
    if getattr(result, "routed", False) and routing_decision:
        lines.append("## Routing")
        lines.append("")
        routing_mode = routing_decision.get("mode")
        mode_suffix = f" --mode {routing_mode}" if isinstance(routing_mode, str) else ""
        lines.append(f"- Routed to: {routing_decision.get('subagent_to_run')}{mode_suffix}")
        lines.append(f"- Router reasoning: {routing_decision.get('reasoning') or 'n/a'}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _validate_output_destination(path: Path) -> None:
    """Probe the destination without changing an existing invocation's result."""
    if path.exists() and not path.is_file():
        raise ValueError(f"Output is not a regular file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}."):
        pass


def _write_result(path: Path, payload: str) -> None:
    """Atomically publish the already-rendered result without changing its format."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            if not payload.endswith("\n"):
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _execute_run(run: Callable[[], Awaitable[CouncilResult]]) -> CouncilResult:
    """Own CLI signals and a finite cleanup window, not library-global handlers."""
    from llm_council.engine.orchestrator import CouncilResult

    loop = asyncio.new_event_loop()
    received_signal = 0
    handlers: dict[int, Callable[[int, FrameType | None], Any] | int | None] = {}
    cancellation_result: CouncilResult | None = None

    async def capture_result() -> CouncilResult:
        nonlocal cancellation_result
        try:
            return await run()
        except asyncio.CancelledError as exc:
            # Python 3.10 can replace CancelledError at a Task boundary.
            cancellation_result = getattr(exc, "result", None)
            raise

    async def supervise() -> CouncilResult:
        nonlocal received_signal
        interrupted: asyncio.Future[int] = loop.create_future()
        active = loop.create_task(capture_result())

        def handle_signal(signum: int, _frame: FrameType | None) -> None:
            nonlocal received_signal
            if received_signal:
                os.write(2, b"Second signal: cleanup incomplete.\n")
                os._exit(128 + signum)
            received_signal = signum
            loop.call_soon_threadsafe(active.cancel)
            loop.call_soon_threadsafe(interrupted.set_result, signum)

        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, handle_signal)
        waiters: tuple[asyncio.Future[Any], ...] = (active, interrupted)
        await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        if not received_signal:
            interrupted.cancel()
            return active.result()

        done, _ = await asyncio.wait({active}, timeout=5.0)
        result = cancellation_result or CouncilResult(
            success=False,
            execution_status="cancelled",
            error="Council run cancelled.",
        )
        if done:
            try:
                active.result()
            except (asyncio.CancelledError, Exception):
                pass
        else:
            result.error = "Council run cancelled; cleanup incomplete after 5 seconds."
        result.execution_status = "cancelled"
        result.success = False
        return result.model_copy(update={"signal_number": received_signal})

    try:
        return loop.run_until_complete(supervise())
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        # Unlike asyncio.run(), do not wait without a deadline a second time.
        for pending in asyncio.all_tasks(loop):
            pending.cancel()
        loop.close()


def _run_contract(command: Callable[..., None]) -> Callable[..., None]:
    """Normalize post-parse failures without replacing Typer's usage errors."""

    @wraps(command)
    def invoke(*args: Any, **kwargs: Any) -> None:
        from llm_council.engine.orchestrator import CouncilResult

        output_file = kwargs.get("output_file")
        output_json = kwargs.get("output_json", False)
        markdown_output = False
        destination_valid = False
        try:
            output_format = (kwargs.get("output_format") or "").strip().lower()
            markdown_output = output_format in {"md", "markdown"}
            if output_format == "json":
                output_json = True
            if output_file:
                _validate_output_destination(output_file)
                destination_valid = True
            if not output_format and not output_json:
                default_format = (
                    (_load_config_defaults().get("output_format") or "").strip().lower()
                )
                output_json = default_format == "json"
                markdown_output = default_format in {"md", "markdown"}
            kwargs["output_json"] = output_json
            command(*args, **kwargs)
        except typer.Exit:
            raise
        except BrokenPipeError:
            # Prevent Python's shutdown flush from changing exit 1 into exit 120.
            try:
                with open(os.devnull, "w") as sink:
                    os.dup2(sink.fileno(), sys.stdout.fileno())
            except (OSError, ValueError):
                pass
            raise typer.Exit(1)
        except Exception as exc:
            result = _prepare_report_result(CouncilResult(success=False, error=str(exc)))
            payload = (
                _render_result_markdown(result)
                if markdown_output
                else json.dumps(result.model_dump(), indent=2, default=str)
            )
            if output_file:
                if destination_valid:
                    try:
                        _write_result(output_file, payload)
                    except OSError as write_error:
                        _get_console(stderr=True).print(
                            f"Error writing result: {_safe_diagnostic(str(write_error))}",
                            markup=False,
                        )
                _get_console(stderr=True).print(f"Error: {result.error}", markup=False)
            elif output_json or markdown_output:
                print(payload, flush=True)
            else:
                _get_console(stderr=True).print(f"Error: {result.error}", markup=False)
            raise typer.Exit(1)

    return invoke


@app.command()
@_run_contract
def run(
    subagent: Annotated[str, typer.Argument(help="Subagent type (drafter, critic, planner, etc.)")],
    task: Annotated[str | None, typer.Argument(help="Task description")] = None,
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="Agent mode (e.g., impl/arch/test for drafter)"),
    ] = None,
    providers: Annotated[
        str | None,
        typer.Option("--providers", "-p", help="Comma-separated provider list"),
    ] = None,
    models: Annotated[
        str | None,
        typer.Option("--models", "-m", help="Comma-separated model IDs for multi-model council"),
    ] = None,
    tier: Annotated[
        str | None,
        typer.Option(
            "--tier",
            help="Named model tier(s) from config 'tiers:' (e.g. complex, or claude=complex,"
            "antigravity-cli=general); excludes --providers/--models",
        ),
    ] = None,
    no_artifacts: Annotated[
        bool,
        typer.Option("--no-artifacts", help="Disable artifact storage"),
    ] = False,
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
    output_format: Annotated[
        str | None,
        typer.Option(
            "--format",
            help="Output format: 'json' or 'markdown' (alias 'md'). "
            "Default preserves the rich/JSON behavior.",
        ),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Show detailed output"),
    ] = False,
    timeout: Annotated[
        int | None,
        typer.Option(
            "--timeout",
            "-t",
            help="Provider timeout in seconds (10-3600; default 120). Vertex retries share it.",
        ),
    ] = None,
    temperature: Annotated[
        float | None,
        typer.Option("--temperature", help="Model temperature (0.0-2.0)"),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Max output tokens"),
    ] = None,
    prompt_cache_auto: Annotated[
        bool,
        typer.Option(
            "--prompt-cache-auto",
            help="Opt in to automatic provider caching; provider retention and charges may apply",
        ),
    ] = False,
    runtime_profile: Annotated[
        RuntimeProfile,
        typer.Option(
            "--runtime-profile",
            help="High-level runtime budget override: default or bounded",
        ),
    ] = RuntimeProfile.DEFAULT,
    reasoning_profile: Annotated[
        ReasoningProfile,
        typer.Option(
            "--reasoning-profile",
            help="High-level reasoning override: default, off, or light",
        ),
    ] = ReasoningProfile.DEFAULT,
    input_file: Annotated[
        str | None,
        typer.Option("--input", "-i", help="Read task from file (use '-' for stdin)"),
    ] = None,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write output to file"),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show what would run without executing"),
    ] = False,
    context: Annotated[
        str | None,
        typer.Option("--context", "--system", help="Additional system context/instructions"),
    ] = None,
    files: Annotated[
        list[str] | None,
        typer.Option(
            "--files",
            "-f",
            help="File paths to include as context (repeatable, or comma-separated)",
        ),
    ] = None,
    schema_file: Annotated[
        Path | None,
        typer.Option("--schema", help="Custom output schema JSON file"),
    ] = None,
    route: Annotated[
        bool,
        typer.Option(
            "--route",
            help="When running router, execute the routed subagent and mode after classification",
        ),
    ] = False,
) -> None:
    """Run a council task with the specified subagent."""
    console = _get_console()

    # Handle input from file or stdin
    task_text = task
    if input_file:
        if input_file == "-":
            task_text = sys.stdin.read().strip()
        else:
            input_path = Path(input_file)
            if not input_path.exists():
                raise ValueError(f"Input file not found: {input_file}")
            task_text = input_path.read_text().strip()

    if not task_text:
        raise ValueError("No task provided. Use positional argument or --input")

    # Input validation: limit task size to prevent resource exhaustion
    max_task_length = 100_000  # Character limit, not UTF-8 bytes.
    if len(task_text) > max_task_length:
        raise ValueError(
            f"Task too long ({len(task_text):,} chars). Maximum is {max_task_length:,} characters."
        )

    # Read --files and merge into context
    context_metadata: dict[str, Any] = {}
    if files:
        file_context_parts: list[str] = []
        max_total_bytes = 200_000  # Character caps, not UTF-8 byte caps.
        max_per_file = 50_000
        total_bytes = 0
        file_entries: list[dict[str, Any]] = []
        warnings: list[str] = []
        # Flatten: each entry can be comma-separated or a single path
        all_paths = [p.strip() for entry in files for p in entry.split(",")]
        for fpath in all_paths:
            if not fpath:
                continue
            p = Path(fpath)
            if not p.exists():
                raise ValueError(f"File not found: {fpath}")
            content = p.read_text(encoding="utf-8", errors="replace")
            original_chars = len(content)
            retained_chars = original_chars
            truncated = False
            if len(content) > max_per_file:
                content = content[:max_per_file]
                retained_chars = len(content)
                truncated = True
                warning = f"Truncated {fpath} to {max_per_file} chars."
                warnings.append(warning)
                _warn(f"[yellow]Warning:[/yellow] {warning}")
            if total_bytes + len(content) > max_total_bytes:
                raise ValueError(f"Cannot include {fpath}: 200000 character total limit")
            total_bytes += len(content)
            file_context_parts.append(f"=== FILE: {fpath} ===\n{content}\n=== END: {fpath} ===")
            file_entries.append(
                {
                    "path": fpath,
                    "status": "included",
                    "original_chars": original_chars,
                    "retained_chars": retained_chars,
                    "truncated": truncated,
                }
            )
        if file_context_parts:
            file_block = "\n\n".join(file_context_parts)
            context = f"{context}\n\n{file_block}" if context else file_block
        context_metadata = {
            "files": file_entries,
            "warnings": warnings,
            "limits": {
                "max_total_chars": max_total_bytes,
                "max_per_file_chars": max_per_file,
            },
            "total_retained_chars": total_bytes,
        }

    # Load defaults from config file
    config_defaults = _load_config_defaults()

    # Resolve the effective output format. Precedence:
    #   1. --format CLI flag (json | markdown/md)
    #   2. --json flag (back-compat shorthand for --format json)
    #   3. config output_format (json | markdown/md | rich)
    # Default preserves the existing rich/JSON behavior.
    _format_aliases = {"json": "json", "markdown": "markdown", "md": "markdown"}
    markdown_output = False
    if output_format is not None:
        normalized_format = _format_aliases.get(output_format.strip().lower())
        if normalized_format is None:
            raise ValueError(
                f"Invalid --format '{output_format}'. Valid values: json, markdown (alias: md)."
            )
        if normalized_format == "json":
            output_json = True
        else:
            markdown_output = True
            output_json = False
    elif output_json:
        # Explicit --json flag already enables JSON output.
        pass
    else:
        config_format = (config_defaults.get("output_format") or "").strip().lower()
        if config_format == "json":
            output_json = True
        elif _format_aliases.get(config_format) == "markdown":
            markdown_output = True

    # Resolve agent aliases
    resolved_agent, resolved_mode, was_deprecated = _resolve_agent_alias(subagent, mode)
    if route and resolved_agent != "router":
        raise ValueError("--route can only be used with the router subagent")

    # Show deprecation warning
    if was_deprecated:
        _warn(
            f"[yellow]Warning:[/yellow] '{subagent}' is deprecated. "
            f"Use '{resolved_agent}' instead. (Will be removed in v1.0)",
        )

    if tier:
        if providers or models:
            raise ValueError("--tier cannot be combined with --providers or --models")
        tier_providers, tier_models = _resolve_tiers(tier, _load_config())
        providers, models = ",".join(tier_providers), ",".join(tier_models)

    # Build provider list
    if providers:
        provider_list = [p.strip() for p in providers.split(",")]
    else:
        provider_list = config_defaults.get("providers", ["openrouter"])

    # Get timeout (CLI > config > default)
    effective_timeout = timeout if timeout is not None else config_defaults.get("timeout", 120)
    if not 10 <= effective_timeout <= 3600:
        raise ValueError("Timeout must be between 10 and 3600 seconds")
    max_retries = config_defaults.get("max_retries", 3)
    enable_degradation = config_defaults.get("enable_degradation", True)

    model_list = _parse_models(models, provider_list)

    custom_schema = None
    if schema_file:
        if not schema_file.is_file():
            raise ValueError(f"Schema file not found: {schema_file}")
        custom_schema = json.loads(schema_file.read_text())

    # Handle dry-run
    if dry_run:
        if output_json or output_file:
            plan = {
                "kind": "plan",
                "execution_status": "not_executed",
                "subagent": resolved_agent,
                "mode": resolved_mode,
                "providers": provider_list,
                "models": model_list,
                "timeout": effective_timeout,
                "context_metadata": context_metadata,
                "runtime_profile": runtime_profile.value,
                "reasoning_profile": reasoning_profile.value,
                "prompt_cache_auto": prompt_cache_auto,
            }
            if output_file:
                _write_result(output_file, json.dumps(plan, indent=2))
            else:
                print(json.dumps(plan, indent=2), flush=True)
            return
        effective_schema: str = str(schema_file) if schema_file else "default"
        if not schema_file:
            try:
                from llm_council.subagents import get_effective_schema, load_subagent

                effective_schema = (
                    get_effective_schema(load_subagent(resolved_agent), resolved_mode) or "default"
                )
            except Exception:
                effective_schema = "default"

        _print(f"[bold]Dry run:[/bold] would execute {resolved_agent}")
        _print(f"  Mode: {resolved_mode or 'default'}")
        _print(f"  Providers: {', '.join(provider_list)}")
        _print(f"  Models: {', '.join(model_list) if model_list else 'default'}")
        _print(f"  Timeout: {effective_timeout}s")
        _print(f"  Temperature: {temperature if temperature is not None else 'default'}")
        _print(f"  Max tokens: {max_tokens if max_tokens is not None else 'default'}")
        _print(f"  Runtime profile: {runtime_profile.value}")
        _print(f"  Reasoning profile: {reasoning_profile.value}")
        _print(f"  Automatic prompt cache: {'on' if prompt_cache_auto else 'off'}")
        ctx_display = context[:50] + "..." if context and len(context) > 50 else context or "none"
        _print(f"  Context: {ctx_display}")
        _print(f"  Schema: {effective_schema}")
        _print(f"  Follow router: {'yes' if route else 'no'}")
        _print(f"  Task: {task_text[:100]}{'...' if len(task_text) > 100 else ''}")
        return

    if not output_json and not output_file:
        mode_str = f" --mode {resolved_mode}" if resolved_mode else ""
        if model_list and len(model_list) > 1:
            _print(
                f"[bold blue]Council[/bold blue] Running {resolved_agent}{mode_str} with "
                f"{len(model_list)} models..."
            )
        else:
            _print(
                f"[bold blue]Council[/bold blue] Running {resolved_agent}{mode_str} with "
                f"{len(provider_list)} provider(s)..."
            )

    try:
        from llm_council import Council
        from llm_council.protocol.types import CouncilConfig

        config = CouncilConfig(
            providers=provider_list,
            models=model_list,
            timeout=effective_timeout,
            max_retries=max_retries,
            enable_artifact_store=not no_artifacts,
            enable_health_check=False,
            enable_graceful_degradation=enable_degradation,
            mode=resolved_mode,
            temperature=temperature,
            max_tokens=max_tokens,
            prompt_cache_auto=prompt_cache_auto,
            runtime_profile=runtime_profile,
            reasoning_profile=reasoning_profile,
            system_context=context,
            context_metadata=context_metadata,
            output_schema=custom_schema,
            follow_router=route,
            provider_configs=_load_provider_configs(),
        )

        council = Council(config=config)
        result = _execute_run(
            lambda: council.run(task=task_text, subagent=resolved_agent, follow_router=route)
        )
        result = _prepare_report_result(result)

        if markdown_output:
            output_payload = _render_result_markdown(
                result,
                resolved_mode=resolved_mode,
                provider_list=provider_list,
            )
        else:
            output_payload = json.dumps(result.model_dump(), indent=2, default=str)

        # Write to file or stdout
        if output_file:
            _write_result(output_file, output_payload)
        elif markdown_output:
            print(output_payload, end="" if output_payload.endswith("\n") else "\n")
        elif output_json:
            print(output_payload, flush=True)
        else:
            status = _execution_status(result)
            style = (
                "green" if status == "completed" else "yellow" if status == "degraded" else "red"
            )
            body = (
                json.dumps(result.output, indent=2)
                if result.success or result.output is not None
                else "\n".join(result.validation_errors or [result.error or "Unknown error"])
            )
            console.print(
                Panel(Text(body), title=f"Council Result: {status.upper()}", border_style=style)
            )
            diagnostics = _result_diagnostics(result)
            if diagnostics:
                console.print("Execution Diagnostics:")
                console.print(json.dumps(diagnostics, indent=2, default=str), markup=False)

            if verbose:
                console.print("\n[bold]Metrics:[/bold]")
                console.print(f"  Duration: {result.duration_ms}ms")
                console.print(f"  Attempts: {result.synthesis_attempts}")
                if result.cost_estimate:
                    cost = result.cost_estimate.estimated_cost_usd
                    console.print(
                        f"  Est. cost: ${cost:.4f}"
                        if cost is not None
                        else "  Total cost: unknown (billing data unavailable)"
                    )
                    reported_cost = result.cost_estimate.reported_usage_estimate_usd
                    if reported_cost is not None:
                        console.print(f"  Normalized reported usage estimate: ${reported_cost:.8g}")
                if result.execution_plan:
                    console.print("\n[bold]Execution Plan:[/bold]")
                    console.print(
                        f"  Mode: {result.execution_plan.get('mode') or resolved_mode or 'default'}"
                    )
                    console.print(
                        f"  Schema: {result.execution_plan.get('schema_name') or 'none'} "
                        f"({result.execution_plan.get('schema_source') or 'unknown'})"
                    )
                    console.print(
                        f"  Model pack: {result.execution_plan.get('model_pack') or 'default'} "
                        f"({result.execution_plan.get('model_pack_source') or 'unknown'})"
                    )
                    console.print(
                        "  Execution profile: "
                        f"{result.execution_plan.get('execution_profile') or 'prompt_only'}"
                    )
                    console.print(
                        "  Runtime profile: "
                        f"{result.execution_plan.get('runtime_profile') or 'default'}"
                    )
                    console.print(
                        f"  Budget class: {result.execution_plan.get('budget_class') or 'normal'}"
                    )
                    providers_display = result.execution_plan.get("providers") or provider_list
                    console.print(f"  Providers: {', '.join(providers_display)}")
                    required_capabilities = result.execution_plan.get("required_capabilities") or []
                    if required_capabilities:
                        console.print(
                            "  Required capabilities: " + ", ".join(required_capabilities)
                        )
                    registered_tools = result.execution_plan.get("registered_tools") or []
                    if registered_tools:
                        console.print("  Registered tools: " + ", ".join(registered_tools))
                    evidence_items = result.execution_plan.get("evidence_items")
                    if evidence_items:
                        console.print(f"  Evidence items: {evidence_items}")
                    executed_capabilities = result.execution_plan.get("executed_capabilities") or []
                    if executed_capabilities:
                        console.print(
                            "  Executed capabilities: " + ", ".join(executed_capabilities)
                        )
                    pending_capabilities = result.execution_plan.get("pending_capabilities") or []
                    if pending_capabilities:
                        console.print("  Pending capabilities: " + ", ".join(pending_capabilities))
                    model_overrides = result.execution_plan.get("model_overrides") or {}
                    if model_overrides:
                        console.print(
                            "  Model overrides: "
                            + ", ".join(
                                f"{provider}={model}"
                                for provider, model in sorted(model_overrides.items())
                            )
                        )
                    reasoning = result.execution_plan.get("reasoning")
                    reasoning_profile_used = result.execution_plan.get("reasoning_profile")
                    if reasoning_profile_used:
                        console.print(f"  Reasoning profile: {reasoning_profile_used}")
                    phase_token_budgets = result.execution_plan.get("phase_token_budgets") or {}
                    if phase_token_budgets:
                        console.print(
                            "  Phase token budgets: "
                            + ", ".join(
                                f"{phase}={tokens}" for phase, tokens in phase_token_budgets.items()
                            )
                        )
                    if reasoning:
                        console.print(
                            "  Reasoning: "
                            + ", ".join(
                                f"{key}={value}"
                                for key, value in reasoning.items()
                                if value is not None
                            )
                        )
                    preflight = result.execution_plan.get("preflight_estimate") or {}
                    if preflight:
                        console.print(
                            "  Preflight strategy: "
                            f"{preflight.get('request_strategy', 'single_run')}"
                        )
                    context_prep = result.execution_plan.get("context_preparation") or {}
                    if context_prep.get("warnings"):
                        console.print("  Context warnings:")
                        for warning in context_prep["warnings"]:
                            console.print(f"    - {warning}")
                    if result.execution_plan.get("warnings"):
                        console.print("  Runtime warnings:")
                        for warning in result.execution_plan["warnings"]:
                            console.print(f"    - {warning}")
                if result.routed and result.routing_decision:
                    routing_mode = result.routing_decision.get("mode")
                    routing_mode_suffix = (
                        f" --mode {routing_mode}" if isinstance(routing_mode, str) else ""
                    )
                    console.print("\n[bold]Routing:[/bold]")
                    console.print(
                        "  Routed to: "
                        f"{result.routing_decision.get('subagent_to_run')}"
                        f"{routing_mode_suffix}"
                    )
                    console.print(
                        f"  Router reasoning: {result.routing_decision.get('reasoning') or 'n/a'}"
                    )

        sys.stdout.flush()
        sys.stderr.flush()
        if not result.success:
            signum = getattr(result, "signal_number", None)
            raise typer.Exit(128 + signum if isinstance(signum, int) else 1)
    except Exception:
        raise


@app.command()
def doctor(
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
    provider_filters: Annotated[
        list[str] | None,
        typer.Option("--provider", help="Check one or more specific providers"),
    ] = None,
    deep: Annotated[
        bool,
        typer.Option(
            "--deep",
            help=(
                "Run a low-cost non-interactive generation probe after the normal provider health "
                "check. This may incur API/CLI usage."
            ),
        ),
    ] = False,
    probe_timeout: Annotated[
        float,
        typer.Option(
            "--probe-timeout",
            min=1.0,
            help="Timeout in seconds for the deep readiness probe",
        ),
    ] = 5.0,
) -> None:
    """Check provider availability and configuration."""
    console = _get_console()

    # Apply output_format default from config (CLI flag takes precedence)
    if not output_json:
        config_defaults = _load_config_defaults()
        output_json = config_defaults.get("output_format") == "json"

    if not output_json:
        _print("[bold blue]Council Doctor[/bold blue] Checking providers...\n")

    from llm_council.providers.registry import ANTIGRAVITY_PROVIDER, get_registry

    registry = get_registry()
    provider_names = registry.list_providers()

    if provider_filters:
        requested = [
            item.strip() for raw in provider_filters for item in raw.split(",") if item.strip()
        ]
        selected: list[str] = []
        for requested_name in requested:
            normalized = registry.resolve_name(requested_name)
            if normalized not in provider_names:
                if output_json:
                    print(
                        json.dumps(
                            {
                                "error": f"Unknown provider: {requested_name}",
                                "available": provider_names,
                            }
                        )
                    )
                else:
                    console.print(f"[red]Error:[/red] Unknown provider: {requested_name}")
                    console.print(f"Available: {', '.join(provider_names)}")
                raise typer.Exit(1)
            if normalized not in selected:
                selected.append(normalized)
        provider_names = selected
    else:
        provider_names = [name for name in provider_names if name != ANTIGRAVITY_PROVIDER]

    if not provider_names:
        if output_json:
            print(json.dumps({"providers": [], "error": "No providers registered"}))
        else:
            console.print("[yellow]No providers registered.[/yellow]")
            console.print("Install provider packages: pip install the-llm-council[all]")
        return

    # Load per-provider config so doctor shows configured models
    provider_cfgs = _load_provider_configs()

    def _extract_http_error_message(error: httpx.HTTPStatusError) -> str:
        """Extract a provider-supplied error message when available."""

        try:
            payload = error.response.json()
        except ValueError:
            payload = None

        if isinstance(payload, dict):
            nested_error = payload.get("error")
            if isinstance(nested_error, dict):
                message = nested_error.get("message")
                if isinstance(message, str) and message.strip():
                    return message.strip()
            message = payload.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()

        text = error.response.text.strip()
        if text:
            return text
        return str(error)

    def _format_probe_failure(name: str, provider: Any, error: Exception) -> str:
        """Render deep-probe failures with provider-specific guidance when possible."""

        if isinstance(error, httpx.HTTPStatusError):
            status_code = error.response.status_code
            upstream_message = _extract_http_error_message(error)
            configured_model = getattr(provider, "_default_model", None)
            lowered_message = upstream_message.lower()
            if (
                name == "openrouter"
                and status_code == 404
                and isinstance(configured_model, str)
                and configured_model.strip()
                and (
                    "deprecated" in lowered_message
                    or "deprecation" in lowered_message
                    or ("transition" in lowered_message and "access" in lowered_message)
                )
            ):
                return (
                    f"OpenRouter probe failed for configured model '{configured_model}': "
                    f"{upstream_message} Update providers.openrouter.default_model or use --models."
                )
            generic_message = str(error)
            if upstream_message and upstream_message not in generic_message:
                return f"{generic_message} - {upstream_message}"
        return str(error)

    async def _run_deep_probe(name: str, provider: Any) -> dict[str, Any]:
        from time import perf_counter

        from llm_council.providers.base import (
            GenerateRequest,
            GenerateResponse,
            ensure_text_response,
        )

        start = perf_counter()
        async with provider_call_slot(name, timeout_seconds=max(float(probe_timeout), 1.0)):
            response = await provider.generate(
                GenerateRequest(
                    prompt="Reply with OK and nothing else.",
                    timeout_seconds=probe_timeout,
                )
            )
        latency_ms = round((perf_counter() - start) * 1000, 1)
        if not isinstance(response, GenerateResponse):
            raise TypeError("Deep probe requires a non-streaming GenerateResponse.")
        ensure_text_response(response, provider=name, phase="probe")
        text = (response.text or "").strip()
        return {
            "probe_ok": True,
            "probe_message": text[:120],
            "probe_latency_ms": latency_ms,
        }

    async def _check_provider(name: str) -> dict[str, Any]:
        try:
            kwargs = provider_cfgs.get(name, {})
            provider = registry.get_provider(name, **kwargs)
            result = await provider.doctor()
            payload = {
                "name": name,
                "ok": result.ok,
                "message": result.message or "",
                "latency_ms": result.latency_ms,
            }
            details = dict(result.details or {})
            if details:
                payload["details"] = details
            if deep:
                if result.ok:
                    try:
                        payload.update(await _run_deep_probe(name, provider))
                    except Exception as e:
                        payload.update(
                            {
                                "probe_ok": False,
                                "probe_message": _format_probe_failure(name, provider, e),
                                "probe_latency_ms": None,
                            }
                        )
                else:
                    payload.update(
                        {
                            "probe_ok": False,
                            "probe_message": "Skipped because base doctor failed",
                            "probe_latency_ms": None,
                        }
                    )
            return payload
        except Exception as e:
            payload = {
                "name": name,
                "ok": False,
                "message": str(e),
                "latency_ms": None,
            }
            if deep:
                payload.update(
                    {
                        "probe_ok": False,
                        "probe_message": "Skipped because provider initialization failed",
                        "probe_latency_ms": None,
                    }
                )
            return payload

    async def _run_all_checks() -> list[dict[str, Any]]:
        if deep:
            results: list[dict[str, Any]] = []
            for name in provider_names:
                results.append(await _check_provider(name))
            return results
        return await asyncio.gather(*[_check_provider(n) for n in provider_names])

    results = asyncio.run(_run_all_checks())

    if output_json:
        print(json.dumps({"providers": results}, indent=2))
    else:
        table = Table(title="Provider Status")
        table.add_column("Provider", style="cyan")
        table.add_column("Status")
        table.add_column("Message")
        table.add_column("Latency")
        if deep:
            table.add_column("Probe")
            table.add_column("Probe Latency")

        for r in results:
            status = "[green]OK[/green]" if r["ok"] else "[red]FAIL[/red]"
            latency = f"{r['latency_ms']:.0f}ms" if r["latency_ms"] else "-"
            row = [r["name"], status, r["message"] or "-", latency]
            if deep:
                probe_status = "[green]OK[/green]" if r.get("probe_ok") else "[red]FAIL[/red]"
                probe_latency = (
                    f"{r['probe_latency_ms']:.0f}ms" if r.get("probe_latency_ms") else "-"
                )
                row.extend([f"{probe_status} {r.get('probe_message') or '-'}", probe_latency])
            table.add_row(*row)

        console.print(table)


@app.command("eval")
def evaluate(
    dataset_path: Annotated[
        Path,
        typer.Argument(help="Path to an evaluation dataset (.yaml, .yml, or .json)"),
    ],
    providers: Annotated[
        str | None,
        typer.Option("--providers", "-p", help="Comma-separated provider list"),
    ] = None,
    models: Annotated[
        str | None,
        typer.Option("--models", "-m", help="Comma-separated model IDs for multi-model council"),
    ] = None,
    timeout: Annotated[
        int | None,
        typer.Option("--timeout", help="Override per-provider timeout in seconds"),
    ] = None,
    max_retries: Annotated[
        int | None,
        typer.Option("--max-retries", help="Override synthesis retry count"),
    ] = None,
    runtime_profile: Annotated[
        RuntimeProfile,
        typer.Option(
            "--runtime-profile",
            help="High-level runtime budget override for eval runs: default or bounded",
        ),
    ] = RuntimeProfile.DEFAULT,
    reasoning_profile: Annotated[
        ReasoningProfile,
        typer.Option(
            "--reasoning-profile",
            help="High-level reasoning override for eval runs: default, off, or light",
        ),
    ] = ReasoningProfile.DEFAULT,
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write report to file"),
    ] = None,
    case_ids: Annotated[
        list[str] | None,
        typer.Option("--case", help="Restrict eval to one or more case IDs"),
    ] = None,
    max_cases: Annotated[
        int | None,
        typer.Option("--max-cases", help="Run only the first N selected cases"),
    ] = None,
    fail_fast: Annotated[
        bool,
        typer.Option("--fail-fast", help="Stop on the first failing case"),
    ] = False,
) -> None:
    """Run a dataset-driven evaluation and emit per-mode scorecards."""
    console = _get_console()

    # Apply output_format default from config (CLI flag takes precedence)
    if not output_json:
        config_defaults = _load_config_defaults()
        output_json = config_defaults.get("output_format") == "json"
    else:
        config_defaults = _load_config_defaults()

    if providers:
        provider_list = [p.strip() for p in providers.split(",") if p.strip()]
    else:
        provider_list = config_defaults.get("providers", ["openrouter"])

    try:
        dataset = load_eval_dataset(dataset_path)
        base_config = _build_eval_base_config(
            provider_list,
            models,
            config_defaults,
            timeout_override=timeout,
            max_retries_override=max_retries,
            runtime_profile=runtime_profile,
            reasoning_profile=reasoning_profile,
        )
        report = asyncio.run(
            run_eval_dataset(
                dataset,
                base_config=base_config,
                case_ids=case_ids,
                max_cases=max_cases,
                fail_fast=fail_fast,
            )
        )
    except Exception as e:
        if output_json:
            print(json.dumps({"error": str(e)}))
        else:
            console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    _emit_eval_report(report, output_json=output_json, output_file=output_file)
    if report.failed_cases or report.total_cases == 0 or report.execution_complete is False:
        raise typer.Exit(1)


@app.command("eval-compare")
def evaluate_compare(
    dataset_path: Annotated[
        Path,
        typer.Argument(help="Path to an evaluation dataset (.yaml, .yml, or .json)"),
    ],
    variants_path: Annotated[
        Path,
        typer.Argument(help="Path to a named variant file (.yaml, .yml, or .json)"),
    ],
    providers: Annotated[
        str | None,
        typer.Option("--providers", "-p", help="Base comma-separated provider list"),
    ] = None,
    models: Annotated[
        str | None,
        typer.Option("--models", "-m", help="Base comma-separated model IDs"),
    ] = None,
    timeout: Annotated[
        int | None,
        typer.Option("--timeout", help="Override per-provider timeout in seconds"),
    ] = None,
    max_retries: Annotated[
        int | None,
        typer.Option("--max-retries", help="Override synthesis retry count"),
    ] = None,
    runtime_profile: Annotated[
        RuntimeProfile,
        typer.Option(
            "--runtime-profile",
            help="High-level runtime budget override for compare runs: default or bounded",
        ),
    ] = RuntimeProfile.DEFAULT,
    reasoning_profile: Annotated[
        ReasoningProfile,
        typer.Option(
            "--reasoning-profile",
            help="High-level reasoning override for compare runs: default, off, or light",
        ),
    ] = ReasoningProfile.DEFAULT,
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write report to file"),
    ] = None,
    variant_names: Annotated[
        list[str] | None,
        typer.Option("--variant", help="Restrict compare to one or more named variants"),
    ] = None,
    case_ids: Annotated[
        list[str] | None,
        typer.Option("--case", help="Restrict eval to one or more case IDs"),
    ] = None,
    max_cases: Annotated[
        int | None,
        typer.Option("--max-cases", help="Run only the first N selected cases"),
    ] = None,
    fail_fast: Annotated[
        bool,
        typer.Option("--fail-fast", help="Stop on the first failing case"),
    ] = False,
) -> None:
    """Compare multiple named runtime variants on the same evaluation dataset."""
    console = _get_console()

    if not output_json:
        config_defaults = _load_config_defaults()
        output_json = config_defaults.get("output_format") == "json"
    else:
        config_defaults = _load_config_defaults()

    if providers:
        provider_list = [p.strip() for p in providers.split(",") if p.strip()]
    else:
        provider_list = config_defaults.get("providers", ["openrouter"])

    try:
        dataset = load_eval_dataset(dataset_path)
        variants = load_eval_variants(variants_path)
        base_config = _build_eval_base_config(
            provider_list,
            models,
            config_defaults,
            timeout_override=timeout,
            max_retries_override=max_retries,
            runtime_profile=runtime_profile,
            reasoning_profile=reasoning_profile,
        )
        report = asyncio.run(
            run_eval_comparison(
                dataset,
                variants,
                base_config=base_config,
                variant_names=variant_names,
                case_ids=case_ids,
                max_cases=max_cases,
                fail_fast=fail_fast,
            )
        )
    except Exception as e:
        if output_json:
            print(json.dumps({"error": str(e)}))
        else:
            console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    _emit_eval_comparison_report(report, output_json=output_json, output_file=output_file)
    if not report.ranking or any(item.report.failed_cases for item in report.variant_results):
        raise typer.Exit(1)


def _build_eval_base_config(
    provider_list: list[str],
    models: str | None,
    config_defaults: dict[str, Any],
    *,
    timeout_override: int | None = None,
    max_retries_override: int | None = None,
    runtime_profile: RuntimeProfile = RuntimeProfile.DEFAULT,
    reasoning_profile: ReasoningProfile = ReasoningProfile.DEFAULT,
) -> CouncilConfig:
    """Build the shared CouncilConfig used by eval commands."""

    from llm_council.protocol.types import CouncilConfig

    model_list = _parse_models(models, provider_list)
    effective_timeout = (
        timeout_override if timeout_override is not None else config_defaults.get("timeout", 120)
    )
    max_retries = (
        max_retries_override
        if max_retries_override is not None
        else config_defaults.get("max_retries", 3)
    )
    enable_degradation = config_defaults.get("enable_degradation", True)

    return CouncilConfig(
        providers=provider_list,
        models=model_list,
        timeout=effective_timeout,
        max_retries=max_retries,
        enable_artifact_store=True,
        enable_health_check=False,
        enable_graceful_degradation=enable_degradation,
        runtime_profile=runtime_profile,
        reasoning_profile=reasoning_profile,
        provider_configs=_load_provider_configs(),
    )


def _emit_eval_report(
    report: EvalReport,
    *,
    output_json: bool,
    output_file: Path | None,
) -> None:
    """Render an evaluation report to stdout and optionally to a file."""

    console = _get_console()
    payload = report.model_dump()

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        if output_json:
            output_file.write_text(json.dumps(payload, indent=2, default=str))
        else:
            output_file.write_text(json.dumps(payload, indent=2, default=str))

    if output_json:
        print(json.dumps(payload, indent=2, default=str))
        return

    summary = (
        f"Cases: {report.passed_cases}/{report.total_cases} passed\n"
        f"Criteria: {report.passed_criteria}/{report.total_criteria} passed\n"
        f"Duration: {report.duration_ms}ms"
    )
    if report.execution_complete is False:
        summary += f"\nCases evaluated: {report.total_cases}/{report.selected_cases} (incomplete)"
    title = f"[green]Eval: {report.dataset_name}[/green]"
    border_style = "green" if report.failed_cases == 0 else "yellow"
    console.print(Panel(summary, title=title, border_style=border_style))

    table = Table(title="Per-Mode Scorecards")
    table.add_column("Mode", style="cyan")
    table.add_column("Cases")
    table.add_column("Case Pass Rate")
    table.add_column("Criteria Pass Rate")
    table.add_column("Avg Duration")

    for item in report.mode_scorecards:
        table.add_row(
            item.mode_key,
            f"{item.passed_cases}/{item.total_cases}",
            f"{item.case_pass_rate:.0%}",
            f"{item.criteria_pass_rate:.0%}",
            f"{item.average_duration_ms}ms",
        )
    console.print(table)

    failing_cases = [case for case in report.case_results if not case.passed]
    if failing_cases:
        console.print("\n[bold]Failing Cases:[/bold]")
        for case in failing_cases:
            failures = [criterion for criterion in case.criteria if not criterion.passed]
            failure_summary = "; ".join(
                "{}: {}".format(
                    criterion.name,
                    criterion.message
                    or f"expected {criterion.expected!r}, got {criterion.actual!r}",
                )
                for criterion in failures
            )
            console.print(f"  - {case.case_id} ({case.mode_key}): {failure_summary}")


def _emit_eval_comparison_report(
    report: EvalComparisonReport,
    *,
    output_json: bool,
    output_file: Path | None,
) -> None:
    """Render a comparison report across named runtime variants."""

    console = _get_console()
    payload = report.model_dump()

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(payload, indent=2, default=str))

    if output_json:
        print(json.dumps(payload, indent=2, default=str))
        return

    summary = (
        f"Dataset: {report.dataset_name}\n"
        f"Variants: {len(report.variant_results)}\n"
        f"Best: {report.best_variant or '-'}"
    )
    console.print(
        Panel(
            summary,
            title="[green]Eval Comparison[/green]",
            border_style="green" if report.variant_results else "yellow",
        )
    )

    table = Table(title="Variant Ranking")
    table.add_column("Rank")
    table.add_column("Variant", style="cyan")
    table.add_column("Cases")
    table.add_column("Case Pass Rate")
    table.add_column("Criteria Pass Rate")
    table.add_column("Duration")
    table.add_column("Providers")

    results_by_name = {item.variant_name: item for item in report.variant_results}
    for index, variant_name in enumerate(report.ranking, start=1):
        item = results_by_name[variant_name]
        variant_report = item.report
        table.add_row(
            str(index),
            variant_name,
            f"{variant_report.passed_cases}/{variant_report.total_cases}",
            f"{variant_report.case_pass_rate:.0%}",
            f"{variant_report.criteria_pass_rate:.0%}",
            f"{variant_report.duration_ms}ms",
            ", ".join(item.providers),
        )
    console.print(table)
    if report.ineligible_variants:
        console.print("\n[bold]Unranked variants:[/bold]")
        for name, reason in report.ineligible_variants.items():
            console.print(f"  - {name}: {reason}")


@app.command()
def eval_import_pr(
    repo: Annotated[
        str,
        typer.Argument(help="GitHub repo slug, e.g. sherifkozman/eve"),
    ],
    pr_number: Annotated[
        int,
        typer.Argument(help="Pull request number to import"),
    ],
    output_root: Annotated[
        Path | None,
        typer.Option(
            "--output-root",
            help="Local-only output root. Defaults to .council-private/imports/github",
        ),
    ] = None,
    max_diff_lines: Annotated[
        int | None,
        typer.Option("--max-diff-lines", help="Optionally truncate imported patch to N lines"),
    ] = None,
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
) -> None:
    """Import a PR diff and Greptile review labels into local-only storage."""
    console = _get_console()

    try:
        imported = import_github_pr_review(
            repo,
            pr_number,
            output_root=output_root,
            max_diff_lines=max_diff_lines,
        )
    except Exception as e:
        if output_json:
            print(json.dumps({"error": str(e)}))
        else:
            console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    payload = imported.model_dump()
    if output_json:
        print(json.dumps(payload, indent=2, default=str))
        return

    console.print(
        Panel(
            "\n".join(
                [
                    f"Repo: {imported.repo}",
                    f"PR: {imported.pr_number}",
                    f"Title: {imported.title}",
                    f"Imported Greptile comments: {imported.imported_comment_count}",
                    f"Import root: {imported.import_root}",
                    f"Review input: {imported.review_input_path}",
                    f"Labels: {imported.greptile_labels_path}",
                ]
            ),
            title="[green]PR Import Complete[/green]",
            border_style="green",
        )
    )


@storage_app.command("status")
def storage_status(
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
) -> None:
    """Show active, default, and legacy council storage locations."""
    console = _get_console()
    paths = ArtifactStore.inspect_storage_paths()
    payload = {
        "active_artifact_dir": str(paths.active_artifact_dir),
        "active_db_path": str(paths.active_db_path),
        "default_artifact_dir": str(paths.default_artifact_dir),
        "default_db_path": str(paths.default_db_path),
        "legacy_artifact_dir": str(paths.legacy_artifact_dir),
        "legacy_db_path": str(paths.legacy_db_path),
        "using_legacy": paths.using_legacy,
        "legacy_exists": paths.legacy_artifact_dir.exists() or paths.legacy_db_path.exists(),
        "default_exists": paths.default_artifact_dir.exists() or paths.default_db_path.exists(),
    }

    if output_json:
        print(json.dumps(payload, indent=2))
        return

    table = Table(title="Council Storage")
    table.add_column("Setting")
    table.add_column("Value")
    table.add_row("Active artifacts", str(paths.active_artifact_dir))
    table.add_row("Active ledger", str(paths.active_db_path))
    table.add_row("Default neutral artifacts", str(paths.default_artifact_dir))
    table.add_row("Default neutral ledger", str(paths.default_db_path))
    table.add_row("Legacy artifacts", str(paths.legacy_artifact_dir))
    table.add_row("Legacy ledger", str(paths.legacy_db_path))
    table.add_row("Using legacy store", "yes" if paths.using_legacy else "no")
    console.print(table)
    if paths.using_legacy:
        console.print(
            "[yellow]Legacy ~/.claude council storage is active. "
            "Run `council storage migrate` to copy it into ~/.council.[/yellow]"
        )


@storage_app.command("migrate")
def storage_migrate(
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show what would be copied without changing files"),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite the neutral target if it already exists"),
    ] = False,
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
) -> None:
    """Copy legacy ~/.claude council storage into the neutral ~/.council home."""
    console = _get_console()

    try:
        result = ArtifactStore.migrate_legacy_storage(dry_run=dry_run, force=force)
    except Exception as e:
        if output_json:
            print(json.dumps({"error": str(e)}))
        else:
            console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    payload = {
        "source_artifact_dir": str(result.source_artifact_dir),
        "source_db_path": str(result.source_db_path),
        "target_artifact_dir": str(result.target_artifact_dir),
        "target_db_path": str(result.target_db_path),
        "dry_run": result.dry_run,
        "migrated": result.migrated,
        "copied_files": result.copied_files,
        "copied_db": result.copied_db,
        "message": result.message,
    }

    if output_json:
        print(json.dumps(payload, indent=2))
        return

    border_style = "green" if result.migrated else "yellow"
    console.print(
        Panel(
            "\n".join(
                [
                    result.message,
                    f"Source artifacts: {result.source_artifact_dir}",
                    f"Source ledger: {result.source_db_path}",
                    f"Target artifacts: {result.target_artifact_dir}",
                    f"Target ledger: {result.target_db_path}",
                    f"Artifact files copied: {result.copied_files}",
                    f"Ledger copied: {'yes' if result.copied_db else 'no'}",
                    "Source data was left untouched.",
                ]
            ),
            title="[green]Council Storage Migration[/green]"
            if result.migrated
            else "[yellow]Council Storage Migration[/yellow]",
            border_style=border_style,
        )
    )


@app.command()
def config(
    show: Annotated[
        bool,
        typer.Option("--show", help="Show current configuration"),
    ] = False,
    init: Annotated[
        bool,
        typer.Option("--init", help="Initialize default configuration"),
    ] = False,
    path: Annotated[
        bool,
        typer.Option("--path", help="Show config file path"),
    ] = False,
    validate: Annotated[
        bool,
        typer.Option("--validate", help="Validate configuration file"),
    ] = False,
    get_key: Annotated[
        str | None,
        typer.Option("--get", help="Get config value by key (dot notation)"),
    ] = None,
    set_key: Annotated[
        str | None,
        typer.Option("--set", help="Set config key (use with value argument)"),
    ] = None,
    set_value: Annotated[
        str | None,
        typer.Argument(help="Value to set (when using --set)"),
    ] = None,
    edit: Annotated[
        bool,
        typer.Option("--edit", help="Open config in $EDITOR"),
    ] = False,
) -> None:
    """Manage LLM Council configuration."""
    console = _get_console()
    config_file = _get_config_file()
    config_dir = config_file.parent

    # --path: Show config file path
    if path:
        print(str(config_file))
        return

    # --show: Show current configuration
    if show:
        if config_file.exists():
            console.print(config_file.read_text())
        else:
            console.print("[yellow]No configuration file found.[/yellow]")
            console.print(f"Run 'council config --init' to create one at {config_file}")
        return

    # --init: Initialize default configuration
    if init:
        config_dir.mkdir(parents=True, exist_ok=True)
        default_config = """\
# LLM Council Configuration

# Provider configurations (API keys, models, etc.)
providers:
  - name: openrouter
    api_key: ${OPENROUTER_API_KEY}
    default_model: anthropic/claude-opus-4-6

# Default settings for 'council run' command
defaults:
  # Providers to use when --providers flag is not specified
  providers:
    - openrouter
  timeout: 120
  max_retries: 3
  summary_tier: actions
"""
        config_file.write_text(default_config)
        console.print(f"[green]Created configuration at {config_file}[/green]")
        return

    # --validate: Validate configuration
    if validate:
        if not config_file.exists():
            console.print("[red]Error:[/red] No configuration file found")
            raise typer.Exit(1)

        try:
            config_data = yaml.safe_load(config_file.read_text())
            if not isinstance(config_data, dict):
                console.print("[red]Error:[/red] Configuration must be a YAML dictionary")
                raise typer.Exit(1)

            # Basic validation
            if "providers" in config_data and not isinstance(config_data["providers"], list):
                console.print("[red]Error:[/red] 'providers' must be a list")
                raise typer.Exit(1)

            if "defaults" in config_data and not isinstance(config_data["defaults"], dict):
                console.print("[red]Error:[/red] 'defaults' must be a dictionary")
                raise typer.Exit(1)

            console.print("[green]Configuration is valid.[/green]")
        except yaml.YAMLError as e:
            console.print(f"[red]Error:[/red] Invalid YAML: {e}")
            raise typer.Exit(1)
        return

    # --get: Get config value
    if get_key:
        if not config_file.exists():
            console.print("[red]Error:[/red] No configuration file found")
            raise typer.Exit(1)

        config_data = _load_config()
        value = _get_nested_value(config_data, get_key)
        if value is None:
            console.print(f"[yellow]Key not found:[/yellow] {get_key}")
            raise typer.Exit(1)

        if isinstance(value, (dict, list)):
            print(json.dumps(value, indent=2))
        else:
            print(value)
        return

    # --set: Set config value
    if set_key:
        if set_value is None:
            console.print("[red]Error:[/red] --set requires a value argument")
            console.print("Usage: council config --set KEY VALUE")
            raise typer.Exit(1)

        config_dir.mkdir(parents=True, exist_ok=True)
        config_data = _load_config()
        _set_nested_value(config_data, set_key, set_value)

        with open(config_file, "w") as f:
            yaml.safe_dump(config_data, f, default_flow_style=False, sort_keys=False)

        console.print(f"[green]Set {set_key} = {set_value}[/green]")
        return

    # --edit: Open in editor
    if edit:
        if not config_file.exists():
            console.print("[yellow]Config file doesn't exist. Creating default...[/yellow]")
            config_dir.mkdir(parents=True, exist_ok=True)
            default_cfg = (
                "# LLM Council Configuration\n\n"
                "defaults:\n  providers:\n"
                "    - openrouter\n  timeout: 120\n"
            )
            config_file.write_text(default_cfg)

        editor = os.environ.get("EDITOR", "vi")
        # Security: validate editor doesn't contain shell metacharacters
        # Allow paths like /usr/bin/vim but reject shell injection attempts
        shell_metacharacters = ";|&$`()<>!\n\r\t"
        if not editor or any(c in editor for c in shell_metacharacters):
            console.print("[red]Error:[/red] Invalid EDITOR environment variable")
            raise typer.Exit(1)
        try:
            subprocess.run([editor, str(config_file)], check=False)
        except FileNotFoundError:
            console.print(f"[red]Error:[/red] Editor '{editor}' not found")
            raise typer.Exit(1)
        return

    # No flags provided - show usage
    console.print("Usage: council config [OPTIONS]")
    console.print("\nOptions:")
    console.print("  --show      Show current configuration")
    console.print("  --init      Initialize default configuration")
    console.print("  --path      Show config file path")
    console.print("  --validate  Validate configuration file")
    console.print("  --get KEY   Get config value by key")
    console.print("  --set KEY VALUE  Set config value")
    console.print("  --edit      Open config in $EDITOR")


@app.command()
def version() -> None:
    """Show version information."""
    console = _get_console()
    console.print(f"LLM Council v{__version__}")


if __name__ == "__main__":
    app()
