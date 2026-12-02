"""Generation-only Claude Code adapter with runtime CLI capability checks.

Flags reduce inherited execution surfaces; they are not a filesystem/network
sandbox. Safe mode retains native context and managed enterprise policy.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any, ClassVar

from llm_council.providers.base import (
    DoctorResult,
    GenerateRequest,
    GenerateResponse,
    ProviderAdapter,
    ProviderCapabilities,
    classify_error,
    token_counts_present,
)
from llm_council.providers.cli._compatibility import (
    native_identity,
    selected_cli_path,
)
from llm_council.providers.cli._subprocess import terminate_process_tree

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "sonnet"
_CLEANUP_SECONDS = 1.0
_MAX_HELP_BYTES = 1024 * 1024

_ENV_ALLOWLIST = {
    "PATH",
    "HOME",
    "TERM",
    "LANG",
    "LC_ALL",
    "USER",
    "LOGNAME",
    "USERNAME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    # Windows: the native (Bun) binary refuses network use without it; dict(os.environ)
    # upper-cases keys there.
    "SYSTEMROOT",
    "SystemRoot",
    "CLAUDE_CONFIG_DIR",
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_USE_VERTEX",
    "ANTHROPIC_VERTEX_PROJECT_ID",
    "CLOUD_ML_REGION",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_PROJECT",
    "CLOUDSDK_CONFIG",
    "ANTHROPIC_VERTEX_BASE_URL",
}
_SECRET_KEYS = {"ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"}
_OFFICIAL_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
_WINDOWS_POLICY_REGISTRY_KEY = r"SOFTWARE\Policies\ClaudeCode"
_POLICY_NAMES = ("managed-settings.json", "managed-settings.d", "managed-mcp.json")


def _windows_system_policy_dirs() -> list[Path]:
    """Machine-wide policy directories. Docs: Program Files; ProgramData is legacy
    (unread since 2.1.75) but rejected too, as the CLI version is unknown here."""
    roots = [os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMW6432"), r"C:\Program Files"]
    data = [os.environ.get("PROGRAMDATA"), r"C:\ProgramData"]
    dirs = [Path(root) / "ClaudeCode" for root in (*roots, *data) if root]
    return list(dict.fromkeys(dirs))


def _windows_policy_registry_present() -> bool:
    import winreg

    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                key = winreg.OpenKey(hive, _WINDOWS_POLICY_REGISTRY_KEY, 0, winreg.KEY_READ | view)
            except FileNotFoundError:
                continue
            winreg.CloseKey(key)
            return True
    return False


def _windows_policy_present(environment: dict[str, str]) -> bool:
    explicit = environment.get("CLAUDE_CONFIG_DIR")
    home = environment.get("USERPROFILE") or Path.home()  # RuntimeError if undeterminable
    config = Path(explicit) if explicit else Path(home) / ".claude"
    if not config.is_absolute():
        raise RuntimeError("relative auth discovery root")
    paths = [config / name for name in (*_POLICY_NAMES, "remote-settings.json")]
    paths.extend(_windows_system_policy_dirs())
    for path in paths:
        try:
            path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        return True
    return _windows_policy_registry_present()


def _assert_unmanaged_windows(environment: dict[str, str]) -> None:
    """Presence of any Claude Code policy source is rejected; policy is never interpreted.

    Sources follow the public managed-settings docs (file locations and the
    HKLM/HKCU Software Policies ClaudeCode registry key). Unlike the POSIX branch they
    are not pinned to a native-binary audit. Remote server-managed policy stays unverified.
    """
    try:
        present = _windows_policy_present(environment)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            "Claude unsupported isolation: managed-policy state could not be verified"
        ) from exc
    if present:
        raise RuntimeError("Claude unsupported isolation: managed-policy configuration present")


def _windows_native_cli(path: str | None) -> str | None:
    """Return a launchable claude.exe. A .cmd/.bat shim would route arguments, including
    the system prompt, through cmd.exe parsing, so map the npm shim to its sibling exe."""
    if not path or not path.lower().endswith((".cmd", ".bat")):
        return path
    exe = (
        Path(path).parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    )
    # No exe beside the shim: treat as not found rather than launch it through cmd.exe.
    return str(exe) if exe.is_file() else None


@contextlib.contextmanager
def _scratch_directory() -> Iterator[str]:
    scratch = tempfile.mkdtemp(prefix="llm-council-claude-cwd-")
    try:
        yield scratch
    finally:
        original = sys.exc_info()[1]
        try:
            shutil.rmtree(scratch)
        except OSError as exc:
            logger.error("Claude cleanup incomplete: temporary directory remains at %s", scratch)
            if original is not None:
                raise original from exc
            raise RuntimeError("Claude cleanup incomplete: temporary directory remains") from exc


def _normalize_usage(raw_usage: Any) -> dict[str, int] | None:
    if not isinstance(raw_usage, dict):
        return None
    try:
        cache_read = int(raw_usage.get("cache_read_input_tokens", 0) or 0)
        cache_creation = int(raw_usage.get("cache_creation_input_tokens", 0) or 0)
        input_tokens = int(raw_usage.get("input_tokens", 0) or 0) + cache_read + cache_creation
        output_tokens = int(raw_usage.get("output_tokens", 0) or 0)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError("Claude Code invalid terminal usage") from exc
    result = {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if cache_read > 0:
        result["cache_read_tokens"] = cache_read
    if cache_creation > 0:
        result["cache_creation_tokens"] = cache_creation
    return result


async def _read_help_terminal(fd: int) -> bytes:
    """Drain help without unbounded disk or memory use; wait for every writer."""
    loop = asyncio.get_running_loop()
    output = bytearray()
    while True:
        try:
            chunk = os.read(fd, min(65536, _MAX_HELP_BYTES + 1 - len(output)))
        except BlockingIOError:
            ready = loop.create_future()

            def wake(future: asyncio.Future[None] = ready) -> None:
                if not future.done():
                    future.set_result(None)

            loop.add_reader(fd, wake)
            try:
                await ready
            finally:
                loop.remove_reader(fd)
            continue
        except OSError as exc:
            # A PTY master reports EIO after the last slave closes on Linux/macOS.
            if exc.errno == errno.EIO:
                break
            raise
        if not chunk:
            break
        output.extend(chunk)
        if len(output) > _MAX_HELP_BYTES:
            raise RuntimeError("Claude Code help output exceeds capture limit")
    return bytes(output)


class ClaudeCodeCLIProvider(ProviderAdapter):
    """Use stdin for one user message and the native system instruction channel."""

    name: ClassVar[str] = "claude"
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities(
        streaming=False,
        tool_use=False,
        structured_output=False,
        multimodal=False,
        max_tokens=32000,
    )

    def __init__(
        self,
        cli_path: str | None = None,
        default_model: str | None = None,
        timeout: int = 120,
    ) -> None:
        self._cli_path = selected_cli_path(cli_path, "claude")
        if sys.platform == "win32":
            self._cli_path = _windows_native_cli(self._cli_path)
        self._default_model = default_model or DEFAULT_MODEL
        self._timeout = timeout

    @staticmethod
    def _request_text(request: GenerateRequest) -> tuple[str, str]:
        systems: list[str] = []
        user: str | None = None
        # Nonempty messages win; an empty list falls back to prompt.
        if request.messages:
            for message in request.messages:
                if not isinstance(message.content, str) or message.name or message.model_extra:
                    raise ValueError("Claude unsupported non-text or attributed message")
                if message.role == "system" and user is None:
                    systems.append(message.content)
                elif message.role == "user" and user is None:
                    user = message.content
                else:
                    raise ValueError(
                        "Claude supports only leading system instructions and one user message"
                    )
        else:
            user = request.prompt
        if user is None or not user.strip():
            raise ValueError("Claude requires non-empty user input")
        return "\n\n".join(systems), user

    @staticmethod
    def _prompt_text(request: GenerateRequest) -> str:
        return ClaudeCodeCLIProvider._request_text(request)[1]

    def _reasoning_effort(self, request: GenerateRequest) -> str | None:
        reasoning = request.reasoning
        if reasoning is None:
            return None
        if (
            not reasoning.enabled
            or reasoning.effort not in ("high", "low")
            or reasoning.budget_tokens is not None
            or reasoning.thinking_level is not None
            or (request.model or self._default_model) != "claude-opus-5"
        ):
            raise ValueError(
                "Claude unsupported reasoning control: only high/low effort on claude-opus-5 "
                "is native-proved; thinking off is unsupported"
            )
        return reasoning.effort

    @staticmethod
    def _resolve_auth(environment: dict[str, str]) -> str:
        for key in ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_FOUNDRY"):
            if environment.get(key, "").lower() not in ("", "0", "false"):
                raise ValueError(f"Claude unsupported backend selector: {key}")
        vertex = environment.get("CLAUDE_CODE_USE_VERTEX", "")
        if vertex not in ("", "0", "false", "1"):
            raise ValueError("Claude unsupported backend selector value for CLAUDE_CODE_USE_VERTEX")
        if vertex == "1":
            return "vertex"
        if environment.get("ANTHROPIC_AUTH_TOKEN") or environment.get("ANTHROPIC_CUSTOM_HEADERS"):
            raise ValueError("Claude unsupported gateway auth source")
        has_api_key = bool(environment.get("ANTHROPIC_API_KEY"))
        token = bool(environment.get("CLAUDE_CODE_OAUTH_TOKEN"))
        if has_api_key and token:
            raise ValueError("Claude contradictory API key and OAuth auth sources")
        if has_api_key:
            return "api_key"
        if token:
            return "oauth_token"
        base_url = environment.get("ANTHROPIC_BASE_URL", "").strip().rstrip("/").lower()
        # The official endpoint is what an unset variable already means; some hosts
        # (the Claude desktop app) export it explicitly. Any other value is a gateway.
        if base_url and base_url != _OFFICIAL_ANTHROPIC_BASE_URL:
            raise ValueError("Claude unsupported subscription gateway auth source")
        return "subscription"

    @staticmethod
    def _assert_unmanaged_environment(environment: dict[str, str]) -> None:
        # Presence is enough to reject: never interpret, disable, or shadow policy.
        # Source paths are pinned by the 2.1.288 native implementation. Remote
        # server-only policy and changes after this snapshot remain unverified.
        if sys.platform == "win32":
            _assert_unmanaged_windows(environment)
            return
        if sys.platform not in ("darwin", "linux"):
            raise RuntimeError(
                "Claude unsupported isolation: managed-policy discovery unverified on this platform"
            )
        import pwd

        try:
            account = pwd.getpwuid(os.getuid())
            home = Path(environment.get("HOME") or account.pw_dir)
            config = Path(environment.get("CLAUDE_CONFIG_DIR") or home / ".claude")
            if not home.is_absolute() or not config.is_absolute():
                raise RuntimeError("Claude unsupported isolation: relative auth discovery root")
            paths = [
                config / name
                for name in (
                    "managed-settings.json",
                    "managed-settings.d",
                    "managed-mcp.json",
                    "remote-settings.json",
                )
            ]
            if sys.platform == "darwin":
                paths.extend(
                    [
                        Path("/Library/Application Support/ClaudeCode"),
                        Path("/Library/Managed Preferences/com.anthropic.claudecode.plist"),
                        Path(
                            f"/Library/Managed Preferences/{account.pw_name}/com.anthropic.claudecode.plist"
                        ),
                    ]
                )
            else:
                paths.append(Path("/etc/claude-code"))
            for path in paths:
                try:
                    path.lstat()
                except FileNotFoundError:
                    continue
                raise RuntimeError(
                    "Claude unsupported isolation: managed-policy configuration present"
                )
        except (OSError, KeyError) as exc:
            raise RuntimeError(
                "Claude unsupported isolation: managed-policy state could not be verified"
            ) from exc

    def _get_minimal_env(self, environment: dict[str, str] | None = None) -> dict[str, str]:
        source = os.environ if environment is None else environment
        return {
            key: value
            for key, value in source.items()
            if key in _ENV_ALLOWLIST or re.fullmatch(r"VERTEX_REGION_CLAUDE_[A-Z0-9_]+", key)
        }

    def _isolated_env(
        self, source: str, environment: dict[str, str], scratch: str
    ) -> dict[str, str]:
        env = self._get_minimal_env(environment)
        if source == "vertex":
            # Explicit backend intent wins over unrelated direct-provider keys.
            for key in (*_SECRET_KEYS, "ANTHROPIC_BASE_URL"):
                env.pop(key, None)
        else:
            for key in list(env):
                if key.startswith(("VERTEX_REGION_", "ANTHROPIC_VERTEX_")) or key in {
                    "CLAUDE_CODE_USE_VERTEX",
                    "GOOGLE_APPLICATION_CREDENTIALS",
                    "GOOGLE_CLOUD_PROJECT",
                    "CLOUD_ML_REGION",
                    "CLOUDSDK_CONFIG",
                }:
                    env.pop(key, None)
        if source in ("api_key", "oauth_token"):
            env["HOME"] = scratch
        if source != "subscription":
            env["CLAUDE_CONFIG_DIR"] = scratch
        # Subscription keeps HOME/config-root and USER: a different config root
        # selects a different native keychain service, even with the same USER.
        env.update(
            {
                "TMPDIR": scratch,
                "TEMP": scratch,
                "TMP": scratch,
                "DISABLE_AUTOUPDATER": "1",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            }
        )
        return env

    def _command_options(
        self, request: GenerateRequest, *, auth_source: str | None = None
    ) -> dict[str, str | None]:
        system, _ = self._request_text(request)
        effort = self._reasoning_effort(request)
        source = auth_source or self._resolve_auth(dict(os.environ))
        options: dict[str, str | None] = {
            "-p": None,
            "--output-format": "json",
            "--model": request.model or self._default_model,
            "--setting-sources": "",
            "--tools": "",
            "--strict-mcp-config": None,
            "--mcp-config": '{"mcpServers":{}}',
            "--disable-slash-commands": None,
            "--settings": '{"disableAllHooks":true,"autoMemoryEnabled":false}',
            "--no-chrome": None,
            "--no-session-persistence": None,
            "--permission-mode": "dontAsk",
            "--permission-prompts": "none",
            "--bare" if source in ("api_key", "vertex") else "--safe-mode": None,
        }
        if system:
            options["--system-prompt"] = system
        if effort:
            options["--effort"] = effort
        return options

    def _build_command(
        self, request: GenerateRequest, *, auth_source: str | None = None
    ) -> list[str]:
        if not self._cli_path:
            raise RuntimeError("Claude Code CLI not found")
        return [
            self._cli_path,
            *[
                arg
                for flag, value in self._command_options(request, auth_source=auth_source).items()
                for arg in ([flag] if value is None else [flag, value])
            ],
        ]

    def _request_timeout(self, request: GenerateRequest) -> float:
        return (
            float(request.timeout_seconds) if request.timeout_seconds is not None else self._timeout
        )

    @staticmethod
    def _remaining(deadline: float) -> float:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise RuntimeError("Claude Code timed out within the request deadline")
        return remaining

    async def _run_cli(
        self,
        cmd: list[str],
        *,
        env: dict[str, str],
        cwd: str,
        deadline: float,
        input_bytes: bytes | None = None,
        capture_help: bool = False,
    ) -> tuple[int | None, bytes, bytes]:
        self._remaining(deadline)
        proc = None
        reader = None
        feeder = None
        completion: asyncio.Future[Any] | None = None
        help_reader = None
        terminal_master = terminal_slave = None
        # Windows has no pty/add_reader on the proactor loop: read help from a plain pipe.
        if capture_help and sys.platform != "win32":
            try:
                try:
                    terminal_master, terminal_slave = os.openpty()
                except (AttributeError, OSError):
                    terminal_master, terminal_slave = os.pipe()
                os.set_blocking(terminal_master, False)
            except (AttributeError, OSError) as exc:
                if terminal_master is not None:
                    os.close(terminal_master)
                if terminal_slave is not None:
                    os.close(terminal_slave)
                raise RuntimeError("Claude Code bounded help capture unavailable") from exc
        cancellation: asyncio.CancelledError | None = None
        spawn = asyncio.create_task(
            asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=terminal_slave if terminal_slave is not None else asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=cwd,
                start_new_session=os.name != "nt",
            )
        )
        try:
            spawn_done, _ = await asyncio.wait({spawn}, timeout=self._remaining(deadline))
            if spawn not in spawn_done:
                raise asyncio.TimeoutError
            proc = spawn.result()
            if terminal_slave is not None:
                os.close(terminal_slave)
                terminal_slave = None
            remaining = self._remaining(deadline)
            owned_proc = proc

            async def communicate_before_deadline() -> tuple[bytes, bytes]:
                self._remaining(deadline)
                return await owned_proc.communicate()

            async def feed_stdin_before_deadline() -> None:
                stdin = owned_proc.stdin
                if stdin is None:
                    raise RuntimeError("Claude Code stdin pipe unavailable")
                try:
                    if input_bytes is not None:
                        # No await between the deadline guard and the actual write.
                        self._remaining(deadline)
                        stdin.write(input_bytes)
                        await stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    stdin.close()

            reader = asyncio.create_task(communicate_before_deadline())
            feeder = asyncio.create_task(feed_stdin_before_deadline())
            if terminal_master is not None:
                help_reader = asyncio.create_task(_read_help_terminal(terminal_master))
                completion = asyncio.gather(reader, feeder, help_reader)
            else:
                completion = asyncio.gather(reader, feeder)
            completion_done, _ = await asyncio.wait({completion}, timeout=remaining)
            if completion not in completion_done:
                raise asyncio.TimeoutError
            results = completion.result()
            stdout, stderr = results[0]
            if help_reader is not None:
                captured = help_reader.result()
                stdout = captured if stdout is None else stdout
            if capture_help and len(stdout) > _MAX_HELP_BYTES:
                raise RuntimeError("Claude Code help output exceeds capture limit")
            return proc.returncode, stdout, stderr
        except asyncio.TimeoutError as exc:
            raise RuntimeError("Claude Code timed out within the request deadline") from exc
        except asyncio.CancelledError as exc:
            cancellation = exc
            raise
        finally:

            async def cleanup() -> None:
                nonlocal proc
                try:
                    if proc is None:
                        try:
                            proc = await asyncio.wait_for(asyncio.shield(spawn), _CLEANUP_SECONDS)
                        except asyncio.TimeoutError as exc:
                            spawn.cancel()
                            _, pending_spawn = await asyncio.wait({spawn}, timeout=_CLEANUP_SECONDS)
                            if pending_spawn:
                                raise RuntimeError(
                                    "Claude cleanup incomplete: spawn did not settle"
                                ) from exc
                            if spawn.cancelled():
                                raise RuntimeError(
                                    "Claude cleanup incomplete: spawn ownership unknown"
                                ) from exc
                            proc = spawn.result()
                    # Successful leaders can leave live descendants.
                    await terminate_process_tree(proc, grace_seconds=_CLEANUP_SECONDS)
                except (asyncio.TimeoutError, TimeoutError) as exc:
                    raise RuntimeError("Claude cleanup incomplete: process did not settle") from exc
                finally:
                    communication_tasks: set[asyncio.Future[Any]] = {
                        task for task in (reader, feeder, help_reader) if task is not None
                    }
                    if communication_tasks:
                        for task in communication_tasks:
                            if not task.done():
                                task.cancel()
                        if completion is not None:
                            communication_tasks.add(completion)
                        done, pending_readers = await asyncio.wait(
                            communication_tasks, timeout=_CLEANUP_SECONDS
                        )
                        for task in done:
                            if not task.cancelled():
                                task.exception()
                        if pending_readers:
                            raise RuntimeError(
                                "Claude cleanup incomplete: communication did not settle"
                            )

            # Repeated outer cancellation cannot abandon the finite cleanup owner.
            try:
                cleanup_task = asyncio.create_task(cleanup())
                while not cleanup_task.done():
                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError as exc:
                        if cancellation is None:
                            cancellation = exc
                    except Exception:
                        break
                if cancellation is not None:
                    error = None if cleanup_task.cancelled() else cleanup_task.exception()
                    if error:
                        logger.error("Claude cleanup incomplete during cancellation")
                        raise cancellation from error
                    raise cancellation
                cleanup_task.result()
            finally:
                for fd in (terminal_slave, terminal_master):
                    if fd is not None:
                        os.close(fd)

    @staticmethod
    def _redact(text: str, env: dict[str, str]) -> str:
        for key in _SECRET_KEYS:
            secret = env.get(key)
            if secret:
                text = text.replace(secret, "[REDACTED]")
                text = text.replace(json.dumps(secret)[1:-1], "[REDACTED]")
        return re.sub(
            r"(?i)((?:authorization|api[_-]?key|access[_-]?token|refresh[_-]?token)[\"']?\s*[:=]\s*[\"']?(?:bearer\s+)?)[^\s\"',;}]+",
            r"\1[REDACTED]",
            text,
        )

    def _failure(
        self, reason: str, stdout: str, stderr: str, code: int | None, env: dict[str, str]
    ) -> RuntimeError:
        details = self._redact(f"stderr: {stderr}\nstdout: {stdout}", env)
        category = classify_error(details, code if code is not None else -1)
        return RuntimeError(f"Claude Code {reason} ({category.value}, exit {code}): {details}")

    async def _check_cli_capabilities(
        self,
        *,
        env: dict[str, str],
        cwd: str,
        deadline: float,
        options: dict[str, str | None],
        identity: dict[str, str | None] | None = None,
    ) -> str:
        if not self._cli_path:
            raise RuntimeError("Claude Code CLI not found")
        code, stdout, stderr = await self._run_cli(
            [self._cli_path, "--version"],
            env=env,
            cwd=cwd,
            deadline=deadline,
        )
        version = self._redact(stdout.decode("utf-8", errors="replace").strip(), env)
        if identity is not None:
            identity["cli_version"] = version
        if code != 0 or not version:
            raise self._failure(
                f"version probe failed at {self._cli_path!r}",
                version,
                stderr.decode("utf-8", errors="replace"),
                code,
                env,
            )
        # Some builds exit successfully before flushing piped help. Prefer a
        # bounded terminal stream; use a bounded pipe if terminals are unavailable.
        code, stdout, stderr = await self._run_cli(
            [self._cli_path, "--help"], env=env, cwd=cwd, deadline=deadline, capture_help=True
        )
        if code != 0:
            raise self._failure(
                f"help probe failed at {self._cli_path!r} ({version})",
                "",
                stderr.decode("utf-8", errors="replace"),
                code,
                env,
            )
        # Read option definitions, not mentions in wrapped prose or examples.
        # Help advertises syntax only; terminal validation still gates results.
        help_text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", stdout.decode("utf-8", errors="replace"))
        section = re.search(r"(?m)^Options:[ \t]*\r?\n", help_text)
        help_text = help_text[section.end() :] if section else ""
        help_text = re.split(r"(?m)^[A-Za-z][^\n]*:[ \t]*$", help_text, maxsplit=1)[0]
        rows = list(
            re.finditer(
                r"(?m)^[ \t]{0,8}((?:--[\w-]+|-[A-Za-z])"
                r"(?:,[ \t]*(?:--[\w-]+|-[A-Za-z]))*)(?=[ \t]|$)",
                help_text,
            )
        )
        advertised = {}
        for index, row in enumerate(rows):
            end = rows[index + 1].start() if index + 1 < len(rows) else len(help_text)
            for flag in re.findall(r"--[\w-]+|-[A-Za-z]", row.group(1)):
                advertised[flag] = help_text[row.end() : end]
        missing = sorted(options.keys() - advertised.keys())
        if missing:
            raise RuntimeError(
                f"Claude Code missing required CLI capabilities at {self._cli_path!r} "
                f"({version}): {', '.join(missing)}. Install a Claude CLI exposing these "
                "controls; Council will not remove isolation flags to continue."
            )
        for flag, value in options.items():
            argument = re.match(r"[ \t]+(<[^>\n]+>|\[[^]\n]+\])", advertised[flag])
            if (value is not None and argument is None) or (
                value is None and argument is not None and argument.group(1).startswith("<")
            ):
                raise RuntimeError(
                    f"Claude Code unsupported argument shape for {flag} at {self._cli_path!r} "
                    f"({version}); required invocation is not advertised"
                )
        for flag in ("--output-format", "--permission-mode", "--permission-prompts", "--effort"):
            if flag not in options:
                continue
            choices = re.search(r"\(choices:\s*([^)]*)\)", advertised[flag])
            if choices is None and flag in ("--permission-mode", "--permission-prompts"):
                raise RuntimeError(
                    f"Claude Code missing advertised CLI values for {flag} at "
                    f"{self._cli_path!r} ({version}); required value cannot be verified"
                )
            if choices and options[flag] not in [
                value.strip().strip("\"'") for value in choices.group(1).split(",")
            ]:
                raise RuntimeError(
                    f"Claude Code unsupported CLI value for {flag} at {self._cli_path!r} "
                    f"({version}); required value is not advertised"
                )
        return version

    def _parse_response(
        self, code: int | None, stdout: bytes, stderr: bytes, env: dict[str, str]
    ) -> GenerateResponse:
        stdout_text = stdout.decode("utf-8", errors="replace")
        stderr_text = stderr.decode("utf-8", errors="replace")

        def fail(reason: str) -> RuntimeError:
            return self._failure(reason, stdout_text, stderr_text, code, env)

        def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate JSON field")
                result[key] = value
            return result

        def reject_constant(_value: str) -> None:
            raise ValueError("Non-JSON numeric constant")

        try:
            data = json.loads(
                stdout.decode("utf-8"),
                object_pairs_hook=unique_object,
                parse_constant=reject_constant,
            )
        except (ValueError, UnicodeError) as exc:
            raise fail("invalid or truncated terminal JSON") from exc
        events = [data] if isinstance(data, dict) else data
        if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
            raise fail("unsupported terminal JSON envelope")
        terminals = [event for event in events if event.get("type") == "result"]
        if len(terminals) != 1:
            raise fail("requires exactly one terminal result")
        result = terminals[0]
        if events[-1] is not result:
            raise fail("unexpected event after terminal result")
        if code != 0 or result.get("is_error") is not False or result.get("subtype") != "success":
            raise fail("terminal result failed")
        if "num_turns" in result and (
            type(result["num_turns"]) is not int or result["num_turns"] != 1
        ):
            raise fail(
                "unsupported multi-turn result: num_turns must be integer 1; "
                "possible omitted continuation"
            )
        text = result.get("result")
        if not isinstance(text, str) or not text.strip():
            raise fail("empty or invalid final result")
        return GenerateResponse(
            text=text,
            content=text,
            usage=_normalize_usage(result.get("usage")),
            usage_verified=isinstance(result.get("usage"), dict)
            and token_counts_present(
                *(
                    result["usage"].get(key)
                    for key in (
                        "input_tokens",
                        "output_tokens",
                        "cache_read_input_tokens",
                        "cache_creation_input_tokens",
                    )
                )
            ),
            raw={
                "stdout": self._redact(stdout_text, env),
                "stderr": self._redact(stderr_text, env),
            },
        )

    async def generate(
        self, request: GenerateRequest
    ) -> GenerateResponse | AsyncIterator[GenerateResponse]:
        identity = native_identity(self._cli_path)
        try:
            response = await self._generate(request, identity)
        except BaseException as exc:
            exc.__dict__["native_identity"] = dict(identity)
            raise
        response.raw = {**(response.raw or {}), "native_identity": dict(identity)}
        return response

    async def _generate(
        self, request: GenerateRequest, identity: dict[str, str | None]
    ) -> GenerateResponse:
        deadline = asyncio.get_running_loop().time() + self._request_timeout(request)
        if request.stream:
            raise NotImplementedError("Streaming not supported for CLI providers")
        prompt = self._prompt_text(request).encode("utf-8")
        environment = dict(os.environ)
        source = self._resolve_auth(environment)
        cmd = self._build_command(request, auth_source=source)
        self._assert_unmanaged_environment(environment)
        with _scratch_directory() as scratch:
            cwd = str(Path(scratch) / "work")
            Path(cwd).mkdir()
            env = self._isolated_env(source, environment, scratch)
            version = await self._check_cli_capabilities(
                env=env,
                cwd=cwd,
                deadline=deadline,
                identity=identity,
                options=self._command_options(request, auth_source=source),
            )
            self._assert_unmanaged_environment(environment)
            self._assert_unmanaged_environment(env)
            code, stdout, stderr = await self._run_cli(
                cmd,
                env=env,
                cwd=cwd,
                deadline=deadline,
                input_bytes=prompt,
            )
            try:
                response = self._parse_response(code, stdout, stderr, env)
            except RuntimeError as exc:
                raise RuntimeError(f"{self._cli_path!r} ({version}): {exc}") from exc
            effort = self._reasoning_effort(request)
            raw = response.raw if isinstance(response.raw, dict) else {}
            raw.update(
                {
                    "auth_source": source,
                    "cli_version": version,
                    "cli_path": self._cli_path,
                    "cli_compatibility": "required_flags_advertised",
                    "reasoning": {
                        "status": "native" if effort else "uncontrolled",
                        "effort": effort,
                    },
                }
            )
            response.raw = raw
            return response

    async def supports(self, capability: str) -> bool:
        return self.supports_capability(capability)

    async def doctor(self) -> DoctorResult:
        deadline = asyncio.get_running_loop().time() + 5
        try:
            environment = dict(os.environ)
            source = self._resolve_auth(environment)
            self._assert_unmanaged_environment(environment)
            with _scratch_directory() as scratch:
                env = self._isolated_env(source, environment, scratch)
                version = await self._check_cli_capabilities(
                    env=env,
                    cwd=scratch,
                    deadline=deadline,
                    options=self._command_options(
                        GenerateRequest(prompt="probe"), auth_source=source
                    ),
                )
            return DoctorResult(
                ok=True,
                message=f"Claude Code {version}; authentication not verified",
                details={
                    "auth_source": source,
                    "authentication": "not_verified",
                    "generation": "not_verified",
                    "cli_compatibility": "required_flags_advertised",
                    "cli_version": version,
                    "cli_path": self._cli_path,
                },
            )
        except Exception as exc:
            return DoctorResult(
                ok=False,
                message=f"Claude CLI check failed: {self._redact(str(exc), dict(os.environ))}",
            )


def _register() -> None:
    from llm_council.providers.registry import get_registry

    with contextlib.suppress(ValueError):
        get_registry().register_provider("claude", ClaudeCodeCLIProvider)


_register()
