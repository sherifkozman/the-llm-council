"""Windows support for the Claude CLI adapter: policy discovery, shim handling, base URL."""

from __future__ import annotations

import sys
import types

import pytest

from llm_council.providers.cli import claude_code
from llm_council.providers.cli.claude_code import ClaudeCodeCLIProvider


@pytest.fixture
def windows(monkeypatch, tmp_path):
    """Pretend to be Windows with an empty policy surface under tmp_path."""
    monkeypatch.setattr(sys, "platform", "win32")
    system = tmp_path / "ClaudeCode"
    monkeypatch.setattr(claude_code, "_windows_system_policy_dirs", lambda: [system])
    registry = {"present": False}
    fake = types.SimpleNamespace(
        HKEY_LOCAL_MACHINE=1,
        HKEY_CURRENT_USER=2,
        KEY_READ=1,
        KEY_WOW64_64KEY=2,
        KEY_WOW64_32KEY=4,
        CloseKey=lambda key: None,
    )

    def open_key(hive, path, reserved, access):
        if not registry["present"]:
            raise FileNotFoundError(path)
        return object()

    fake.OpenKey = open_key
    monkeypatch.setitem(sys.modules, "winreg", fake)
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    return types.SimpleNamespace(
        env={"USERPROFILE": str(home)}, system=system, home=home, registry=registry
    )


def test_clean_windows_passes(windows):
    ClaudeCodeCLIProvider._assert_unmanaged_environment(windows.env)


@pytest.mark.parametrize("name", ["managed-settings.json", "managed-mcp.json"])
def test_system_policy_file_rejected(windows, name):
    windows.system.mkdir()
    (windows.system / name).write_text("{}")
    with pytest.raises(RuntimeError, match="managed-policy configuration present"):
        ClaudeCodeCLIProvider._assert_unmanaged_environment(windows.env)


def test_user_config_policy_rejected(windows):
    (windows.home / ".claude" / "managed-settings.json").write_text("{}")
    with pytest.raises(RuntimeError, match="managed-policy configuration present"):
        ClaudeCodeCLIProvider._assert_unmanaged_environment(windows.env)


def test_registry_policy_rejected(windows):
    windows.registry["present"] = True
    with pytest.raises(RuntimeError, match="managed-policy configuration present"):
        ClaudeCodeCLIProvider._assert_unmanaged_environment(windows.env)


def test_registry_error_is_unverifiable(windows, monkeypatch):
    def boom(*args):
        raise PermissionError("denied")

    sys.modules["winreg"].OpenKey = boom
    with pytest.raises(RuntimeError, match="could not be verified"):
        ClaudeCodeCLIProvider._assert_unmanaged_environment(windows.env)


def test_unknown_platform_still_rejected(monkeypatch):
    monkeypatch.setattr(sys, "platform", "freebsd")
    with pytest.raises(RuntimeError, match="unverified on this platform"):
        ClaudeCodeCLIProvider._assert_unmanaged_environment({})


def test_batch_shim_maps_to_native_exe(tmp_path):
    exe = tmp_path / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    assert claude_code._windows_native_cli(str(tmp_path / "claude.cmd")) == str(exe)
    assert claude_code._windows_native_cli(str(exe)) == str(exe)


def test_batch_shim_without_exe_is_not_launched(tmp_path):
    assert claude_code._windows_native_cli(str(tmp_path / "claude.cmd")) is None


@pytest.mark.parametrize(
    "url",
    ["", "https://api.anthropic.com", "https://API.anthropic.com/", " https://api.anthropic.com "],
)
def test_official_base_url_is_subscription(url):
    assert ClaudeCodeCLIProvider._resolve_auth({"ANTHROPIC_BASE_URL": url}) == "subscription"


@pytest.mark.parametrize("url", ["https://gateway.example", "http://api.anthropic.com.evil.test"])
def test_other_base_url_is_gateway(url):
    with pytest.raises(ValueError, match="gateway"):
        ClaudeCodeCLIProvider._resolve_auth({"ANTHROPIC_BASE_URL": url})
