"""--tier expansion: per-provider models from config, mixable per provider."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from llm_council.cli.main import _resolve_tiers, app

CONFIG = {
    "tiers": {
        "complex": {"claude": "claude-opus-5-5", "antigravity-cli": "gemini-4-neon-high"},
        "general": {"claude": "claude-sonnet-5-5", "antigravity-cli": "gemini-4-hydrogen-medium"},
    }
}


def test_whole_tier():
    assert _resolve_tiers("complex", CONFIG) == (
        ["claude", "antigravity-cli"],
        ["claude-opus-5-5", "gemini-4-neon-high"],
    )


def test_mix_per_provider():
    assert _resolve_tiers("claude=complex,antigravity-cli=general", CONFIG) == (
        ["claude", "antigravity-cli"],
        ["claude-opus-5-5", "gemini-4-hydrogen-medium"],
    )


@pytest.mark.parametrize(
    ("spec", "config", "message"),
    [
        ("complex,general", CONFIG, "selected twice"),
        ("nope", CONFIG, "Unknown tier 'nope'"),
        ("codex=complex", CONFIG, "no model for provider 'codex'"),
        ("complex", {}, "'tiers:' section"),
        ("complex", {"tiers": {"complex": {"claude": ""}}}, "model ID strings"),
    ],
)
def test_rejections(spec, config, message):
    with pytest.raises(ValueError, match=message):
        _resolve_tiers(spec, config)


def test_cli_dry_run_uses_tier(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(
        "tiers:\n  complex:\n    claude: claude-opus-5-5\n    antigravity-cli: gemini-4-neon-high\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("llm_council.cli.main._get_config_file", lambda: config)
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["run", "drafter", "task", "--mode", "arch", "--tier", "complex", "--dry-run", "--json"],
    )
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert plan["providers"] == ["claude", "antigravity-cli"]
    assert plan["models"] == ["claude-opus-5-5", "gemini-4-neon-high"]
    clash = runner.invoke(app, ["run", "drafter", "task", "--tier", "complex", "-p", "claude"])
    assert clash.exit_code != 0
