"""Safety checks for the provider upgrade runner without installing packages."""

import importlib.util
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "provider-upgrade-matrix.py"
spec = importlib.util.spec_from_file_location("provider_upgrade_matrix", SCRIPT)
assert spec is not None and spec.loader is not None
matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matrix)


@pytest.mark.parametrize("resolution", ["latest", "lowest-direct"])
def test_matrix_environments_do_not_share_home_or_cache(monkeypatch, resolution):
    monkeypatch.setenv("COUNCIL_MATRIX_RESOLUTION", resolution)
    monkeypatch.setenv("MATRIX_TEST_SECRET", "do-not-pass")
    monkeypatch.setenv("UV_INDEX_URL", "https://invalid.example")
    monkeypatch.setenv("ProgramFiles(x86)", "system-program-files")
    seen_homes = set()
    seen_caches = set()
    seen_temps = set()
    lane_pythons = {}

    def fake_run(command, env):
        if command[:2] == ["uv", "venv"]:
            home = Path(env["HOME"])
            assert command[command.index("--python") + 1] == matrix.sys.executable
            lane_pythons[str(home)] = Path(command[2]) / (
                "Scripts/python.exe" if matrix.os.name == "nt" else "bin/python"
            )
            cache = Path(env["UV_CACHE_DIR"])
            assert home.is_dir()
            assert env["USERPROFILE"] == str(home)
            assert "APPDATA" in env and "LOCALAPPDATA" in env
            assert Path(env["APPDATA"]).is_dir()
            assert Path(env["LOCALAPPDATA"]).is_dir()
            assert home in Path(env["APPDATA"]).parents
            assert home in Path(env["LOCALAPPDATA"]).parents
            assert env["ProgramFiles(x86)"] == "system-program-files"
            assert "MATRIX_TEST_SECRET" not in env and "UV_INDEX_URL" not in env
            assert env.get("UV_NO_CONFIG") == "1"
            assert home not in seen_homes
            assert cache not in seen_caches
            assert "TMPDIR" in env
            temp = Path(env["TMPDIR"])
            assert temp.is_dir() and env["TMP"] == env["TEMP"] == str(temp)
            assert temp not in seen_temps
            seen_temps.add(temp)
            seen_homes.add(home)
            seen_caches.add(cache)
        if command[:2] == ["uv", "pip"]:
            assert command[command.index("--python") + 1] == str(lane_pythons[env["HOME"]])
            if command[2] == "install":
                assert ("--resolution" in command) == (resolution == "lowest-direct")
                if resolution == "lowest-direct":
                    assert command[command.index("--resolution") + 1] == "lowest-direct"
        report_arg = next((part for part in command if part.startswith("--junitxml=")), None)
        if report_arg:
            assert command[0] == str(lane_pythons[env["HOME"]])
            report = Path(report_arg.split("=", 1)[1])
            extra = report.name.removesuffix("-results.xml")
            root = ET.Element("testsuites")
            suite = ET.SubElement(root, "testsuite")
            for name in matrix.EXPECTED[extra]:
                ET.SubElement(
                    suite, "testcase", classname="tests.test_provider_sdk_wire", name=name
                )
            ET.SubElement(
                suite,
                "testcase",
                classname="tests.test_cli_contract",
                name="test_parser_error_remains_stderr_exit_two",
            )
            ET.ElementTree(root).write(report)
        return 0

    monkeypatch.setattr(matrix, "run", fake_run)
    assert matrix.main() == 0
    assert len(seen_homes) == len(matrix.EXTRAS)
    assert len(seen_caches) == len(matrix.EXTRAS)
    assert len(seen_temps) == len(matrix.EXTRAS)


def test_locked_lane_installs_exact_lock_and_runs_all_extra_wire_tests(monkeypatch):
    monkeypatch.setenv("COUNCIL_MATRIX_RESOLUTION", "locked")
    monkeypatch.setenv("MATRIX_TEST_SECRET", "do-not-pass")
    monkeypatch.setenv("UV_INDEX_URL", "https://invalid.example")
    calls = []

    def fake_run(command, env):
        calls.append((command, env.copy()))
        if command[:2] == ["uv", "sync"]:
            assert Path(env["APPDATA"]).is_dir() and Path(env["LOCALAPPDATA"]).is_dir()
            assert Path(env["TMPDIR"]).is_dir() and env["TMP"] == env["TEMP"] == env["TMPDIR"]
        report_arg = next((part for part in command if part.startswith("--junitxml=")), None)
        if report_arg:
            root = ET.Element("testsuites")
            suite = ET.SubElement(root, "testsuite")
            for name in matrix.EXPECTED["all"]:
                ET.SubElement(
                    suite, "testcase", classname="tests.test_provider_sdk_wire", name=name
                )
            ET.SubElement(
                suite,
                "testcase",
                classname="tests.test_cli_contract",
                name="test_parser_error_remains_stderr_exit_two",
            )
            ET.ElementTree(root).write(report_arg.split("=", 1)[1])
        return 0

    monkeypatch.setattr(matrix, "run", fake_run)
    assert matrix.main() == 0
    syncs = [(command, env) for command, env in calls if command[:2] == ["uv", "sync"]]
    assert len(syncs) == 1
    command, env = syncs[0]
    assert "MATRIX_TEST_SECRET" not in env and "UV_INDEX_URL" not in env
    assert env.get("UV_NO_CONFIG") == "1"
    assert "--locked" in command and "--all-extras" in command
    assert command[command.index("--python") + 1] == matrix.sys.executable
    project_env = Path(env["UV_PROJECT_ENVIRONMENT"])
    assert project_env.is_absolute() and project_env.name == "all"
    assert project_env.parent == Path(env["HOME"]).parent
    expected_python = project_env / (
        "Scripts/python.exe" if matrix.os.name == "nt" else "bin/python"
    )
    assert [call[:3] if call[:2] == ["uv", "pip"] else call[:2] for call, _ in calls] == [
        ["uv", "sync"],
        ["uv", "pip", "check"],
        ["uv", "pip", "list"],
        [str(expected_python), "-m"],
    ]
    for call, _ in calls:
        if call[:3] in (["uv", "pip", "check"], ["uv", "pip", "list"]):
            assert call[call.index("--python") + 1] == str(expected_python)
        if "--junitxml=" in " ".join(call):
            assert call[0] == str(expected_python)
    assert not any(command[:3] == ["uv", "pip", "install"] for command, _ in calls)


@pytest.mark.parametrize(
    ("scenario", "expected_failure"),
    [
        ("success", None),
        ("missing_report", "missing-test-report"),
        ("missing_wire", "missing-provider-wire-coverage"),
        ("skipped_wire", "missing-provider-wire-coverage"),
        ("failed_wire", "missing-provider-wire-coverage"),
        ("error_wire", "missing-provider-wire-coverage"),
        ("missing_parser", "missing-passing-cli-parser-test"),
        ("skipped_parser", "missing-passing-cli-parser-test"),
        ("failed_parser", "missing-passing-cli-parser-test"),
        ("error_parser", "missing-passing-cli-parser-test"),
        ("failed_install", "install"),
        ("failed_locked_sync", "locked-sync"),
    ],
)
def test_matrix_rejects_incomplete_or_failed_lanes(monkeypatch, scenario, expected_failure):
    monkeypatch.setenv(
        "COUNCIL_MATRIX_RESOLUTION", "locked" if scenario == "failed_locked_sync" else "latest"
    )
    monkeypatch.setattr(matrix, "EXTRAS", ("openai",))

    test_commands = []

    def fake_run(command, env):
        if (scenario == "failed_install" and command[:3] == ["uv", "pip", "install"]) or (
            scenario == "failed_locked_sync" and command[:2] == ["uv", "sync"]
        ):
            return 1
        report_arg = next((part for part in command if part.startswith("--junitxml=")), None)
        if report_arg:
            test_commands.append(command)
            if scenario == "missing_report":
                return 0
            root = ET.Element("testsuites")
            suite = ET.SubElement(root, "testsuite")
            wire_names = sorted(matrix.EXPECTED["openai"])
            assert "test_openrouter_serializes_basic_request" in wire_names
            assert "test_sdk_serializes_basic_request_and_parses_response[openai]" in wire_names
            for index, name in enumerate(wire_names):
                if index == 0 and scenario == "missing_wire":
                    continue
                case = ET.SubElement(
                    suite, "testcase", classname="tests.test_provider_sdk_wire", name=name
                )
                if index == 0 and scenario in {"skipped_wire", "failed_wire", "error_wire"}:
                    ET.SubElement(
                        case,
                        {
                            "skipped_wire": "skipped",
                            "failed_wire": "failure",
                            "error_wire": "error",
                        }[scenario],
                    )
            if scenario != "missing_parser":
                parser = ET.SubElement(
                    suite,
                    "testcase",
                    classname="tests.test_cli_contract",
                    name="test_parser_error_remains_stderr_exit_two",
                )
                if scenario in {"skipped_parser", "failed_parser", "error_parser"}:
                    ET.SubElement(
                        parser,
                        {
                            "skipped_parser": "skipped",
                            "failed_parser": "failure",
                            "error_parser": "error",
                        }[scenario],
                    )
            ET.ElementTree(root).write(report_arg.split("=", 1)[1])
        return 0

    monkeypatch.setattr(matrix, "run", fake_run)
    if expected_failure is None:
        assert matrix.main() == 0
    else:
        with pytest.raises(SystemExit, match=expected_failure):
            matrix.main()
    if scenario in {"failed_install", "failed_locked_sync"}:
        assert not test_commands
