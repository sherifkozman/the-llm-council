"""Check signed Codex updates in pull requests and exact served bytes at release."""

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import certifi

from llm_council.providers.cli._codex_record_worker import fetch_record
from llm_council.providers.cli._codex_signed import KEYS, verify


def complete_builds(payload: bytes, route: str) -> set[tuple[str, str, str, str]]:
    required = {
        (endpoint, effort, mode)
        for endpoint in (("chatgpt",) if route == "shared" else ("openai", "custom"))
        for effort in ("default", "high")
        for mode in ("text", "json_schema")
    }
    complete = set()
    for build in json.loads(payload)["records"]:
        contexts = {
            (ctx["endpoint"], ctx["reasoning"], ctx["output"])
            for ctx in build["contexts"]
            if ctx["model"] == "gpt-6.1-sol"
        }
        if required <= contexts:
            identity = json.dumps(
                {k: v for k, v in build.items() if k != "contexts"}, sort_keys=True
            )
            complete.add((build["os"], build["arch"], build["version"], identity))
    return complete


def main() -> None:
    if len(KEYS) != 2 or len(set(KEYS)) != 2 or any(len(k) != 32 for k in KEYS):
        raise SystemExit("Pin distinct active and recovery keys before release")
    base = os.getenv("PR_BASE_SHA")
    routes = {}
    for route in ("shared", "legacy"):
        path = Path(f"compatibility/codex-signed-{route}.json")
        prior = None
        if base:
            previous = subprocess.check_output(["git", "ls-tree", base, "--", str(path)])
            if not previous and not path.exists():
                continue
            if previous:
                old = subprocess.check_output(["git", "show", f"{base}:{path}"])
                if old == path.read_bytes():
                    continue
                prior = json.loads(old)
        document = path.read_bytes()
        record = verify(document, route, datetime.now(timezone.utc))
        if base:
            if prior and (record.epoch, record.sequence) <= (prior["epoch"], prior["sequence"]):
                raise SystemExit(f"Non-increasing {route} compatibility revision")
            # An emergency revocation may deliberately remove all builds.
            continue
        if document != fetch_record(certifi.where(), "signed-" + route):
            raise SystemExit(f"Served {route} feed differs from release evidence")
        routes[route] = complete_builds(record.payload, route)
    if not base:
        matched = routes["shared"] & routes["legacy"]
        mac = {v for os_name, arch, v, _ in matched if (os_name, arch) == ("darwin", "arm64")}
        linux = {v for os_name, arch, v, _ in matched if (os_name, arch) == ("linux", "x86_64")}
        if not mac & linux:
            raise SystemExit("No common Codex release with complete builds on both login routes")


if __name__ == "__main__":
    main()
