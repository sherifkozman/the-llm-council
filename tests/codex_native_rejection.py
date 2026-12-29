"""Negative-case evidence for the 0.180.0 synthetic CLI probe only."""

import asyncio
import json
from unittest.mock import patch

from llm_council.providers.cli import codex


async def require_rejection(generate, tool, expected_text):
    # On a live pipe the adapter can terminate the process before the loopback
    # server sees the CLI's refusal. Capture the bounded synthetic stream first.
    # Replay it verbatim through the production reader, which must reject it.
    read_events = codex._read_codex_stdout
    rejected = False

    async def replay(stream, state):
        nonlocal rejected
        data = bytearray()
        while chunk := await stream.read(65536):
            data.extend(chunk)
            assert len(data) <= codex._MAX_PROBE_OUTPUT_BYTES
        events = asyncio.StreamReader()
        events.feed_data(data)
        events.feed_eof()
        try:
            await read_events(events, state)
        except RuntimeError as exc:
            assert str(exc) == "Codex CLI unexpected generation item"
            assert state.saw_turn_started and not state.error_message and not state.agent_message
            marker = json.loads(state.stdout_parts[-1])
            assert marker["type"] == "item.completed"
            item = marker["item"]
            assert isinstance(item["id"], str) and item["id"]
            assert item == {"id": item["id"], "type": "tool_call", "tool": tool}
            # Check the rest of the transcript independently. A second attempt,
            # an unknown event or a missing terminal event must fail qualification.
            tail = codex._LiveCodexState(saw_turn_started=True)
            for line in data.decode().split("\n")[len(state.stdout_parts) :]:
                codex._ingest_codex_stdout_line(line, tail)
                assert not tail.protocol_error and not tail.error_message
            assert tail.saw_turn_completed and tail.agent_message == expected_text
            rejected = True
            raise

    with patch.object(codex, "_read_codex_stdout", replay):
        try:
            await generate()
        except RuntimeError as exc:
            assert rejected and str(exc) == "Codex CLI unexpected generation item"
        else:
            raise AssertionError("Council accepted a tool attempt")
