"""Offline release qualification with disposable signing keys."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest


def test_signed_record_monotonic_and_route_bound(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from llm_council.providers.cli import _codex_signed as signed

    signer = Ed25519PrivateKey.generate()
    backup = Ed25519PrivateKey.generate()
    monkeypatch.setattr(
        signed, "KEYS", tuple(key.public_key().public_bytes_raw() for key in (signer, backup))
    )
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    raw = json.dumps(
        {
            "schema": 2,
            "issued_at": "2026-11-30T00:00:00Z",
            "expires_at": "2026-12-02T00:00:00Z",
            "records": [],
        }
    ).encode()
    monkeypatch.setattr(signed.time, "time", lambda: now.timestamp())
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)

    def issue(seq, payload=raw, epoch=0):
        body = signed.signing_bytes("shared", epoch, seq, payload)
        return json.dumps(
            {
                "epoch": epoch,
                "sequence": seq,
                "signature": (backup if epoch else signer).sign(body).hex(),
                "payload": payload.decode(),
            }
        ).encode()

    first = signed.verify(issue(1), "shared", now)
    with first.locked(), pytest.raises(ValueError, match="inaccessible"):
        signed.verify(issue(2), "shared", now)
    assert first.payload == raw and first.current()
    assert signed.verify(issue(1), "shared", now).current()
    for bad in (raw, issue(1).replace(b"2026-12-02", b"2026-12-03"), issue(1, raw + b" "), b"{}"):
        with pytest.raises(ValueError):
            signed.verify(bad, "shared", now)
    with pytest.raises(ValueError):
        signed.verify(issue(2), "legacy", now)
    assert signed.verify(issue(2), "shared", now).current()
    assert not first.current()
    with pytest.raises(ValueError):
        signed.verify(issue(1), "shared", now)
    from datetime import timedelta

    for delta in (-86401, -61, 86400):
        with pytest.raises(ValueError):
            signed.verify(issue(3), "shared", now + timedelta(seconds=delta))
    assert signed.verify(issue(1, epoch=1), "shared", now).current()
    with pytest.raises(ValueError):
        signed.verify(issue(2**63 - 1), "shared", now)


def test_corrupt_or_reset_revision_does_not_authorize(tmp_path):
    import sqlite3

    from llm_council.providers.cli import _codex_signed as signed

    state = tmp_path / "state"
    record = signed.VerifiedRecord("shared", 0, 1, b"payload", state)
    now = datetime.now(timezone.utc)
    with record.locked(accept=now):
        pass
    with sqlite3.connect(state) as db:
        db.execute("UPDATE feeds SET seq=-1")
    with pytest.raises(ValueError), record.locked(accept=now):
        pass
    state.write_bytes(b"")
    assert not record.current()
    with pytest.raises(sqlite3.Error), record.locked(accept=now):
        pass


async def test_concurrent_signed_launch_waits_without_blocking_loop(tmp_path):
    import asyncio

    from llm_council.providers.cli import _codex_signed as signed

    r = signed.VerifiedRecord("shared", 0, 1, b"sample", tmp_path / "state")
    with r.locked(accept=datetime.now(timezone.utc)):
        pass

    async def contender():
        async with signed.revision_gate():
            with r.locked():
                return True

    async with signed.revision_gate():
        with r.locked():
            pending = asyncio.create_task(contender())
            await asyncio.sleep(0.01)
            assert not pending.done()
            assert r.current()
    assert await pending
