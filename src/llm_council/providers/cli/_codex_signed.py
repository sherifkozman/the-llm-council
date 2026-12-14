"""Signed compatibility records, independently published for each login route."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

# Pinned by the release maintainer. No environment, config or network key override.
KEYS: tuple[bytes, ...] = (
    bytes.fromhex("15a78c2e873e697101725172d351ef17f9b049919b61ca01671a4ff479f655ad"),  # release
    bytes.fromhex("947a70d2421a146a2a9f2d01683f3fc4f60939f32e4c32d4f663093e5676ce34"),  # recovery
)


_gates: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakValueDictionary()


def revision_gate() -> asyncio.Lock:
    """Do not block a sibling coroutine that holds the SQLite lock through spawn."""
    return _gates.setdefault(asyncio.get_running_loop(), asyncio.Lock())


def signing_bytes(route: str, epoch: int, sequence: int, payload: bytes) -> bytes:
    """Bind exact bytes to an adapter contract and monotonically ordered key epoch."""
    if route not in ("shared", "legacy") or any(
        type(value) is not int or not 0 <= value < 2**63 for value in (epoch, sequence)
    ):
        raise ValueError("Invalid Codex compatibility record identity")
    return f"council-codex-v1/{route}/{epoch}/{sequence}\n".encode("ascii") + payload


@dataclass(frozen=True)
class VerifiedRecord:
    route: str
    epoch: int
    sequence: int
    payload: bytes
    state: Path

    @contextmanager
    def locked(self, *, accept: datetime | None = None, peek: bool = False) -> Iterator[None]:
        """Serialize accepting a revision with starting a previously verified process."""
        digest = hashlib.sha256(self.payload).hexdigest()
        fresh = False
        if accept is not None:
            try:
                self.state.touch(mode=0o600, exist_ok=False)
                fresh = True
            except FileExistsError:
                pass
        uri = self.state.resolve().as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, timeout=0.25)) as db, db:
            db.execute("BEGIN" if peek and accept is None else "BEGIN IMMEDIATE")
            if fresh:
                db.execute(
                    "CREATE TABLE feeds (route TEXT PRIMARY KEY, "
                    "epoch INTEGER, seq INTEGER, digest TEXT, seen REAL)"
                )
            row = db.execute(
                "SELECT epoch,seq,digest,seen FROM feeds WHERE route=?", (self.route,)
            ).fetchone()
            current = (self.epoch, self.sequence, digest)
            stamp = accept.timestamp() if accept else time.time()
            if row:
                if (
                    any(type(n) is not int or n < 0 for n in row[:2])
                    or not isinstance(row[2], str)
                    or len(row[2]) != 64
                    or any(c not in "0123456789abcdef" for c in row[2])
                    or not isinstance(row[3], float)
                    or not math.isfinite(row[3])
                    or row[3] <= 0
                ):
                    raise ValueError("Damaged Codex compatibility record state")
                if stamp + 60 < row[3]:
                    raise ValueError("Codex compatibility record clock moved backwards")
                if current[:2] < row[:2] or (current[:2] == row[:2] and current != row[:3]):
                    raise ValueError("Stale or conflicting Codex compatibility record")
                stamp = max(stamp, row[3])
            if accept is not None:
                db.execute(
                    "INSERT OR REPLACE INTO feeds VALUES (?,?,?,?,?)", (self.route, *current, stamp)
                )
            elif not row or row[:3] != current:
                raise ValueError("Codex compatibility record no longer current")
            yield

    def current(self) -> bool:
        try:
            with self.locked(peek=True):
                return True
        except (sqlite3.Error, OSError, ValueError):
            return False


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate Codex compatibility record field")
    return obj


def verify(data: bytes, route: str, now: datetime) -> VerifiedRecord:
    from llm_council.providers.cli.codex import _validated_compatibility_records

    try:
        if len(data) > 256 * 1024:
            raise ValueError
        envelope = json.loads(data, object_pairs_hook=_unique)
        if not isinstance(envelope, dict) or set(envelope) != {
            "epoch",
            "sequence",
            "payload",
            "signature",
        }:
            raise ValueError
        epoch, sequence = envelope["epoch"], envelope["sequence"]
        payload = envelope["payload"].encode("utf-8")
        message = signing_bytes(route, epoch, sequence, payload)
        Ed25519PublicKey.from_public_bytes(KEYS[epoch]).verify(
            bytes.fromhex(envelope["signature"]), message
        )
        validated = _validated_compatibility_records(payload, now)
        if (
            validated is None
            or json.loads(payload)["schema"] != 2
            or (
                route == "shared"
                and any(r["profile"] != "generation-v1" for r in validated.records)
            )
            or any((r["auth"] == "chatgpt") != (route == "shared") for r in validated.records)
        ):
            raise ValueError
    except (
        ValueError,
        InvalidSignature,
        IndexError,
        AttributeError,
        TypeError,
        RecursionError,
    ) as exc:
        raise ValueError("Invalid or expired signed Codex compatibility record") from exc
    root = Path.home() / ".council" / "compatibility"
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        verified = VerifiedRecord(route, epoch, sequence, payload, root / "revisions.sqlite3")
        with verified.locked(accept=now):
            pass
    except (sqlite3.Error, OSError, TypeError) as exc:
        raise ValueError("Codex compatibility record state inaccessible") from exc
    return verified
