"""Tests for artifact storage and summarization."""

import os
from pathlib import Path

import pytest

from llm_council.protocol.types import SummaryTier
from llm_council.storage import (
    TIER_TOKEN_LIMITS,
    ArtifactStore,
    ArtifactType,
    ProcessingState,
    Summarizer,
    summarize_for_context,
)


class TestArtifactStore:
    """Tests for ArtifactStore."""

    def test_default_paths_use_council_home(self, tmp_path, monkeypatch):
        """Fresh installs should default to ~/.council, not ~/.claude."""
        monkeypatch.setattr("llm_council.storage.artifacts.Path.home", lambda: tmp_path)

        store = ArtifactStore()

        assert store.artifact_dir == tmp_path / ".council" / "artifacts"
        assert store.db_path == tmp_path / ".council" / "ledger.db"

    def test_default_paths_fall_back_to_legacy_claude_store(self, tmp_path, monkeypatch):
        """Existing ~/.claude ledger data should keep working during migration."""
        monkeypatch.setattr("llm_council.storage.artifacts.Path.home", lambda: tmp_path)
        legacy_dir = tmp_path / ".claude"
        (legacy_dir / "council-artifacts").mkdir(parents=True)
        (legacy_dir / "council-ledger.db").write_text("", encoding="utf-8")

        store = ArtifactStore()

        assert store.artifact_dir == legacy_dir / "council-artifacts"
        assert store.db_path == legacy_dir / "council-ledger.db"

    def test_default_paths_honor_council_home_env(self, tmp_path, monkeypatch):
        """COUNCIL_HOME should override the neutral storage root."""
        monkeypatch.setenv("COUNCIL_HOME", str(tmp_path / "custom-council-home"))

        store = ArtifactStore()

        assert store.artifact_dir == tmp_path / "custom-council-home" / "artifacts"
        assert store.db_path == tmp_path / "custom-council-home" / "ledger.db"

    def test_migrate_legacy_storage_dry_run(self, tmp_path, monkeypatch):
        """Dry-run migration should report work without changing files."""
        monkeypatch.setattr("llm_council.storage.artifacts.Path.home", lambda: tmp_path)
        legacy_store = ArtifactStore(
            artifact_dir=tmp_path / ".claude" / "council-artifacts",
            db_path=tmp_path / ".claude" / "council-ledger.db",
        )
        run = legacy_store.create_run(subagent="test", task="legacy")
        legacy_store.store_artifact(run.run_id, "legacy content", ArtifactType.DRAFT)

        result = ArtifactStore.migrate_legacy_storage(dry_run=True)

        assert result.dry_run is True
        assert result.migrated is False
        assert result.copied_files == 1
        assert result.copied_db is True
        assert not (tmp_path / ".council").exists()

    def test_migrate_legacy_storage_copies_to_neutral_home(self, tmp_path, monkeypatch):
        """Explicit migration should copy legacy storage into ~/.council."""
        monkeypatch.setattr("llm_council.storage.artifacts.Path.home", lambda: tmp_path)
        legacy_store = ArtifactStore(
            artifact_dir=tmp_path / ".claude" / "council-artifacts",
            db_path=tmp_path / ".claude" / "council-ledger.db",
        )
        run = legacy_store.create_run(subagent="test", task="legacy")
        legacy_artifact = legacy_store.store_artifact(
            run.run_id, "legacy content", ArtifactType.DRAFT
        )

        result = ArtifactStore.migrate_legacy_storage()

        assert result.migrated is True
        assert result.copied_files == 1
        assert result.copied_db is True
        assert (tmp_path / ".council" / "ledger.db").exists()
        assert (tmp_path / ".council" / "artifacts").exists()
        migrated_store = ArtifactStore()
        assert migrated_store.artifact_dir == tmp_path / ".council" / "artifacts"
        migrated_content = migrated_store.get_artifact_content(legacy_artifact.artifact_id)
        assert migrated_content == "legacy content"

    def test_migrate_legacy_storage_refuses_existing_target_without_force(
        self, tmp_path, monkeypatch
    ):
        """Migration should not merge into an existing neutral store implicitly."""
        monkeypatch.setattr("llm_council.storage.artifacts.Path.home", lambda: tmp_path)
        legacy_store = ArtifactStore(
            artifact_dir=tmp_path / ".claude" / "council-artifacts",
            db_path=tmp_path / ".claude" / "council-ledger.db",
        )
        run = legacy_store.create_run(subagent="test", task="legacy")
        legacy_store.store_artifact(run.run_id, "legacy content", ArtifactType.DRAFT)
        neutral_store = ArtifactStore(
            artifact_dir=tmp_path / ".council" / "artifacts",
            db_path=tmp_path / ".council" / "ledger.db",
        )
        neutral_run = neutral_store.create_run(subagent="test", task="neutral")
        neutral_store.store_artifact(neutral_run.run_id, "neutral content", ArtifactType.DRAFT)

        with pytest.raises(RuntimeError, match="Refusing to merge automatically"):
            ArtifactStore.migrate_legacy_storage()

    def test_create_run(self, tmp_path):
        """Test creating a run."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )
        run = store.create_run(subagent="implementer", task="Test task")

        assert run.run_id is not None
        assert run.subagent == "implementer"
        assert run.status == "running"

    def test_store_artifact(self, tmp_path):
        """Test storing an artifact."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )
        run = store.create_run(subagent="test", task="test")

        content = "This is test content for the artifact."
        artifact = store.store_artifact(
            run_id=run.run_id,
            content=content,
            artifact_type=ArtifactType.DRAFT,
        )

        assert artifact.artifact_id is not None
        assert artifact.byte_size == len(content.encode())
        assert artifact.token_estimate == len(content) // 4
        assert Path(artifact.file_path).exists()

    def test_artifact_deduplication(self, tmp_path):
        """Test that identical content is deduplicated."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )
        run = store.create_run(subagent="test", task="test")

        content = "Duplicate content"
        artifact1 = store.store_artifact(run.run_id, content, ArtifactType.DRAFT)
        artifact2 = store.store_artifact(run.run_id, content, ArtifactType.DRAFT)

        # Same content should return same artifact
        assert artifact1.artifact_id == artifact2.artifact_id

    def test_get_artifact_content(self, tmp_path):
        """Test retrieving artifact content."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )
        run = store.create_run(subagent="test", task="test")

        content = "Content to retrieve"
        artifact = store.store_artifact(run.run_id, content, ArtifactType.DRAFT)

        retrieved = store.get_artifact_content(artifact.artifact_id)
        assert retrieved == content

    def test_update_artifact_summary(self, tmp_path):
        """Test updating artifact summary."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )
        run = store.create_run(subagent="test", task="test")

        artifact = store.store_artifact(run.run_id, "content", ArtifactType.DRAFT)
        store.update_artifact_summary(artifact.artifact_id, "Summary text")

        artifacts = store.get_run_artifacts(run.run_id)
        assert len(artifacts) == 1
        assert artifacts[0].summary == "Summary text"
        assert artifacts[0].processing_state == ProcessingState.SUMMARIZED.value

    def test_create_capsule(self, tmp_path):
        """Test creating a result capsule."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )
        run = store.create_run(subagent="test", task="test")
        store.store_artifact(run.run_id, "content", ArtifactType.DRAFT)

        capsule = store.create_capsule(
            run_id=run.run_id,
            status="success",
            summary="Test summary",
            key_findings=["Finding 1", "Finding 2"],
            next_actions=["Action 1"],
        )

        assert capsule.run_id == run.run_id
        assert capsule.status == "success"
        assert len(capsule.key_findings) == 2
        assert capsule.token_estimate > 0

    def test_rehydrate(self, tmp_path):
        """Test rehydrating artifact content."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )
        run = store.create_run(subagent="test", task="test")

        content = "A" * 1000
        artifact = store.store_artifact(run.run_id, content, ArtifactType.DRAFT)

        # Full content
        full = store.rehydrate(artifact.artifact_id, max_chars=2000)
        assert full == content

        # Truncated content
        truncated = store.rehydrate(artifact.artifact_id, max_chars=100)
        assert len(truncated) > 100  # Includes truncation message
        assert "truncated" in truncated

    def test_path_traversal_protection(self, tmp_path):
        """Test that path traversal is prevented."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )

        # Try to escape artifact directory
        with pytest.raises(ValueError, match="escapes artifact directory"):
            store._ensure_path_containment(tmp_path / "artifacts" / ".." / "secret.txt")

    def test_disabled_store(self):
        """Test that disabled store operations are no-ops."""
        store = ArtifactStore(enabled=False)
        run = store.create_run(subagent="test", task="test")

        # Should return artifact but not persist
        artifact = store.store_artifact(run.run_id, "content", ArtifactType.DRAFT)
        assert artifact.artifact_id is not None
        assert artifact.file_path == ""

        # Should return empty list
        artifacts = store.get_run_artifacts(run.run_id)
        assert artifacts == []

    @pytest.mark.skipif(os.name != "posix", reason="POSIX process liveness")
    def test_cleanup_stale_runs(self, tmp_path):
        """An expired lease with no owner marks the run interrupted."""
        import sqlite3
        from datetime import datetime, timedelta, timezone

        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )

        # Create a run and manually backdate it
        run = store.create_run(subagent="test", task="test")
        old_time = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()

        with sqlite3.connect(store.db_path) as conn:
            conn.execute(
                "UPDATE run_owners SET heartbeat = ?, pid = 2147483646 WHERE run_id = ?",
                (old_time, run.run_id),
            )
            conn.commit()

        # Cleanup with 1 hour threshold
        cleaned = store.cleanup_stale_runs(age_hours=1.0)
        assert cleaned == 1

        # Verify status changed
        with sqlite3.connect(store.db_path) as conn:
            cursor = conn.execute("SELECT status FROM runs WHERE run_id = ?", (run.run_id,))
            status = cursor.fetchone()[0]
        assert status == "interrupted"

    def test_cleanup_stale_runs_ignores_completed(self, tmp_path):
        """Test that completed runs are not affected by cleanup."""
        import sqlite3
        from datetime import datetime, timedelta, timezone

        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )

        # Create a run and complete it
        run = store.create_run(subagent="test", task="test")
        store.complete_run(run.run_id, status="completed")

        # Backdate it
        old_time = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        with sqlite3.connect(store.db_path) as conn:
            conn.execute(
                "UPDATE runs SET created_at = ? WHERE run_id = ?",
                (old_time, run.run_id),
            )
            conn.commit()

        # Cleanup should not affect completed runs
        cleaned = store.cleanup_stale_runs(age_hours=1.0)
        assert cleaned == 0

        # Verify status unchanged
        with sqlite3.connect(store.db_path) as conn:
            cursor = conn.execute("SELECT status FROM runs WHERE run_id = ?", (run.run_id,))
            status = cursor.fetchone()[0]
        assert status == "completed"

    def test_cleanup_stale_runs_respects_threshold(self, tmp_path):
        """Test that runs younger than threshold are not cleaned up."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )

        # Create a fresh run
        run = store.create_run(subagent="test", task="test")

        # Cleanup with 1 hour threshold - run is fresh
        cleaned = store.cleanup_stale_runs(age_hours=1.0)
        assert cleaned == 0

        # Verify status unchanged
        import sqlite3

        with sqlite3.connect(store.db_path) as conn:
            cursor = conn.execute("SELECT status FROM runs WHERE run_id = ?", (run.run_id,))
            status = cursor.fetchone()[0]
        assert status == "running"


class TestSummarizer:
    """Tests for Summarizer."""

    def test_should_summarize(self, tmp_path):
        """Test summarization threshold detection."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )
        summarizer = Summarizer(artifact_store=store, threshold_tokens=100)

        # Below threshold
        short_content = "Short content"
        assert not summarizer.should_summarize(short_content)

        # Above threshold
        long_content = "A" * 1000  # 250 tokens
        assert summarizer.should_summarize(long_content)

    def test_summarize_small_content(self, tmp_path):
        """Test that small content is not summarized."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )
        summarizer = Summarizer(artifact_store=store)

        content = "Small content"
        result = summarizer.summarize(content, SummaryTier.ACTIONS, store_full=False)

        assert result.summary == content
        assert result.tokens_saved == 0
        assert not result.truncated

    def test_summarize_large_content(self, tmp_path):
        """Test that large content is summarized."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )
        summarizer = Summarizer(artifact_store=store, threshold_tokens=50)

        content = "This is a large piece of content.\n" * 100
        run = store.create_run(subagent="test", task="test")

        result = summarizer.summarize(
            content,
            SummaryTier.GIST,
            run_id=run.run_id,
            store_full=True,
        )

        assert result.tokens_saved > 0
        assert result.artifact_ref is not None
        assert len(result.summary) <= TIER_TOKEN_LIMITS[SummaryTier.GIST] * 4

    def test_summarize_drafts(self, tmp_path):
        """Test summarizing multiple drafts."""
        store = ArtifactStore(
            artifact_dir=tmp_path / "artifacts",
            db_path=tmp_path / "ledger.db",
        )
        # Use a very low threshold so content will be summarized
        summarizer = Summarizer(artifact_store=store, threshold_tokens=10)
        run = store.create_run(subagent="test", task="test")

        # Make content large enough to exceed threshold
        drafts = {
            "provider1": "Draft content line 1\n" * 100,  # ~500 tokens
            "provider2": "Draft content line 2\n" * 100,  # ~500 tokens
        }

        results = summarizer.summarize_drafts(drafts, SummaryTier.GIST, run_id=run.run_id)

        assert len(results) == 2
        assert "provider1" in results
        assert "provider2" in results

        # Verify summarization happened for large content
        for _provider, result in results.items():
            assert result.original_tokens > 0
            # With GIST tier and large content, should have tokens saved
            if result.original_tokens > TIER_TOKEN_LIMITS[SummaryTier.GIST]:
                assert result.tokens_saved > 0


class TestSummarizeForContext:
    """Tests for the convenience function."""

    def test_summarize_for_context_small(self):
        """Test that small content passes through."""
        content = "Small content"
        result = summarize_for_context(content, threshold_tokens=100)
        assert result == content

    def test_summarize_for_context_large(self):
        """Test that large content is summarized."""
        content = "Large content line\n" * 1000
        result = summarize_for_context(content, SummaryTier.GIST, threshold_tokens=50)
        assert len(result) < len(content)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process liveness")
def test_lease_recovery_respects_live_owners_and_history(tmp_path):
    import sqlite3

    store = ArtifactStore(artifact_dir=tmp_path / "a", db_path=tmp_path / "l.db")
    ids = [store.create_run("test", "fixture").run_id for _ in range(4)]
    old = "2000-01-01T00:00:00+00:00"
    with sqlite3.connect(store.db_path) as db:
        db.execute("UPDATE runs SET created_at=?", (old,))
        db.execute("UPDATE run_owners SET heartbeat=?", (old,))
        db.execute("DELETE FROM run_owners WHERE run_id=?", (ids[0],))
        db.execute("UPDATE run_owners SET pid=2147483646 WHERE run_id=?", (ids[2],))
    store.heartbeat(ids[3])
    store.create_run("test", "next")
    assert store.complete_run(ids[2]) is False
    with sqlite3.connect(store.db_path) as db:
        rows = dict(db.execute("SELECT run_id,status FROM runs"))
        assert [rows[i] for i in ids] == ["running", "running", "interrupted", "running"]
        assert (
            db.execute("SELECT heartbeat FROM run_owners WHERE run_id=?", (ids[3],)).fetchone()[0]
            != old
        )
