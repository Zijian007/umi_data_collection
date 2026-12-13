"""SQLite persistence for the local review workspace."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from insv_organizer.recordings.clock import aligned_seconds


SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path TEXT NOT NULL UNIQUE,
    source_name TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    modified_at REAL NOT NULL,
    mtime_ns INTEGER,
    ctime_ns INTEGER,
    dev INTEGER,
    inode INTEGER,
    source_sha256 TEXT,
    duration_seconds REAL,
    camera_serial TEXT,
    captured_at TEXT,
    suggestion_role TEXT,
    suggestion_reason TEXT,
    role TEXT,
    task_id TEXT,
    batch_id TEXT,
    mapping_epoch TEXT,
    take_id TEXT,
    arm TEXT,
    review_note TEXT,
    status TEXT NOT NULL DEFAULT 'unclassified',
    committed_path TEXT,
    commit_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_recordings_status ON recordings(status);
CREATE INDEX IF NOT EXISTS idx_recordings_task_batch ON recordings(task_id, batch_id);
"""


# 人工或自动编排写入的标注字段；status 由用途推导，也一并快照。
LABEL_FIELDS = ("role", "task_id", "batch_id", "mapping_epoch", "take_id",
                "arm", "review_note", "status")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _epoch_number(epoch: str | None) -> int:
    if epoch and epoch.startswith("epoch_") and epoch[6:].isdigit():
        return int(epoch[6:])
    return 0


def _same_dual_mapping(previous: dict[str, Any], record: dict[str, Any], tolerance: float,
                       offset: float | None) -> bool:
    """左右手几乎同时开始的两段建图属于同一轮；右手时间先换算到左手相机的时钟。"""
    if {previous.get("arm"), record.get("arm")} != {"left", "right"}:
        return False
    previous_at, record_at = aligned_seconds(previous, offset), aligned_seconds(record, offset)
    if previous_at is None or record_at is None:
        return False
    return abs(record_at - previous_at) <= tolerance


class RecordingStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as connection:
            connection.executescript(SCHEMA)
            existing = {
                row["name"] for row in connection.execute("PRAGMA table_info(recordings)").fetchall()
            }
            for col, col_type in (
                ("mtime_ns", "INTEGER"),
                ("ctime_ns", "INTEGER"),
                ("dev", "INTEGER"),
                ("inode", "INTEGER"),
                ("source_sha256", "TEXT"),
            ):
                if col not in existing:
                    connection.execute(f"ALTER TABLE recordings ADD COLUMN {col} {col_type}")

    def connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def upsert_recording(self, recording: dict[str, Any]) -> int:
        now = utc_now()
        fields = {
            "source_path": str(recording["source_path"]),
            "source_name": recording["source_name"],
            "size_bytes": int(recording["size_bytes"]),
            "modified_at": float(recording["modified_at"]),
            "mtime_ns": recording.get("mtime_ns"),
            "ctime_ns": recording.get("ctime_ns"),
            "dev": recording.get("dev"),
            "inode": recording.get("inode"),
            "source_sha256": recording.get("source_sha256"),
            "duration_seconds": recording.get("duration_seconds"),
            "camera_serial": recording.get("camera_serial"),
            "captured_at": recording.get("captured_at"),
            "arm": recording.get("arm"),
            "suggestion_role": recording.get("suggestion_role"),
            "suggestion_reason": recording.get("suggestion_reason"),
            "updated_at": now,
        }
        with self.connection() as connection:
            connection.execute(
                """INSERT INTO recordings
                (source_path, source_name, size_bytes, modified_at,
                 mtime_ns, ctime_ns, dev, inode, source_sha256,
                 duration_seconds, camera_serial, captured_at, arm, suggestion_role, suggestion_reason, created_at, updated_at)
                VALUES (:source_path, :source_name, :size_bytes, :modified_at,
                        :mtime_ns, :ctime_ns, :dev, :inode, :source_sha256,
                        :duration_seconds, :camera_serial, :captured_at, :arm, :suggestion_role, :suggestion_reason, :updated_at, :updated_at)
                ON CONFLICT(source_path) DO UPDATE SET
                    source_name=excluded.source_name,
                    size_bytes=excluded.size_bytes,
                    modified_at=excluded.modified_at,
                    mtime_ns=excluded.mtime_ns,
                    ctime_ns=excluded.ctime_ns,
                    dev=excluded.dev,
                    inode=excluded.inode,
                    source_sha256=excluded.source_sha256,
                    duration_seconds=excluded.duration_seconds,
                    camera_serial=excluded.camera_serial,
                    captured_at=excluded.captured_at,
                    arm=COALESCE(recordings.arm, excluded.arm),
                    suggestion_role=excluded.suggestion_role,
                    suggestion_reason=excluded.suggestion_reason,
                    status=CASE WHEN recordings.status = 'missing' THEN
                        CASE recordings.role WHEN 'ignore' THEN 'ignored'
                                             WHEN 'mapping' THEN 'reviewed'
                                             WHEN 'work' THEN 'reviewed'
                                             ELSE 'unclassified' END
                        ELSE recordings.status END,
                    updated_at=excluded.updated_at""",
                fields,
            )
            row = connection.execute(
                "SELECT id FROM recordings WHERE source_path = ?", (fields["source_path"],)
            ).fetchone()
        assert row is not None
        return int(row["id"])

    def mark_missing_sources(self, source_paths: set[str]) -> None:
        with self.connection() as connection:
            if source_paths:
                placeholders = ",".join("?" for _ in source_paths)
                connection.execute(
                    f"UPDATE recordings SET status='missing', updated_at=? WHERE source_path NOT IN ({placeholders}) AND status != 'committed'",
                    (utc_now(), *source_paths),
                )
            else:
                connection.execute(
                    "UPDATE recordings SET status='missing', updated_at=? WHERE status != 'committed'",
                    (utc_now(),),
                )

    def discard_source_record(self, source_path: Path, *, committed: bool) -> None:
        """Discard a stale scan row while leaving its source and archived files on disk."""
        with self.connection() as connection:
            connection.execute(
                "DELETE FROM recordings WHERE source_path=? AND (status='committed')=?",
                (str(source_path), committed),
            )

    def list_recordings(self, status: str | None = None, role: str | None = None) -> list[dict[str, Any]]:
        with self.connection() as connection:
            conditions, parameters = [], []
            if status and status != "all":
                conditions.append("status=?")
                parameters.append(status)
            if role and role != "all":
                conditions.append("role=?")
                parameters.append(role)
            where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
            rows = connection.execute(
                f"SELECT * FROM recordings{where} ORDER BY source_name", parameters
            ).fetchall()
        return [dict(row) for row in rows]

    def get_recording(self, recording_id: int) -> dict[str, Any] | None:
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM recordings WHERE id=?", (recording_id,)).fetchone()
        return dict(row) if row else None

    def update_recording(self, recording_id: int, updates: dict[str, Any]) -> dict[str, Any]:
        values = {key: value for key, value in updates.items() if key in LABEL_FIELDS}
        if not values:
            result = self.get_recording(recording_id)
            if result is None:
                raise KeyError(recording_id)
            return result
        if "role" in values and "status" not in values:
            values["status"] = "ignored" if values["role"] == "ignore" else (
                "reviewed" if values["role"] in {"mapping", "work"} else "unclassified"
            )
        if values.get("role") == "mapping":
            values["take_id"] = None
        elif values.get("role") == "work":
            values["mapping_epoch"] = None
        if values.get("mapping_epoch") == "":
            values["mapping_epoch"] = None
        values["updated_at"] = utc_now()
        assignments = ", ".join(f"{key}=:{key}" for key in values)
        with self.connection() as connection:
            cursor = connection.execute(
                f"UPDATE recordings SET {assignments} WHERE id=:recording_id",
                {**values, "recording_id": recording_id},
            )
            if cursor.rowcount != 1:
                raise KeyError(recording_id)
        result = self.get_recording(recording_id)
        assert result is not None
        return result

    def update_artifact(self, recording_id: int, **updates: Any) -> None:
        allowed = {"committed_path", "commit_id", "status"}
        values = {key: value for key, value in updates.items() if key in allowed}
        if not values:
            return
        values["updated_at"] = utc_now()
        assignments = ", ".join(f"{key}=:{key}" for key in values)
        with self.connection() as connection:
            connection.execute(
                f"UPDATE recordings SET {assignments} WHERE id=:recording_id",
                {**values, "recording_id": recording_id},
            )

    def update_recordings(self, recording_ids: list[int], updates: dict[str, Any]) -> list[dict[str, Any]]:
        return [self.update_recording(recording_id, updates) for recording_id in recording_ids]

    def infer_mapping_epochs(
        self,
        recording_ids: list[int] | None = None,
        pair_tolerance_seconds: float = 2.0,
        clock_offsets: dict[tuple[str, str], float] | None = None,
    ) -> dict[str, Any]:
        """Assign mapping epochs in recording-time order within each scene and batch.

        Opposite-arm mapping files captured within the tolerance window share one
        epoch (right-arm times are first shifted by ``clock_offsets`` because the
        two cameras' clocks are not aligned); other mapping files become successive epochs.  Committed mappings
        and, when ``recording_ids`` is given, unselected mappings keep their
        epochs. Numbering continues after the highest kept epoch. Records
        missing scene, batch, or capture time are reported as skipped.
        """
        selected = set(recording_ids or [])
        mappings = [record for record in self.list_recordings("all") if record.get("role") == "mapping"]

        def targeted(record: dict[str, Any]) -> bool:
            return record.get("status") != "committed" and (not selected or record["id"] in selected)

        skipped = [
            record["id"] for record in mappings
            if targeted(record) and (not record.get("task_id") or not record.get("batch_id") or not record.get("captured_at"))
        ]
        scopes: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for mapping in mappings:
            if mapping["id"] not in skipped and mapping.get("task_id") and mapping.get("batch_id"):
                scopes.setdefault((str(mapping["task_id"]), str(mapping["batch_id"])), []).append(mapping)

        updated: list[dict[str, Any]] = []
        scope_results: list[dict[str, Any]] = []
        tolerance = max(0.0, float(pair_tolerance_seconds))
        for (task_id, batch_id), scoped in sorted(scopes.items()):
            kept = [record for record in scoped if not targeted(record)]
            offset = (clock_offsets or {}).get((task_id, batch_id))
            targets = sorted((record for record in scoped if targeted(record)),
                             key=lambda record: (aligned_seconds(record, offset) or 0.0, record["source_name"]))
            if not targets:
                continue
            groups: list[list[dict[str, Any]]] = []
            for record in targets:
                if groups and _same_dual_mapping(groups[-1][-1], record, tolerance, offset):
                    groups[-1].append(record)
                else:
                    groups.append([record])
            next_number = max((_epoch_number(record.get("mapping_epoch")) for record in kept), default=0) + 1
            epoch_names: list[str] = []
            for offset, group in enumerate(groups):
                epoch = f"epoch_{next_number + offset:03d}"
                epoch_names.append(epoch)
                for record in group:
                    updated.append(self.update_recording(record["id"], {"mapping_epoch": epoch}))
            scope_results.append({
                "task_id": task_id,
                "batch_id": batch_id,
                "epochs": epoch_names,
                "recording_ids": [record["id"] for record in targets],
            })
        return {
            "scopes": scope_results,
            "epochs": sum(len(scope["epochs"]) for scope in scope_results),
            "updated": updated,
            "skipped": skipped,
        }

    def label_snapshot(self) -> dict[int, dict[str, Any]]:
        """未提交视频的全部标注字段；撤销时原样恢复。"""
        with self.connection() as connection:
            rows = connection.execute(
                f"SELECT id, {', '.join(LABEL_FIELDS)} FROM recordings WHERE status != 'committed'").fetchall()
        return {int(row["id"]): {field: row[field] for field in LABEL_FIELDS} for row in rows}

    def restore_labels(self, snapshot: dict[int, dict[str, Any]]) -> None:
        now = utc_now()
        assignments = ", ".join(f"{field}=:{field}" for field in LABEL_FIELDS)
        with self.connection() as connection:
            for recording_id, fields in snapshot.items():
                # 撤销期间已提交的视频不再回退，避免标注与磁盘上的归档不一致。
                connection.execute(
                    f"UPDATE recordings SET {assignments}, updated_at=:updated_at "
                    "WHERE id=:recording_id AND status != 'committed'",
                    {**fields, "updated_at": now, "recording_id": recording_id})

    def set_inferred_arm(self, recording_id: int, arm: str | None) -> None:
        """Apply the kit side (or clear stale side when not in kit) to an uncommitted recording; kit is the SSOT."""
        with self.connection() as connection:
            connection.execute(
                """UPDATE recordings SET arm=?, updated_at=?
                   WHERE id=? AND status != 'committed'""",
                (arm, utc_now(), recording_id),
            )

