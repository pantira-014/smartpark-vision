import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "smartpark.db"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SmartParkDatabase:
    """SQLite persistence layer for tracked motorcycles and helmet compliance."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create database tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS motorcycles (
                    vehicle_id TEXT PRIMARY KEY,
                    tracker_id INTEGER,
                    origin_type TEXT NOT NULL CHECK (origin_type IN ('parked', 'entering')),
                    status TEXT NOT NULL CHECK (status IN ('parked', 'moving', 'exited')),
                    helmet_status TEXT NOT NULL CHECK (helmet_status IN ('helmet', 'no_helmet', 'no_rider', 'unknown')),
                    has_helmet INTEGER CHECK (has_helmet IN (0, 1) OR has_helmet IS NULL),
                    helmet_confidence REAL NOT NULL DEFAULT 0.0,
                    motorcycle_confidence REAL NOT NULL DEFAULT 0.0,
                    bbox TEXT,
                    first_seen_frame INTEGER NOT NULL,
                    last_seen_frame INTEGER NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    helmet_votes_with INTEGER NOT NULL DEFAULT 0,
                    helmet_votes_without INTEGER NOT NULL DEFAULT 0,
                    snapshot_path TEXT
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detection_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vehicle_id TEXT NOT NULL,
                    frame_number INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    helmet_status TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    bbox TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (vehicle_id) REFERENCES motorcycles(vehicle_id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_motorcycles_helmet_status ON motorcycles(helmet_status);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_detection_logs_vehicle ON detection_logs(vehicle_id, frame_number);"
            )

    def reset(self) -> None:
        """Clear all motorcycle and detection log rows for a fresh detection session."""
        with self._connect() as conn:
            conn.execute("DELETE FROM detection_logs;")
            conn.execute("DELETE FROM motorcycles;")

    @staticmethod
    def _serialize_bbox(bbox: Optional[Sequence[int | float]]) -> Optional[str]:
        if bbox is None:
            return None
        return json.dumps([int(round(v)) for v in bbox])

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        item = dict(row)
        if item.get("bbox"):
            item["bbox"] = json.loads(item["bbox"])
        if item["has_helmet"] is not None:
            item["has_helmet"] = bool(item["has_helmet"])
        return item

    def upsert_motorcycle(
        self,
        vehicle_id: str,
        origin_type: str,
        status: str,
        helmet_status: str,
        has_helmet: Optional[bool],
        helmet_confidence: float,
        motorcycle_confidence: float,
        bbox: Optional[Sequence[int | float]],
        first_seen_frame: int,
        last_seen_frame: int,
        tracker_id: Optional[int] = None,
        helmet_votes_with: int = 0,
        helmet_votes_without: int = 0,
        snapshot_path: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> None:
        """Insert or update a tracked motorcycle record by formatted vehicle_id (e.g. '000')."""
        self.bulk_upsert_motorcycles(
            [
                {
                    "vehicle_id": vehicle_id,
                    "tracker_id": tracker_id,
                    "origin_type": origin_type,
                    "status": status,
                    "helmet_status": helmet_status,
                    "has_helmet": has_helmet,
                    "helmet_confidence": helmet_confidence,
                    "motorcycle_confidence": motorcycle_confidence,
                    "bbox": bbox,
                    "first_seen_frame": first_seen_frame,
                    "last_seen_frame": last_seen_frame,
                    "helmet_votes_with": helmet_votes_with,
                    "helmet_votes_without": helmet_votes_without,
                    "snapshot_path": snapshot_path,
                    "timestamp": timestamp,
                }
            ]
        )

    def bulk_upsert_motorcycles(self, records: Iterable[Dict[str, Any]]) -> None:
        """Batch insert or update motorcycle records in a single transaction."""
        now_iso = _utc_now_iso()
        rows = []
        for rec in records:
            has_helmet_val = rec.get("has_helmet")
            has_helmet_int = None if has_helmet_val is None else (1 if has_helmet_val else 0)
            ts = rec.get("timestamp") or now_iso
            rows.append(
                (
                    rec["vehicle_id"],
                    rec.get("tracker_id"),
                    rec["origin_type"],
                    rec["status"],
                    rec["helmet_status"],
                    has_helmet_int,
                    float(rec.get("helmet_confidence", 0.0)),
                    float(rec.get("motorcycle_confidence", 0.0)),
                    self._serialize_bbox(rec.get("bbox")),
                    int(rec["first_seen_frame"]),
                    int(rec["last_seen_frame"]),
                    ts,
                    ts,
                    int(rec.get("helmet_votes_with", 0)),
                    int(rec.get("helmet_votes_without", 0)),
                    rec.get("snapshot_path"),
                )
            )

        if not rows:
            return

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO motorcycles (
                    vehicle_id, tracker_id, origin_type, status,
                    helmet_status, has_helmet, helmet_confidence, motorcycle_confidence,
                    bbox, first_seen_frame, last_seen_frame, first_seen_at, last_seen_at,
                    helmet_votes_with, helmet_votes_without, snapshot_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(vehicle_id) DO UPDATE SET
                    tracker_id = COALESCE(excluded.tracker_id, motorcycles.tracker_id),
                    status = excluded.status,
                    helmet_status = excluded.helmet_status,
                    has_helmet = excluded.has_helmet,
                    helmet_confidence = excluded.helmet_confidence,
                    motorcycle_confidence = MAX(motorcycles.motorcycle_confidence, excluded.motorcycle_confidence),
                    bbox = COALESCE(excluded.bbox, motorcycles.bbox),
                    last_seen_frame = MAX(motorcycles.last_seen_frame, excluded.last_seen_frame),
                    last_seen_at = excluded.last_seen_at,
                    helmet_votes_with = excluded.helmet_votes_with,
                    helmet_votes_without = excluded.helmet_votes_without,
                    snapshot_path = COALESCE(excluded.snapshot_path, motorcycles.snapshot_path);
                """,
                rows,
            )

    def log_event(
        self,
        vehicle_id: str,
        frame_number: int,
        event_type: str,
        helmet_status: str,
        confidence: float = 0.0,
        bbox: Optional[Sequence[int | float]] = None,
        created_at: Optional[str] = None,
    ) -> None:
        """Append an event entry to detection_logs for a given vehicle_id."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO detection_logs (
                    vehicle_id, frame_number, event_type, helmet_status, confidence, bbox, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    vehicle_id,
                    int(frame_number),
                    event_type,
                    helmet_status,
                    float(confidence),
                    self._serialize_bbox(bbox),
                    created_at or _utc_now_iso(),
                ),
            )

    def get_motorcycle(self, vehicle_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single motorcycle record by vehicle_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM motorcycles WHERE vehicle_id = ?;",
                (vehicle_id,),
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def get_all_motorcycles(self) -> List[Dict[str, Any]]:
        """Return all motorcycles ordered sequentially by vehicle_id (000, 001, 002, ...)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM motorcycles ORDER BY vehicle_id ASC;"
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_logs(self, vehicle_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return detection log entries, optionally filtered by vehicle_id."""
        with self._connect() as conn:
            if vehicle_id is not None:
                rows = conn.execute(
                    "SELECT * FROM detection_logs WHERE vehicle_id = ? ORDER BY frame_number ASC, id ASC;",
                    (vehicle_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM detection_logs ORDER BY frame_number ASC, id ASC;"
                ).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                if item.get("bbox"):
                    item["bbox"] = json.loads(item["bbox"])
                result.append(item)
            return result

    def get_summary(self) -> Dict[str, int]:
        """Compute aggregate counts across all recorded motorcycles."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_motorcycles,
                    SUM(CASE WHEN origin_type = 'parked' THEN 1 ELSE 0 END) AS parked_origin_count,
                    SUM(CASE WHEN origin_type = 'entering' THEN 1 ELSE 0 END) AS entering_count,
                    SUM(CASE WHEN helmet_status = 'helmet' THEN 1 ELSE 0 END) AS with_helmet_count,
                    SUM(CASE WHEN helmet_status = 'no_helmet' THEN 1 ELSE 0 END) AS without_helmet_count,
                    SUM(CASE WHEN helmet_status = 'no_rider' THEN 1 ELSE 0 END) AS no_rider_count,
                    SUM(CASE WHEN helmet_status = 'unknown' THEN 1 ELSE 0 END) AS unknown_helmet_count
                FROM motorcycles;
                """
            ).fetchone()
            return {
                "total_motorcycles": int(row["total_motorcycles"] or 0),
                "parked_origin_count": int(row["parked_origin_count"] or 0),
                "entering_count": int(row["entering_count"] or 0),
                "with_helmet_count": int(row["with_helmet_count"] or 0),
                "without_helmet_count": int(row["without_helmet_count"] or 0),
                "no_rider_count": int(row["no_rider_count"] or 0),
                "unknown_helmet_count": int(row["unknown_helmet_count"] or 0),
            }
