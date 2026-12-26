"""Persist inspections, image artifacts, and append-only human review history."""

import hashlib
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from visioninspect.inspection import Inspection, Outcome

DEFAULT_DATABASE = Path("data/inspections.sqlite3")
SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    fingerprint TEXT PRIMARY KEY,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    original_png BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS inspections (
    id TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL REFERENCES images(fingerprint),
    created_at TEXT NOT NULL,
    filename TEXT NOT NULL,
    batch TEXT NOT NULL,
    model_version TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK(outcome IN ('PASS', 'FAIL', 'REVIEW_REQUIRED')),
    reasons TEXT NOT NULL,
    severity TEXT NOT NULL,
    category TEXT,
    margin REAL,
    duration_ms REAL NOT NULL,
    brightness REAL NOT NULL,
    sharpness REAL NOT NULL,
    clipped_fraction REAL NOT NULL,
    annotated_png BLOB
);
CREATE TABLE IF NOT EXISTS defects (
    inspection_id TEXT NOT NULL REFERENCES inspections(id),
    region INTEGER NOT NULL,
    x INTEGER NOT NULL, y INTEGER NOT NULL,
    width INTEGER NOT NULL, height INTEGER NOT NULL,
    area_px INTEGER NOT NULL, length_px REAL NOT NULL,
    PRIMARY KEY (inspection_id, region)
);
CREATE TABLE IF NOT EXISTS reviews (
    sequence INTEGER PRIMARY KEY,
    inspection_id TEXT NOT NULL REFERENCES inspections(id),
    created_at TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK(outcome IN ('PASS', 'FAIL')),
    notes TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS inspection_time ON inspections(created_at);
CREATE INDEX IF NOT EXISTS inspection_batch ON inspections(batch, created_at);
CREATE INDEX IF NOT EXISTS inspection_fingerprint ON inspections(fingerprint);
CREATE INDEX IF NOT EXISTS review_inspection ON reviews(inspection_id, sequence);
"""


@dataclass(frozen=True)
class HistoryFilter:
    start: date | None = None
    end: date | None = None
    batch: str = ""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def encode_png(rgb: np.ndarray) -> bytes:
    written, pixels = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not written:
        raise OSError("Could not encode the inspection image.")
    return pixels.tobytes()


class InspectionStore:
    def __init__(self, path: Path = DEFAULT_DATABASE):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA)

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def save(self, content: bytes, result: Inspection, filename: str, batch: str = "") -> str:
        fingerprint = hashlib.sha256(content).hexdigest()
        identifier = uuid4().hex
        filename = Path(filename.replace("\\", "/")).name[:255]
        batch = batch.strip()[:100]
        original = result.prepared.original_rgb
        height, width = original.shape[:2]
        quality = result.prepared.quality
        localization = result.localization
        prediction = result.prediction
        annotated = encode_png(localization.annotated_rgb) if localization is not None else None
        with self.connection() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO images VALUES (?, ?, ?, ?)",
                (fingerprint, width, height, encode_png(original)),
            )
            connection.execute(
                """INSERT INTO inspections VALUES
                (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    identifier,
                    fingerprint,
                    utc_now(),
                    filename,
                    batch,
                    result.model_version,
                    result.decision.outcome,
                    " | ".join(result.decision.reasons),
                    result.decision.severity,
                    prediction.category if prediction else None,
                    prediction.margin if prediction else None,
                    result.duration_ms,
                    quality.brightness,
                    quality.sharpness,
                    quality.clipped_fraction,
                    annotated,
                ),
            )
            if localization:
                connection.executemany(
                    "INSERT INTO defects VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        (
                            identifier,
                            index,
                            region.x,
                            region.y,
                            region.width,
                            region.height,
                            region.area_px,
                            region.length_px,
                        )
                        for index, region in enumerate(localization.regions, 1)
                    ),
                )
        return identifier

    def review(self, identifier: str, outcome: Outcome, notes: str = "") -> None:
        if outcome not in (Outcome.PASS, Outcome.FAIL):
            raise ValueError("A final review must choose PASS or FAIL.")
        with self.connection() as connection:
            cursor = connection.execute(
                """INSERT INTO reviews (inspection_id, created_at, outcome, notes)
                SELECT id, ?, ?, ? FROM inspections WHERE id = ? AND outcome = ?""",
                (utc_now(), outcome, notes.strip()[:1000], identifier, Outcome.REVIEW_REQUIRED),
            )
            if cursor.rowcount == 0:
                raise ValueError("This inspection is unavailable for manual review.")

    def review_history(self, identifier: str) -> list[dict]:
        with self.connection() as connection:
            return [
                dict(row)
                for row in connection.execute(
                    "SELECT created_at, outcome, notes FROM reviews "
                    "WHERE inspection_id = ? ORDER BY sequence DESC",
                    (identifier,),
                )
            ]

    def history(self, filters: HistoryFilter = HistoryFilter()) -> list[dict]:
        if filters.start and filters.end and filters.start > filters.end:
            raise ValueError("The end date must be on or after the start date.")
        conditions, values = [], []
        if filters.start:
            conditions.append("i.created_at >= ?")
            values.append(filters.start.isoformat())
        if filters.end:
            conditions.append("i.created_at <= ?")
            values.append(filters.end.isoformat() + "T23:59:59.999999+00:00")
        if filters.batch:
            conditions.append("i.batch = ?")
            values.append(filters.batch.strip())
        where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
        with self.connection() as connection:
            rows = connection.execute(
                """SELECT i.id, i.created_at, i.filename, i.batch, i.fingerprint,
                i.model_version, i.outcome AS initial_outcome,
                COALESCE(r.outcome, i.outcome) AS final_outcome, i.reasons,
                i.category, i.severity, i.duration_ms, i.margin, i.brightness,
                i.sharpness, i.clipped_fraction, m.width, m.height,
                (SELECT COUNT(*) FROM inspections AS prior
                    WHERE prior.fingerprint = i.fingerprint) AS matching_images
                FROM inspections AS i
                JOIN images AS m ON m.fingerprint = i.fingerprint
                LEFT JOIN reviews AS r ON r.sequence = (
                    SELECT MAX(sequence) FROM reviews WHERE inspection_id = i.id
                )"""
                + where
                + " ORDER BY i.created_at DESC, i.id DESC",
                values,
            )
            return [dict(row) for row in rows]

    def artifacts(self, identifier: str) -> tuple[bytes, bytes | None]:
        with self.connection() as connection:
            row = connection.execute(
                """SELECT m.original_png, i.annotated_png FROM inspections AS i
                JOIN images AS m ON m.fingerprint = i.fingerprint WHERE i.id = ?""",
                (identifier,),
            ).fetchone()
            if row is None:
                raise KeyError(identifier)
            return row["original_png"], row["annotated_png"]
