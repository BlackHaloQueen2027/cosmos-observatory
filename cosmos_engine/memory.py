"""Persistent SQLite Cosmic Memory for multi-satellite exotic anomalies and rule-breakers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
CACHE_DIR = PROJECT_ROOT / "data_cache"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = REPORTS_DIR / "cosmos_memory.db"


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH, timeout=15.0)
    c.row_factory = sqlite3.Row
    return c


def init_db() -> None:
    with _conn() as c:
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS cosmic_targets (
                target_key TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                tic_id INTEGER,
                ra REAL NOT NULL,
                dec REAL NOT NULL,
                distance_pc REAL,
                exotic_score INTEGER NOT NULL DEFAULT 0,
                primary_class TEXT NOT NULL DEFAULT 'NORMAL',
                hypotheses_json TEXT NOT NULL DEFAULT '[]',
                missions_json TEXT NOT NULL DEFAULT '{}',
                summary_tr TEXT NOT NULL DEFAULT '',
                report_path TEXT,
                scanned_at TEXT NOT NULL
            )
            """
        )
        c.commit()


def upsert_target(report: dict[str, Any], report_path: str) -> None:
    init_db()
    with _conn() as c:
        c.execute(
            """
            INSERT INTO cosmic_targets (
                target_key, name, tic_id, ra, dec, distance_pc,
                exotic_score, primary_class, hypotheses_json, missions_json,
                summary_tr, report_path, scanned_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(target_key) DO UPDATE SET
                name=excluded.name,
                tic_id=excluded.tic_id,
                ra=excluded.ra,
                dec=excluded.dec,
                distance_pc=excluded.distance_pc,
                exotic_score=excluded.exotic_score,
                primary_class=excluded.primary_class,
                hypotheses_json=excluded.hypotheses_json,
                missions_json=excluded.missions_json,
                summary_tr=excluded.summary_tr,
                report_path=excluded.report_path,
                scanned_at=excluded.scanned_at
            """,
            (
                report["target_key"],
                report["name"],
                report.get("tic_id"),
                float(report["ra"]),
                float(report["dec"]),
                report.get("distance_pc"),
                int(report["exotic_score"]),
                report["primary_class"],
                json.dumps(report.get("hypotheses") or [], ensure_ascii=False),
                json.dumps(report.get("missions_hit") or {}, ensure_ascii=False),
                report.get("summary_tr", ""),
                report_path,
                report["scanned_at_utc"],
            ),
        )
        c.commit()


def list_targets() -> list[dict[str, Any]]:
    init_db()
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM cosmic_targets ORDER BY exotic_score DESC, scanned_at DESC"
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["hypotheses"] = json.loads(d.pop("hypotheses_json") or "[]")
        d["missions_hit"] = json.loads(d.pop("missions_json") or "{}")
        out.append(d)
    return out
