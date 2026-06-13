"""
database.py — SQLite database setup and helpers for RAIL-SENSE
"""

import sqlite3
import os
import json
from datetime import datetime

DB_PATH = os.getenv("DB_PATH", "backend/railsense.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create all required tables if they don't exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_connection()
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS inspections (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at      TEXT NOT NULL,
            coach_number    TEXT,
            coach_type      TEXT,
            depot           TEXT,
            zone            TEXT,
            inspector_name  TEXT,
            image_path      TEXT,
            status          TEXT,       -- FIT / MONITOR / UNFIT
            confidence      REAL,
            defect_score    REAL,
            rust_level      REAL,
            alignment_ok    INTEGER,    -- 1 or 0
            bbox_json       TEXT,       -- JSON array [ymin,xmin,ymax,xmax] or null
            ai_model        TEXT,
            ai_diagnosis    TEXT,
            ai_checklist    TEXT,       -- JSON object
            ai_action       TEXT,
            notes           TEXT
        );

        CREATE TABLE IF NOT EXISTS dataset_index (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            label       TEXT NOT NULL,  -- 'normal' or 'defect'
            filename    TEXT NOT NULL,
            filepath    TEXT NOT NULL
        );
    """)
    conn.commit()
    conn.close()
    print("[DB] Tables initialised.")


def save_inspection(data: dict) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO inspections
            (created_at, coach_number, coach_type, depot, zone, inspector_name,
             image_path, status, confidence, defect_score, rust_level,
             alignment_ok, bbox_json, ai_model, ai_diagnosis, ai_checklist,
             ai_action, notes)
        VALUES
            (:created_at, :coach_number, :coach_type, :depot, :zone, :inspector_name,
             :image_path, :status, :confidence, :defect_score, :rust_level,
             :alignment_ok, :bbox_json, :ai_model, :ai_diagnosis, :ai_checklist,
             :ai_action, :notes)
    """, {
        "created_at":     data.get("created_at", datetime.now().isoformat()),
        "coach_number":   data.get("coach_number", ""),
        "coach_type":     data.get("coach_type", ""),
        "depot":          data.get("depot", ""),
        "zone":           data.get("zone", ""),
        "inspector_name": data.get("inspector_name", ""),
        "image_path":     data.get("image_path", ""),
        "status":         data.get("status", "UNKNOWN"),
        "confidence":     data.get("confidence", 0.0),
        "defect_score":   data.get("defect_score", 0.0),
        "rust_level":     data.get("rust_level", 0.0),
        "alignment_ok":   1 if data.get("alignment_ok", True) else 0,
        "bbox_json":      json.dumps(data.get("bbox")) if data.get("bbox") else None,
        "ai_model":       data.get("ai_model", ""),
        "ai_diagnosis":   data.get("ai_diagnosis", ""),
        "ai_checklist":   json.dumps(data.get("ai_checklist", {})),
        "ai_action":      data.get("ai_action", ""),
        "notes":          data.get("notes", ""),
    })
    new_id = cur.lastrowid
    conn.commit()
    conn.close()
    return new_id


def get_all_inspections(limit: int = 100) -> list:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM inspections ORDER BY id DESC LIMIT ?", (limit,)
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    for r in rows:
        if r.get("bbox_json"):
            r["bbox"] = json.loads(r["bbox_json"])
        if r.get("ai_checklist"):
            try:
                r["ai_checklist"] = json.loads(r["ai_checklist"])
            except Exception:
                pass
    return rows


def get_inspection_by_id(inspection_id: int) -> dict | None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    r = dict(row)
    if r.get("bbox_json"):
        r["bbox"] = json.loads(r["bbox_json"])
    if r.get("ai_checklist"):
        try:
            r["ai_checklist"] = json.loads(r["ai_checklist"])
        except Exception:
            pass
    return r


def index_dataset(dataset_path: str):
    """Scan normal/ and defect/ folders and populate dataset_index table."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM dataset_index")
    count = 0
    for label in ["normal", "defect"]:
        folder = os.path.join(dataset_path, label)
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                fpath = os.path.join(folder, fname).replace("\\", "/")
                cur.execute(
                    "INSERT INTO dataset_index (label, filename, filepath) VALUES (?, ?, ?)",
                    (label, fname, fpath)
                )
                count += 1
    conn.commit()
    conn.close()
    print(f"[DB] Indexed {count} dataset images.")


def get_dataset_images(label: str = None) -> list:
    conn = get_connection()
    cur = conn.cursor()
    if label:
        cur.execute(
            "SELECT * FROM dataset_index WHERE label=? ORDER BY label, filename",
            (label,)
        )
    else:
        cur.execute("SELECT * FROM dataset_index ORDER BY label, filename")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_stats() -> dict:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) as total FROM inspections")
    total = cur.fetchone()["total"]
    cur.execute("SELECT COUNT(*) as c FROM inspections WHERE status='FIT'")
    fit = cur.fetchone()["c"]
    cur.execute("SELECT COUNT(*) as c FROM inspections WHERE status='UNFIT'")
    unfit = cur.fetchone()["c"]
    cur.execute("SELECT COUNT(*) as c FROM inspections WHERE status='MONITOR'")
    monitor = cur.fetchone()["c"]
    cur.execute("SELECT AVG(confidence) as avg FROM inspections")
    avg_conf = cur.fetchone()["avg"] or 0.0
    conn.close()
    return {
        "total": total,
        "fit": fit,
        "unfit": unfit,
        "monitor": monitor,
        "avg_confidence": round(avg_conf, 3),
    }
