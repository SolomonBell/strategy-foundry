"""Append-only local study snapshots. Each named series has its own revision sequence."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path


def connect(path):
    path = Path(path).expanduser()
    path.parent.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS studies(
        id INTEGER PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL,
        created TEXT NOT NULL, fingerprint TEXT NOT NULL, payload TEXT NOT NULL,
        UNIQUE(name,version))""")
    return db


def save(path, name, result):
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
        raise ValueError("Name must contain 1–80 characters")
    name = name.strip()
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    fingerprint = sha256(encoded.encode()).hexdigest()
    created = datetime.now(UTC).isoformat(timespec="seconds")
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        version = db.execute(
            "SELECT COALESCE(MAX(version),0)+1 FROM studies WHERE name=?", (name,)
        ).fetchone()[0]
        i = db.execute(
            "INSERT INTO studies(name,version,created,fingerprint,payload) VALUES(?,?,?,?,?)",
            (name, version, created, fingerprint, encoded),
        ).lastrowid
        return {
            "id": i,
            "name": name,
            "version": version,
            "created": created,
            "fingerprint": fingerprint,
        }


def recent(path):
    with closing(connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [
            dict(row)
            for row in db.execute(
                "SELECT id,name,version,created,fingerprint FROM studies ORDER BY id DESC LIMIT 200"
            )
        ]


def restore(path, i):
    with closing(connect(path)) as db:
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM studies WHERE id=?", (i,)).fetchone()
        if not row:
            raise ValueError("Unknown study")
        meta = dict(row)
        payload = meta.pop("payload")
        if sha256(payload.encode()).hexdigest() != meta["fingerprint"]:
            raise ValueError("Saved study is damaged")
        return dict(json.loads(payload), revision=meta)
