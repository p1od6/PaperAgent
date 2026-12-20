"""SQLite persistence. Model state stays private; jobs store reader-facing results."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from pipeline.profile import LABELS, MAX_LENGTH, ProfileInputError


class ProfileChanged(ValueError):
    """An editor saved against an older version of this field."""


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


class Store:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "workspace.sqlite3"
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, state TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, session_id TEXT,
                    status TEXT NOT NULL DEFAULT 'queued', input TEXT NOT NULL,
                    result TEXT, error TEXT,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE TABLE IF NOT EXISTS job_traces (
                    job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                    trace TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS papers (
                    id TEXT PRIMARY KEY, metadata TEXT NOT NULL,
                    original TEXT, text TEXT NOT NULL, indexed INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS paper_notes (
                    id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id),
                    anchors TEXT NOT NULL, claim TEXT NOT NULL, comment TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS notes_by_paper ON paper_notes(paper_id);
                CREATE TABLE IF NOT EXISTS profile_fields (
                    field TEXT PRIMARY KEY, value TEXT NOT NULL, quote TEXT NOT NULL,
                    revision TEXT NOT NULL UNIQUE,
                    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE TABLE IF NOT EXISTS reading_links (
                    revision TEXT NOT NULL REFERENCES profile_fields(revision) ON DELETE CASCADE,
                    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                    page INTEGER NOT NULL, start INTEGER NOT NULL, digest TEXT NOT NULL,
                    model TEXT NOT NULL, result TEXT NOT NULL,
                    PRIMARY KEY(revision,paper_id,page,start,digest,model)
                );
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def recover_jobs(self):
        with self.connect() as db:
            db.execute("UPDATE jobs SET status='error', error=? WHERE status IN ('queued','running')",
                       ("服务已重启，本次任务未完成。请重新提交。",))

    def setting(self, key):
        with self.connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def sessions(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute(
                "SELECT id,title,created_at FROM sessions ORDER BY created_at DESC,rowid DESC")]

    @staticmethod
    def _profile(db):
        fields = {row["field"]: dict(row) for row in db.execute("SELECT * FROM profile_fields")}
        setting = db.execute("SELECT value FROM settings WHERE key='reading_hints'").fetchone()
        return {"fields": fields, "reading_hints": setting is None or setting[0] == "on"}

    def profile(self):
        with self.connect() as db:
            return self._profile(db)

    def update_profile(self, changes, *, expected=None):
        """Apply one user message atomically, or one edit against its displayed revision."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for change in changes:
                if change.field not in LABELS:
                    raise ValueError("未知的档案字段。")
                row = db.execute("SELECT value,revision FROM profile_fields WHERE field=?",
                                 (change.field,)).fetchone()
                if expected is not None and (row["revision"] if row else None) != expected[change.field]:
                    raise ProfileChanged("这项记忆刚被修改。请核对最新内容，再保存你的改动。")
                value = change.value.strip()
                if change.append and row:
                    if value in row["value"].splitlines():
                        continue
                    value = row["value"] + "\n" + value
                if row and row["value"] == value:
                    continue
                if len(value) > MAX_LENGTH:
                    raise ProfileInputError(f"每项长期记忆最多 {MAX_LENGTH} 个字符，请在「个人档案」中精简后保存。")
                db.execute("DELETE FROM profile_fields WHERE field=?", (change.field,))
                if value:
                    db.execute("INSERT INTO profile_fields(field,value,quote,revision) VALUES (?,?,?,?)",
                               (change.field, value, change.quote, uuid4().hex))
            return self._profile(db)

    def set_reading_hints(self, enabled):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES ('reading_hints',?)",
                       ("on" if enabled else "off",))
            return self._profile(db)

    def create_session(self):
        session = {"id": uuid4().hex, "title": "新会话"}
        with self.connect() as db:
            db.execute("INSERT INTO sessions(id,title) VALUES (?,?)", tuple(session.values()))
        return session

    def session(self, session_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            raise KeyError(session_id)
        return dict(row)

    def add_job(self, kind, payload, session_id=None):
        job_id = uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO jobs(id,kind,session_id,input) VALUES (?,?,?,?)",
                       (job_id, kind, session_id, dumps(payload)))
        return job_id

    def job(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return self.public_job(row)

    @staticmethod
    def public_job(row):
        return {
            "id": row["id"], "kind": row["kind"], "session_id": row["session_id"],
            "status": row["status"], "created_at": row["created_at"],
            "question": json.loads(row["input"]).get("question", ""),
            "online_enabled": json.loads(row["input"]).get("online_enabled", False),
            "result": json.loads(row["result"]) if row["result"] else None,
            "error": row["error"],
        }

    def jobs(self, session_id=None):
        with self.connect() as db:
            if session_id:
                rows = db.execute("SELECT * FROM jobs WHERE session_id=? ORDER BY rowid", (session_id,))
            else:
                rows = db.execute("SELECT * FROM jobs WHERE kind!='chat' ORDER BY rowid DESC LIMIT 20")
            return [self.public_job(row) for row in rows]

    def update_job(self, job_id, status, *, result=None, error=None):
        with self.connect() as db:
            db.execute("UPDATE jobs SET status=?,result=?,error=? WHERE id=?",
                       (status, dumps(result) if result is not None else None, error, job_id))
