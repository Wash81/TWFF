"""SQLite storage for the Q&A database and the history of asked questions."""

import csv
import io
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL UNIQUE COLLATE NOCASE,
    answer TEXT NOT NULL,
    topic TEXT NOT NULL DEFAULT ''
);
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
    question, answer, content='entries', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
    INSERT INTO entries_fts(rowid, question, answer) VALUES (new.id, new.question, new.answer);
END;
CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, question, answer)
    VALUES ('delete', old.id, old.question, old.answer);
END;
CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, question, answer)
    VALUES ('delete', old.id, old.question, old.answer);
    INSERT INTO entries_fts(rowid, question, answer) VALUES (new.id, new.question, new.answer);
END;
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asked_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    question TEXT NOT NULL,
    status TEXT NOT NULL,
    answer TEXT NOT NULL DEFAULT '',
    sources TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS reviews (
    entry_id INTEGER PRIMARY KEY REFERENCES entries(id) ON DELETE CASCADE,
    box INTEGER NOT NULL,
    due INTEGER NOT NULL
);
"""

# Quiz spacing: seconds until a question returns, by how many times in a row it was known.
DAY = 86400
DELAYS = [600, DAY, 3 * DAY, 7 * DAY, 14 * DAY, 30 * DAY]


def data_dir() -> Path:
    """Folder for everything private. Kept outside the repo and readable only by its owner."""
    path = Path(os.environ.get("QA_AGENT_HOME") or Path.home() / ".qa-agent")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


class Store:
    def __init__(self, path: Path | None = None):
        self.path = path or data_dir() / "qa.db"
        with self._db() as db:
            db.executescript(SCHEMA)
            if "topic" not in [r["name"] for r in db.execute("PRAGMA table_info(entries)")]:
                db.execute("ALTER TABLE entries ADD COLUMN topic TEXT NOT NULL DEFAULT ''")

    @contextmanager
    def _db(self):
        # One connection per operation, so the web server's threads never share one.
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, entries: list[tuple[str, str, str]]) -> int:
        """Save (question, answer, topic) rows, all or nothing.

        A question that already exists gets the new answer, and the new topic if there is one.
        """
        cleaned = [(q.strip(), a.strip(), t.strip()) for q, a, t in entries]
        if any(not q or not a for q, a, _ in cleaned):
            raise ValueError("Both a question and an answer are required.")
        with self._db() as db:
            db.executemany(
                "INSERT INTO entries(question, answer, topic) VALUES (?, ?, ?) "
                "ON CONFLICT(question) DO UPDATE SET answer = excluded.answer, "
                "topic = CASE excluded.topic WHEN '' THEN topic ELSE excluded.topic END",
                cleaned,
            )
        return len(cleaned)

    def remove(self, entry_id: int) -> bool:
        with self._db() as db:
            return db.execute("DELETE FROM entries WHERE id = ?", (entry_id,)).rowcount > 0

    def entries(self) -> list[dict]:
        with self._db() as db:
            return [dict(r) for r in db.execute("SELECT * FROM entries ORDER BY id")]

    def search(self, query: str, limit: int = 5) -> list[dict]:
        """Best keyword matches. Any shared word matches; words in the question count more."""
        words = re.findall(r"\w+", query)
        if not words:
            return []
        with self._db() as db:
            rows = db.execute(
                "SELECT e.* FROM entries_fts JOIN entries e ON e.id = entries_fts.rowid "
                "WHERE entries_fts MATCH ? ORDER BY bm25(entries_fts, 3.0, 1.0) LIMIT ?",
                (" OR ".join(f'"{w}"' for w in words), limit),
            )
            return [dict(r) for r in rows]

    def entry(self, entry_id: int) -> dict:
        with self._db() as db:
            row = db.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
        if row is None:
            raise ValueError("That saved question no longer exists.")
        return dict(row)

    def next_quiz(self, topic: str = "") -> dict:
        """The next question to practise, without its answer, plus progress counts.

        Order: questions due for review, then new ones, then recently missed ones.
        """
        now = int(time.time())
        with self._db() as db:
            rows = db.execute(
                "SELECT id, question, topic, box, due FROM entries "
                "LEFT JOIN reviews ON entry_id = id WHERE ? IN ('', topic) "
                "ORDER BY CASE WHEN due <= ? THEN 0 WHEN due IS NULL THEN 1 ELSE 2 END, "
                "due, RANDOM()",
                (topic, now),
            ).fetchall()
        due = sum(r["due"] is not None and r["due"] <= now for r in rows)
        new = sum(r["due"] is None for r in rows)
        ready = [r for r in rows if r["due"] is None or r["due"] <= now or r["box"] == 0]
        card = {k: ready[0][k] for k in ("id", "question", "topic")} if ready else None
        later = min((r["due"] for r in rows), default=None) if rows and not ready else None
        return {"card": card, "due": due, "new": new, "total": len(rows), "next_due": later}

    def record_quiz(self, entry_id: int, knew_it: bool) -> None:
        self.entry(entry_id)
        with self._db() as db:
            row = db.execute("SELECT box FROM reviews WHERE entry_id = ?", (entry_id,)).fetchone()
            box = min((row["box"] if row else 0) + 1, len(DELAYS) - 1) if knew_it else 0
            db.execute(
                "INSERT OR REPLACE INTO reviews(entry_id, box, due) VALUES (?, ?, ?)",
                (entry_id, box, int(time.time()) + DELAYS[box]),
            )

    def begin(self, question: str) -> int:
        with self._db() as db:
            return db.execute(
                "INSERT INTO history(question, status) VALUES (?, 'working')", (question,)
            ).lastrowid

    def finish(self, job_id: int, status: str, answer: str, sources: list[dict]) -> None:
        with self._db() as db:
            db.execute(
                "UPDATE history SET status = ?, answer = ?, sources = ? WHERE id = ?",
                (status, answer, json.dumps(sources), job_id),
            )

    def fail_unfinished(self) -> None:
        """Mark questions that were in progress when the background agent last stopped."""
        with self._db() as db:
            db.execute(
                "UPDATE history SET status = 'error', "
                "answer = 'The agent stopped before finishing. Ask again.' WHERE status = 'working'"
            )

    def history(self, limit: int = 50) -> list[dict]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM history ORDER BY id DESC LIMIT ?", (limit,))
            return [{**dict(r), "sources": json.loads(r["sources"])} for r in rows]

    def clear_history(self) -> None:
        with self._db() as db:
            db.execute("DELETE FROM history")


def parse_entries(text: str, is_json: bool) -> list[tuple[str, str, str]]:
    """Read entries from CSV (with a header row) or a JSON list. The topic is optional."""
    text = text.lstrip("\ufeff")
    if is_json:
        rows = json.loads(text)
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise ValueError('JSON must be a list like [{"question": "...", "answer": "..."}].')
    else:
        rows = list(csv.DictReader(io.StringIO(text, newline="")))
    entries = []
    for number, row in enumerate(rows, start=1):
        fields = {str(k).strip().lower(): v for k, v in row.items()}
        question, answer = fields.get("question"), fields.get("answer")
        if not str(question or "").strip() or not str(answer or "").strip():
            raise ValueError(f"Entry {number} needs both a 'question' and an 'answer' column.")
        entries.append((str(question), str(answer), str(fields.get("topic") or "")))
    if not entries:
        raise ValueError("No questions and answers found.")
    return entries
