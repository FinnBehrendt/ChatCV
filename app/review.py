"""Private, read-only snapshot of retained completed turns."""

import argparse
import json
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path
from time import time
from typing import Any

from app.config import config
from app.modules.conversations import digest


def report(*, day: date | None = None, project: str | None = None) -> dict[str, Any]:
    if not config.conversation_db or "chat" not in config.candidate.profile.actions:
        raise ValueError("Review unavailable")
    uri = Path(config.conversation_db).resolve().as_uri() + "?mode=ro"
    active = {
        digest(code) for code, info in config.invite_codes.items() if info.get("active")
    }
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        if db.execute("PRAGMA user_version").fetchone()[0] != 3:
            raise ValueError("Unsupported conversation schema")
        now = time()
        rows = db.execute(
            """
            SELECT t.chat, t.created, s.invite, c.session,
                   json_extract(t.payload,'$.project_id') AS project,
                   CASE WHEN :mode='full' AND r.mode='full' AND r.shared=1
                        OR :mode='questions' AND r.mode='questions' AND q.seq IS NOT NULL
                            AND json_extract(t.payload,'$.type')='answer'
                        THEN json_extract(t.payload,'$.question') END AS question,
                   CASE WHEN :mode='full' AND r.mode='full' AND r.shared=1
                        THEN json_extract(t.payload,'$.text') END AS answer
            FROM turns t JOIN chats c ON c.id=t.chat
            LEFT JOIN shared_questions q ON q.seq=t.seq
            LEFT JOIN review r ON r.chat=c.id
            LEFT JOIN sessions s ON s.token=c.session
            WHERE c.updated>:idle AND c.created>:cutoff AND (c.session IS NULL OR s.expires>:now)
            ORDER BY t.chat,t.seq
        """,
            {
                "mode": config.review_mode,
                "idle": now - config.conversation_idle_minutes * 60,
                "cutoff": now - config.conversation_retention_hours * 3600,
                "now": now,
            },
        )
        chats = set()
        items = []
        count = 0
        for row in rows:
            if (
                row["invite"] not in active
                if row["session"]
                else bool(config.invite_codes)
            ):
                continue
            if project is not None and row["project"] != project:
                continue
            if day and datetime.fromtimestamp(row["created"], UTC).date() != day:
                continue
            chats.add(row["chat"])
            count += 1
            if row["question"] is not None:
                item = {"question": row["question"]}
                if row["answer"] is not None:
                    item.update(chat=len(chats), answer=row["answer"])
                items.append(item)
        return {"turns": count, "chats": len(chats), "items": items}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date", type=date.fromisoformat, help="UTC completion day (YYYY-MM-DD)"
    )
    parser.add_argument("--project", help="Exact project ID")
    args = parser.parse_args(argv)
    try:
        snapshot = report(day=args.date, project=args.project)
    except (ValueError, sqlite3.Error, OSError):
        parser.exit(1, "Review unavailable. Check storage and configuration.\n")
    print(json.dumps(snapshot, ensure_ascii=True))


if __name__ == "__main__":
    main()
