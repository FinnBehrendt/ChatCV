"""Single-worker visitor conversations, separate from reusable RAG resources."""

import hashlib
import secrets
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, time
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.config import config
from app.modules.messages import ReviewStatus, Turn


class ConversationReset(Exception):
    """Generation belongs to a conversation version that has been reset."""


class DuplicateMessage(Exception):
    """The conversation already accepted this client message."""


class ReviewChanged(Exception):
    """Full sharing changed since the visitor loaded the chat."""


class ConversationBusy(Exception):
    """Another generation is already running for this conversation."""


class ConversationExpired(ConversationReset):
    """Idle context was discarded; require an explicit fresh submission."""


class ConversationCapacity(Exception):
    """No slot is available for another visitor conversation."""


class Generation:
    """A reserved turn: bind its revision before scheduling, release after work."""

    def __init__(
        self, revision: int, release: Callable[[], None], *, first_turn: bool
    ) -> None:
        self._revision = revision
        self.first_turn = first_turn
        self._release = release
        self._lock = threading.Lock()
        self._started = False
        self._finished = False
        self._committed = False

    @contextmanager
    def running(self) -> Iterator[int]:
        with self._lock:
            if self._finished:
                raise ConversationReset
            if self._started:
                raise ConversationBusy
            self._started = True
        try:
            yield self._revision
        finally:
            self.finish()

    def finish(self) -> bool:
        """Release once and report whether this call revoked a pending commit."""
        with self._lock:
            if self._finished:
                return False
            self._finished = True
            self._release()
            return not self._committed

    def commit(self, conversation: "Conversation", query: str, turn: Turn) -> None:
        with self._lock:
            if self._finished or self._committed:
                raise ConversationReset
            conversation.append_turn(query, turn, revision=self._revision)
            self._committed = True

    def cancel_if_not_started(self) -> None:
        """Cancelled scheduling must not release a still-running inference."""
        with self._lock:
            if not self._started and not self._finished:
                self._finished = True
                self._release()


@dataclass(frozen=True)
class Message:
    id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: float


class Conversation:
    """Own the completed turns of one visitor's conversation."""

    def __init__(self, store: "ConversationStore", owner: str, identifier: str):
        self.store = store
        self.owner = owner
        self.id = identifier

    def _state(self, *, passive: bool = False) -> sqlite3.Row:
        row = self.store.db.execute(
            "SELECT * FROM chats WHERE owner=? AND id=?", (self.owner, self.id)
        ).fetchone()
        if row is None:
            if self.id in self.store.reset:
                raise ConversationReset
            raise ConversationExpired
        if (
            row["session"]
            and not self.store.db.execute(
                "SELECT 1 FROM sessions WHERE token=? AND expires>?",
                (row["session"], self.store.now()),
            ).fetchone()
        ):
            self.store.cleanup()
            raise ConversationExpired
        now = self.store.now()
        if (
            row["created"] <= now - self.store.retention
            or row["updated"] <= now - self.store.idle
        ):
            if not passive:
                self.store.cleanup()
            raise ConversationExpired
        return row

    def reserve_generation(
        self, client_message_id: str | None = None, *, expected_full: bool | None = None
    ) -> Generation:
        with self.store.lock:
            if self.id in self.store.busy:
                raise ConversationBusy
            row = self._state()
            if (
                expected_full is not None
                and self._review_policy().full != expected_full
            ):
                raise ReviewChanged
            if self.store.db.execute(
                "SELECT 1 FROM receipts WHERE chat=? AND client=?",
                (self.id, digest(client_message_id or "")),
            ).fetchone():
                raise DuplicateMessage
            first = not self.store.db.execute(
                "SELECT 1 FROM turns WHERE chat=?", (self.id,)
            ).fetchone()
            self.store.busy.add(self.id)
            return Generation(row["revision"], self._release, first_turn=first)

    def _release(self) -> None:
        with self.store.lock:
            self.store.busy.remove(self.id)
            self.store.reset.discard(self.id)

    def _completed(self) -> list[tuple[int, float, str, Turn]]:
        rows = self.store.db.execute(
            "SELECT seq, created, query, payload FROM turns WHERE chat=? ORDER BY seq",
            (self.id,),
        )
        return [
            (seq, created, query, Turn.model_validate_json(payload))
            for seq, created, query, payload in rows
        ]

    def snapshot(
        self, *, expected_revision: int | None = None
    ) -> tuple[int, list[BaseMessage]]:
        with self.store.lock:
            revision = self._state()["revision"]
            if expected_revision is not None and expected_revision != revision:
                raise ConversationReset
            return revision, self._history()

    def prepare(self) -> None:
        with self.store.lock:
            self._state()

    def messages(self) -> list[Message]:
        with self.store.lock:
            self._state(passive=True)
            result = []
            for seq, created, query, turn in self._completed():
                result.extend(
                    [
                        Message(f"{seq}-user", "user", query, created),
                        Message(f"{seq}-assistant", "assistant", turn.text, created),
                    ]
                )
            return result

    def _history(self) -> list[BaseMessage]:
        history: list[BaseMessage] = []
        for message in self.messages():
            kind = HumanMessage if message.role == "user" else AIMessage
            history.append(kind(content=message.content))
        return history

    def transcript(self) -> list[Turn]:
        with self.store.lock:
            self._state(passive=True)
            return [turn for _, _, _, turn in self._completed()]

    def _review_policy(self) -> ReviewStatus:
        policy = self.store.db.execute(
            "SELECT mode,shared FROM review WHERE chat=?", (self.id,)
        ).fetchone()
        status = ReviewStatus()
        if policy is not None:
            status.full = bool(policy["shared"])
            if policy["mode"] == config.review_mode:
                status.mode = config.review_mode
        return status

    def review_status(self) -> ReviewStatus:
        with self.store.lock:
            self._state(passive=True)
            status = self._review_policy()
            status.questions = [
                row[0]
                for row in self.store.db.execute(
                    """SELECT json_extract(payload,'$.client_message_id')
                       FROM turns JOIN shared_questions USING(seq)
                       WHERE chat=? ORDER BY seq""",
                    (self.id,),
                )
            ]
            return status

    def share(self, enabled: bool, client: str | None = None) -> None:
        with self.store.lock, self.store.db as db:
            status = self.review_status()
            if client is not None:
                if status.mode != "questions" and client not in status.questions:
                    raise ValueError("Question sharing unavailable")
                for seq, _, _, turn in self._completed():
                    if (
                        turn.type != "answer"
                        or not client
                        or turn.client_message_id != client
                    ):
                        continue
                    if not enabled:
                        db.execute("DELETE FROM shared_questions WHERE seq=?", (seq,))
                        return
                    if status.mode == "questions":
                        db.execute(
                            "INSERT OR IGNORE INTO shared_questions VALUES(?)", (seq,)
                        )
                        return
                raise ValueError("Question unavailable")
            if status.mode != "full" and not status.full:
                raise ValueError("Full sharing unavailable")
            if not enabled:
                db.execute("UPDATE review SET shared=0 WHERE chat=?", (self.id,))
                return
            if (
                status.mode == "full"
                and client is None
                and self.id not in self.store.busy
                and not self.transcript()
            ):
                db.execute("UPDATE review SET shared=1 WHERE chat=?", (self.id,))
                return
            raise ValueError("Sharing unavailable")

    def read(self) -> list[BaseMessage]:
        with self.store.lock:
            self._state(passive=True)
            return self._history()

    def append_turn(self, query: str, turn: Turn, *, revision: int) -> None:
        with self.store.lock:
            if self._state()["revision"] != revision:
                raise ConversationReset
            now = self.store.now()
            with self.store.db as db:
                if not turn.client_message_id:
                    # Legacy submissions never carry the V2 sharing notice.
                    db.execute(
                        "DELETE FROM review WHERE chat=? AND mode='full'", (self.id,)
                    )
                if turn.client_message_id:
                    db.execute(
                        "INSERT INTO receipts VALUES(?,?)",
                        (self.id, digest(turn.client_message_id)),
                    )
                db.execute(
                    "INSERT INTO turns(chat,created,query,payload) VALUES(?,?,?,?)",
                    (self.id, time(), query, turn.model_dump_json()),
                )
                db.execute("UPDATE chats SET updated=? WHERE id=?", (now, self.id))
                db.execute(
                    "DELETE FROM turns WHERE chat=? AND seq NOT IN (SELECT seq FROM turns WHERE chat=? ORDER BY seq DESC LIMIT ?)",
                    (self.id, self.id, self.store.limit),
                )


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class ConversationStore:
    """One serialized connection per application. Never hold it during inference."""

    def __init__(
        self,
        *,
        max_turns: int,
        idle_seconds: int,
        capacity: int,
        database: str = "",
        retention_seconds: int = 86400,
    ) -> None:
        self.limit = max_turns
        self.idle = idle_seconds
        self.retention = retention_seconds
        self.persistent = bool(database)
        self.capacity = capacity
        self.now = lambda: time() if database else monotonic()
        self.lock = threading.RLock()
        self.busy: set[str] = set()
        self.streams: dict[tuple[str, str], Callable[[], None]] = {}
        self.reset: set[str] = set()
        if database:
            path = Path(database).resolve()
            public = [Path("static"), Path("frontend/dist"), Path(config.data.cv_path)]
            if any(path.is_relative_to(root.resolve()) for root in public):
                raise ValueError("Keep the conversation database outside public paths")
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            path.touch(mode=0o600, exist_ok=True)
            database = str(path)
        self.db = sqlite3.connect(database or ":memory:", check_same_thread=False)
        try:
            self._migrate()
            self.cleanup()
            # Apply a smaller window immediately after a configuration change.
            with self.db:
                self.db.execute(
                    """
                    DELETE FROM turns WHERE seq IN (
                        SELECT seq FROM (
                            SELECT seq, row_number() OVER (PARTITION BY chat ORDER BY seq DESC) AS position
                            FROM turns
                        ) WHERE position > ?
                    )
                """,
                    (self.limit,),
                )
        except BaseException:
            self.db.close()
            raise

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def _migrate(self) -> None:
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            self.db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE sessions(
                    token TEXT PRIMARY KEY, invite TEXT NOT NULL, expires REAL NOT NULL
                );
                CREATE TABLE chats(
                    id TEXT UNIQUE NOT NULL, owner TEXT NOT NULL,
                    session TEXT REFERENCES sessions(token) ON DELETE CASCADE,
                    created REAL NOT NULL, updated REAL NOT NULL, revision INTEGER NOT NULL DEFAULT 0,
                    legacy INTEGER
                );
                CREATE TABLE turns(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    created REAL NOT NULL, query TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE receipts(
                    chat TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    client TEXT NOT NULL, PRIMARY KEY(chat,client)
                );
                PRAGMA user_version=2;
                COMMIT;
            """)
        elif version == 1:
            # NULL until the first legacy access. A surviving sibling marked 0
            # distinguishes a lost selection from a visit that never used /chat.
            self.db.executescript("""
                BEGIN IMMEDIATE;
                ALTER TABLE chats ADD COLUMN legacy INTEGER;
                PRAGMA user_version=2;
                COMMIT;
            """)
        elif version not in (2, 3):
            raise ValueError("Unsupported conversation schema")

        if version in (0, 1, 2):
            self.db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS review(
                    chat TEXT PRIMARY KEY REFERENCES chats(id) ON DELETE CASCADE,
                    mode TEXT NOT NULL, shared INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS shared_questions(
                    seq INTEGER PRIMARY KEY REFERENCES turns(seq) ON DELETE CASCADE
                );
                PRAGMA user_version=3;
                COMMIT;
            """)

        # Restarting under another policy retires both eligibility and grants.
        with self.db:
            if config.review_mode != "questions":
                self.db.execute("DELETE FROM shared_questions")
            self.db.execute("DELETE FROM review WHERE mode<>?", (config.review_mode,))

    def _owned(self, visitor_id: str | None) -> list[str]:
        if visitor_id is None:
            return []
        ids = [
            r[0]
            for r in self.db.execute(
                "SELECT id FROM chats WHERE owner=? ORDER BY rowid",
                (digest(visitor_id),),
            )
        ]
        if not ids:
            raise ConversationExpired
        return ids

    def authenticate(self, token: str, invite: str, lifetime: int) -> None:
        with self.lock:
            self.cleanup()
            with self.db:
                self.db.execute(
                    "INSERT INTO sessions VALUES(?,?,?)",
                    (digest(token), digest(invite), self.now() + lifetime),
                )

    def current(self, token: str, invites: dict) -> str | None:
        with self.lock:
            row = self.db.execute(
                "SELECT invite FROM sessions WHERE token=? AND expires>?",
                (digest(token), self.now()),
            ).fetchone()
            if row:
                for code, info in invites.items():
                    if info.get("active") and digest(code) == row[0]:
                        return code
            return None

    def revoke(self, token: str) -> bool:
        with self.lock, self.db:
            return (
                self.db.execute(
                    "DELETE FROM sessions WHERE token=?", (digest(token),)
                ).rowcount
                == 1
            )

    def cleanup(self) -> None:
        with self.lock, self.db:
            now = self.now()
            self.db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
            self.db.execute(
                "DELETE FROM chats WHERE updated<=? OR created<=?",
                (now - self.idle, now - self.retention),
            )

    def visitor(self, token: str | None, session: str | None) -> str | None:
        if not token:
            return None
        with self.lock:
            row = self.db.execute(
                "SELECT session FROM chats WHERE owner=? LIMIT 1", (digest(token),)
            ).fetchone()
            if row and row[0] != (digest(session) if session else None):
                raise ConversationExpired
            return token

    def create(
        self,
        visitor_id: str | None,
        session: str | None = None,
        *,
        legacy: bool = False,
    ) -> tuple[str, str]:
        with self.lock:
            self.cleanup()
            if (
                session
                and not self.db.execute(
                    "SELECT 1 FROM sessions WHERE token=? AND expires>?",
                    (digest(session), self.now()),
                ).fetchone()
            ):
                raise ConversationExpired
            self.visitor(visitor_id, session)
            self._owned(visitor_id)
            if (
                self.db.execute("SELECT count(*) FROM chats").fetchone()[0]
                >= self.capacity
            ):
                raise ConversationCapacity
            owner = visitor_id or secrets.token_urlsafe(32)
            with self.db:
                identifier = self._insert(
                    digest(owner), digest(session) if session else None
                )
                if not legacy and config.review_mode != "stats":
                    self.db.execute(
                        "INSERT INTO review(chat,mode) VALUES(?,?)",
                        (identifier, config.review_mode),
                    )
                if legacy:
                    self._select_legacy_chat(digest(owner), identifier)
            return owner, identifier

    def _insert(self, owner: str, session_digest: str | None) -> str:
        identifier = str(uuid4())
        now = self.now()
        self.db.execute(
            """
            INSERT INTO chats(id,owner,created,updated,session,legacy)
            VALUES(?,?,?,?,?,(SELECT 0 FROM chats WHERE owner=? AND legacy IS NOT NULL LIMIT 1))
            """,
            (identifier, owner, now, now, session_digest, owner),
        )
        return identifier

    def _select_legacy_chat(self, owner: str, identifier: str) -> None:
        self.db.execute(
            "UPDATE chats SET legacy=(id=?) WHERE owner=?", (identifier, owner)
        )

    def _legacy_chat(self, visitor_id: str) -> Conversation | None:
        owner = digest(visitor_id)
        row = self.db.execute(
            "SELECT id, legacy FROM chats WHERE owner=? ORDER BY legacy DESC, rowid LIMIT 1",
            (owner,),
        ).fetchone()
        if row is None:
            raise ConversationExpired
        if row["legacy"] == 0:
            return None
        if row["legacy"] is None:
            with self.db:
                self._select_legacy_chat(owner, row["id"])
        return Conversation(self, owner, row["id"])

    def open(
        self, visitor_id: str | None, session: str | None = None
    ) -> tuple[str, Conversation]:
        with self.lock:
            if visitor_id:
                self.cleanup()
                current = self._legacy_chat(visitor_id)
                if current:
                    return visitor_id, current
            owner, identifier = self.create(visitor_id, session, legacy=True)
            if visitor_id:
                # The previous target expired while other chats survived.
                raise ConversationExpired
            return owner, Conversation(self, digest(owner), identifier)

    def previews(self, visitor_id: str | None) -> list[tuple[str, str]]:
        with self.lock:
            self.cleanup()
            chats = self._owned(visitor_id)
            if not chats:
                return []
            return self.db.execute(
                """
                SELECT id, COALESCE((
                    SELECT substr(json_extract(payload, '$.question'), 1, 72)
                    FROM turns WHERE chat=chats.id ORDER BY seq LIMIT 1
                ), 'Empty chat')
                FROM chats WHERE owner=? ORDER BY rowid DESC
                """,
                (digest(visitor_id or ""),),
            ).fetchall()

    def identifiers(self, visitor_id: str | None) -> list[str]:
        with self.lock:
            self.cleanup()
            return self._owned(visitor_id)

    def resolve(self, visitor_id: str | None, identifier: str) -> Conversation:
        with self.lock:
            if not visitor_id or identifier not in self._owned(visitor_id):
                raise KeyError(identifier)
            return Conversation(self, digest(visitor_id), identifier)

    def delete(self, visitor_id: str | None, identifier: str) -> bool:
        with self.lock, self.db:
            chat = self.resolve(visitor_id, identifier)
            self.reset.update(self.busy.intersection([identifier]))
            self.db.execute(
                "DELETE FROM chats WHERE owner=? AND id=?", (chat.owner, identifier)
            )
            return not self.db.execute(
                "SELECT 1 FROM chats WHERE owner=?", (chat.owner,)
            ).fetchone()

    def read(self, visitor_id: str | None) -> list[BaseMessage]:
        with self.lock:
            if not visitor_id:
                return []
            current = self._legacy_chat(visitor_id)
            if current is None:
                raise ConversationExpired
            return current.read()

    def has_chats(self, visitor_id: str | None) -> bool:
        with self.lock:
            return bool(
                visitor_id
                and self.db.execute(
                    "SELECT 1 FROM chats WHERE owner=?", (digest(visitor_id),)
                ).fetchone()
            )

    def forget(self, visitor_id: str) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM chats WHERE owner=?", (digest(visitor_id),))

    def clear(self, visitor_id: str | None, *, current_only: bool = False) -> bool:
        if not visitor_id:
            return False
        with self.lock:
            try:
                current = self._legacy_chat(visitor_id)
            except ConversationExpired:
                return False
            if current is None and current_only:
                return True
            ids = self._owned(visitor_id)
            target = current.id if current else ids[0]
            session = self.db.execute(
                "SELECT session FROM chats WHERE id=?", (target,)
            ).fetchone()[0]
            with self.db:
                if current_only:
                    self.db.execute("DELETE FROM chats WHERE id=?", (target,))
                else:
                    self.db.execute(
                        "DELETE FROM chats WHERE owner=?", (digest(visitor_id),)
                    )
                identifier = self._insert(digest(visitor_id), session)
                self._select_legacy_chat(digest(visitor_id), identifier)
            self.reset.update(self.busy.intersection([target] if current_only else ids))
            return True


_initialization_lock = threading.Lock()


def get_conversation_store(request: Request) -> ConversationStore:
    return application_store(request.app)


def application_store(app: FastAPI) -> ConversationStore:
    """Share state within one application, never between independent test apps."""
    with _initialization_lock:
        store = getattr(app.state, "conversations", None)
        if store is None:
            store = ConversationStore(
                max_turns=config.conversation_max_turns,
                idle_seconds=config.conversation_idle_minutes * 60,
                capacity=config.conversation_capacity,
                database=config.conversation_db,
                retention_seconds=config.conversation_retention_hours * 3600,
            )
            app.state.conversations = store
    return store
