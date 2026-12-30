"""Process-local visitor conversations, separate from reusable RAG resources."""

import secrets
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import monotonic
from uuid import uuid4

from fastapi import Request
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.config import config
from app.modules.messages import Turn


class ConversationReset(Exception):
    """Generation belongs to a conversation version that has been reset."""


class DuplicateMessage(Exception):
    """The conversation already accepted this client message."""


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
            with self._lock:
                self._finished = True
                self._release()

    def cancel_if_not_started(self) -> None:
        """Cancelled scheduling must not release a still-running inference."""
        with self._lock:
            if not self._started and not self._finished:
                self._finished = True
                self._release()


class Conversation:
    """Own the completed turns of one visitor's conversation."""

    def __init__(self, *, max_turns: int, idle_seconds: int) -> None:
        self._max_turns = max_turns
        self._idle_seconds = idle_seconds
        self._last_activity = monotonic()
        self._expired = False
        self._retired = False
        self._turns: list[tuple[str, Turn]] = []
        self._accepted: set[str] = set()
        self._revision = 0
        self._lock = threading.Lock()
        self._generation_lock = threading.Lock()

    def reserve_generation(self, client_message_id: str | None = None) -> Generation:
        """Reject overlap and pin the context before waiting for a worker."""
        if not self._generation_lock.acquire(blocking=False):
            raise ConversationBusy
        try:
            with self._lock:
                self._require_active()
                if client_message_id in self._accepted:
                    raise DuplicateMessage
                revision, first_turn = self._revision, not self._turns
            return Generation(
                revision, self._generation_lock.release, first_turn=first_turn
            )
        except BaseException:
            self._generation_lock.release()
            raise

    def snapshot(
        self, *, expected_revision: int | None = None
    ) -> tuple[int, list[BaseMessage]]:
        with self._lock:
            self._require_active()
            if expected_revision is not None and expected_revision != self._revision:
                raise ConversationReset
            return self._revision, self._history()

    def prepare(self) -> None:
        """Check expiry without treating cookie preparation as activity."""
        with self._lock:
            self._require_active()

    def _history(self) -> list[BaseMessage]:
        history: list[BaseMessage] = []
        for query, turn in self._turns:
            history.extend([HumanMessage(content=query), AIMessage(content=turn.text)])
        return history

    def transcript(self) -> list[Turn]:
        with self._lock:
            self._expire_if_idle()
            if self._expired:
                raise ConversationExpired
            return [turn for _, turn in self._turns]

    def read(self) -> list[BaseMessage]:
        with self._lock:
            self._expire_if_idle()
            if self._expired:
                raise ConversationExpired
            return self._history()

    def _expire_if_idle(self) -> None:
        """Caller holds the state lock; expiration invalidates pending snapshots."""
        if (
            not self._expired
            and monotonic() - self._last_activity >= self._idle_seconds
        ):
            self._revision += 1
            self._turns.clear()
            self._accepted.clear()
            self._expired = True

    def _require_active(self) -> None:
        if self._retired:
            raise ConversationExpired
        self._expire_if_idle()
        if self._expired:
            # Report once on an active request, never silently retry inference.
            self._expired = False
            self._last_activity = monotonic()
            raise ConversationExpired

    def retire_if_idle(self) -> bool:
        """Invalidate abandoned state permanently before releasing its slot."""
        with self._lock:
            self._expire_if_idle()
            if self._expired:
                self._retired = True
            return self._retired

    def append_turn(self, query: str, turn: Turn, *, revision: int) -> None:
        with self._lock:
            self._require_active()
            if revision != self._revision:
                raise ConversationReset
            if turn.client_message_id:
                self._accepted.add(turn.client_message_id)
            self._turns.append((query, turn))
            self._turns = self._turns[-self._max_turns :]
            self._last_activity = monotonic()

    def clear(self) -> None:
        with self._lock:
            self._revision += 1
            self._turns.clear()
            self._accepted.clear()
            self._expired = False
            self._last_activity = monotonic()


class ConversationStore:
    """Resolve only server-issued visitor identifiers to conversation state."""

    def __init__(self, *, max_turns: int, idle_seconds: int, capacity: int) -> None:
        self._capacity = capacity
        self._max_turns = max_turns
        self._idle_seconds = idle_seconds
        self._visitors: dict[str, dict[str, Conversation]] = {}
        self._lock = threading.Lock()

    def _owned(self, visitor_id: str | None) -> dict[str, Conversation]:
        if visitor_id is None:
            return {}
        if visitor_id not in self._visitors:
            raise ConversationExpired
        return self._visitors[visitor_id]

    @staticmethod
    def _prune(chats: dict[str, Conversation]) -> None:
        for identifier, chat in list(chats.items()):
            if chat.retire_if_idle():
                del chats[identifier]

    def _create(self, visitor_id: str | None) -> tuple[str, str, Conversation]:
        owned = self._owned(visitor_id)
        for key, chats in list(self._visitors.items()):
            self._prune(chats)
            if not chats:
                del self._visitors[key]
        if sum(map(len, self._visitors.values())) >= self._capacity:
            raise ConversationCapacity
        visitor_id = visitor_id or secrets.token_urlsafe(32)
        identifier = str(uuid4())
        conversation = Conversation(
            max_turns=self._max_turns, idle_seconds=self._idle_seconds
        )
        owned[identifier] = conversation
        self._visitors[visitor_id] = owned
        return visitor_id, identifier, conversation

    def create(self, visitor_id: str | None) -> tuple[str, str]:
        # The visitor cookie is issued separately from the public identifier.
        with self._lock:
            owner, identifier, _ = self._create(visitor_id)
            return owner, identifier

    def open(self, visitor_id: str | None) -> tuple[str, Conversation]:
        with self._lock:
            owned = self._owned(visitor_id)
            if visitor_id and owned:
                return visitor_id, next(iter(owned.values()))
            visitor_id, _, conversation = self._create(visitor_id)
            return visitor_id, conversation

    def identifiers(self, visitor_id: str | None) -> list[str]:
        with self._lock:
            owned = self._owned(visitor_id)
            self._prune(owned)
            if visitor_id and not owned:
                del self._visitors[visitor_id]
                raise ConversationExpired
            return list(owned)

    def resolve(self, visitor_id: str | None, identifier: str) -> Conversation:
        with self._lock:
            return self._owned(visitor_id)[identifier]

    def delete(self, visitor_id: str | None, identifier: str) -> bool:
        with self._lock:
            owned = self._owned(visitor_id)
            owned.pop(identifier).clear()
            if not owned and visitor_id:
                del self._visitors[visitor_id]
            return not owned

    def read(self, visitor_id: str | None) -> list[BaseMessage]:
        """Read existing context without allocating or refreshing a session."""
        with self._lock:
            owned = self._owned(visitor_id)
            return next(iter(owned.values())).read() if owned else []

    def clear(self, visitor_id: str | None, *, current_only: bool = False) -> bool:
        """Invalidate all contexts when the visitor's identity changes."""
        with self._lock:
            owned = self._visitors.get(visitor_id) if visitor_id else None
            if not visitor_id or not owned:
                return False
            first = owned.pop(next(iter(owned)))
            first.clear()
            if not current_only:
                for conversation in owned.values():
                    conversation.clear()
                owned.clear()
            self._visitors[visitor_id] = {str(uuid4()): first, **owned}
            return True


_initialization_lock = threading.Lock()


def get_conversation_store(request: Request) -> ConversationStore:
    """Share state within one application, never between independent test apps."""
    with _initialization_lock:
        store = getattr(request.app.state, "conversations", None)
        if store is None:
            store = ConversationStore(
                max_turns=config.conversation_max_turns,
                idle_seconds=config.conversation_idle_minutes * 60,
                capacity=config.conversation_capacity,
            )
            request.app.state.conversations = store
    return store
