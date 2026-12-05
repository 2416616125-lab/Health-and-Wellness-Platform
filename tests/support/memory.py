from copy import deepcopy
from threading import Lock

from health_qa.application.consultation_memory import IDLE_SECONDS


class MemoryStore:
    """In-memory session store with a clock that unit tests can advance."""

    health_status = "ready"

    def __init__(self):
        self.sessions = {}
        self.now = 0
        self._lock = Lock()

    def update(self, session_id, change):
        with self._lock:
            expiry, session = self.sessions.get(session_id, (0, None))
            updated = change(deepcopy(session) if expiry > self.now else None)
            if updated is not None:
                self.sessions[session_id] = (self.now + IDLE_SECONDS, deepcopy(updated))
            return updated

    def discard(self, session_id):
        with self._lock:
            self.sessions.pop(session_id, None)

    def close(self):
        pass
