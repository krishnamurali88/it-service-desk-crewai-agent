"""Conversation memory: replaces AgentCore short-term memory. Redis when configured, else in-process."""

import json
import logging
import threading
import time

from .config import Settings

log = logging.getLogger(__name__)


class ConversationMemory:
    def __init__(self, settings: Settings):
        self.ttl = settings.memory_ttl_seconds
        self.max_messages = settings.memory_max_messages
        self._redis = None
        self._local: dict[str, tuple[float, list[dict]]] = {}
        self._lock = threading.Lock()
        if settings.redis_url:
            import redis

            self._redis = redis.Redis.from_url(settings.redis_url, socket_timeout=2)
            log.info("Conversation memory backend: redis")
        else:
            log.info("Conversation memory backend: in-process (not shared across replicas)")

    def history(self, session_id: str) -> list[dict]:
        if self._redis:
            try:
                raw = self._redis.get(f"itsd:{session_id}")
                return json.loads(raw) if raw else []
            except Exception:
                log.warning("Redis read failed; continuing without history", exc_info=True)
                return []
        with self._lock:
            expires, messages = self._local.get(session_id, (0, []))
            return list(messages) if expires > time.time() else []

    def append(self, session_id: str, user: str, assistant: str) -> None:
        messages = (self.history(session_id) + [
            {"role": "user", "content": user}, {"role": "assistant", "content": assistant}
        ])[-self.max_messages:]
        if self._redis:
            try:
                self._redis.setex(f"itsd:{session_id}", self.ttl, json.dumps(messages))
            except Exception:
                log.warning("Redis write failed", exc_info=True)
            return
        with self._lock:
            now = time.time()
            self._local = {k: v for k, v in self._local.items() if v[0] > now}  # drop expired
            self._local[session_id] = (now + self.ttl, messages)

    def ping(self) -> bool:
        if not self._redis:
            return True
        try:
            return bool(self._redis.ping())
        except Exception:
            return False
