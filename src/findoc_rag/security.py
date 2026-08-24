"""Small, explicit perimeter controls for the bundled single-node API."""

from __future__ import annotations

import hashlib
import hmac
from collections import defaultdict, deque
from dataclasses import dataclass
from threading import RLock
from time import monotonic

from findoc_rag.config import SecuritySettings


@dataclass(frozen=True)
class AuthenticationResult:
    tenant_id: str


class ApiKeyAuthenticator:
    def __init__(self, settings: SecuritySettings) -> None:
        self.settings = settings

    def authenticate(self, authorization: str | None) -> AuthenticationResult | None:
        if not self.settings.enabled:
            return AuthenticationResult(tenant_id="local")
        if authorization is None or not authorization.startswith("Bearer "):
            return None
        secret = authorization.removeprefix("Bearer ").strip()
        if not secret or len(secret) > 512:
            return None
        supplied = hashlib.sha256(secret.encode("utf-8")).hexdigest()
        for tenant_id, expected in self.settings.api_key_sha256_by_tenant.items():
            if hmac.compare_digest(supplied, expected):
                return AuthenticationResult(tenant_id=tenant_id)
        return None


class SlidingWindowRateLimiter:
    """Process-local limiter; deployments with replicas still need an edge limiter."""

    def __init__(self, requests_per_minute: int) -> None:
        self.limit = requests_per_minute
        self.window_seconds = 60.0
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = RLock()

    def allow(self, identity: str, *, now: float | None = None) -> tuple[bool, int]:
        timestamp = monotonic() if now is None else now
        cutoff = timestamp - self.window_seconds
        with self._lock:
            events = self._events[identity]
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                retry_after = max(1, int(self.window_seconds - (timestamp - events[0])))
                return False, retry_after
            events.append(timestamp)
            return True, 0
