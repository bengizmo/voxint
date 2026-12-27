"""The Celery broker as ``voxint restore`` needs it.

Reachable first, then checked for running Voxint workers. After a committed
restore it is purged: queued messages name runs in the database just
replaced. In-flight (unacknowledged) messages are not removed; stage claims
make a stale delivery a no-op, and the recovery sweep republishes what is
QUEUED.

An idle Voxint holds no database connection (it connects when it has work),
so the database's session list cannot see it. A running worker does answer a
broadcast through the broker, which is how restore finds one. Only workers
that run Voxint's own tasks count (every one is named ``voxint.*``), so a
worker of another Celery app sharing the Redis is not mistaken for Voxint.
Queue names would not do: a split deployment may run a worker on the default
``celery`` queue only, a name any Celery app uses. The api and beat do not
answer broadcasts; the docs ask the operator to stop all of Voxint.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from celery import Celery

#: Every task the Voxint worker app registers is named with this prefix (a
#: contract test keeps it so).
VOXINT_TASK_PREFIX = "voxint."
#: Seconds each broadcast waits for answers, and how many broadcasts to send
#: before concluding no worker runs (a busy or slow worker may miss one).
BROADCAST_SECONDS = 2.0
BROADCAST_ATTEMPTS = 3
#: A Redis that accepts the connection but never answers must not hang restore.
SOCKET_TIMEOUT_SECONDS = 5.0
_TRANSPORT_OPTIONS = {
    "socket_timeout": SOCKET_TIMEOUT_SECONDS,
    "socket_connect_timeout": SOCKET_TIMEOUT_SECONDS,
}


def voxint_workers(replies: dict[str, Any] | None) -> list[str]:
    """Worker names from a ``registered`` reply that run a Voxint task."""
    found = []
    for name, tasks in (replies or {}).items():
        if any(isinstance(t, str) and t.startswith(VOXINT_TASK_PREFIX) for t in tasks or []):
            found.append(name)
    return sorted(found)


class CeleryQueue:
    def __init__(
        self,
        app: "Celery | None" = None,
        broadcast_seconds: float = BROADCAST_SECONDS,
        attempts: int = BROADCAST_ATTEMPTS,
    ) -> None:
        self._given = app
        self.broadcast_seconds = broadcast_seconds
        self.attempts = attempts

    @property
    def app(self) -> "Celery":
        if self._given is not None:
            return self._given
        from voxint.worker.app import app

        return app

    def _connection(self) -> Any:
        conn = self.app.connection_for_write(transport_options=dict(_TRANSPORT_OPTIONS))
        conn.ensure_connection(max_retries=1)
        return conn

    def check(self) -> None:
        with self._connection():
            pass

    def running_workers(self) -> list[str]:
        with self._connection() as conn:
            for _ in range(self.attempts):
                replies = self.app.control.inspect(
                    timeout=self.broadcast_seconds, connection=conn
                ).registered()
                found = voxint_workers(replies)
                if found:
                    return found
        return []

    def purge(self) -> None:
        with self._connection() as conn:
            self.app.control.purge(connection=conn)
