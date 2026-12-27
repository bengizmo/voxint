"""The Celery broker as ``voxint restore`` needs it.

Reachable first, then checked for running workers, then purged. Purging drops
queued messages, which name runs in the database being replaced. In-flight
(unacknowledged) messages are not removed; stage claims make a stale delivery
a no-op, and the recovery sweep republishes what is QUEUED.

An idle Voxint holds no database connection (it connects when it has work),
so the database's session list cannot see it. A running worker does answer a
broadcast ping through the broker, which is how restore finds one. The api
and beat do not answer pings; the docs ask the operator to stop all of Voxint.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from celery import Celery

#: Seconds to wait for workers to answer a ping.
PING_SECONDS = 2.0


class CeleryQueue:
    def __init__(self, app: "Celery | None" = None, ping_seconds: float = PING_SECONDS) -> None:
        self._given = app
        self.ping_seconds = ping_seconds

    @property
    def app(self) -> "Celery":
        if self._given is not None:
            return self._given
        from voxint.worker.app import app

        return app

    def check(self) -> None:
        with self.app.connection_for_write() as conn:
            conn.ensure_connection(max_retries=1)

    def running_workers(self) -> list[str]:
        with self.app.connection_for_write() as conn:
            conn.ensure_connection(max_retries=1)
            replies = self.app.control.ping(timeout=self.ping_seconds, connection=conn)
        return sorted(name for reply in replies or [] for name in reply)

    def purge(self) -> None:
        with self.app.connection_for_write() as conn:
            conn.ensure_connection(max_retries=1)
            self.app.control.purge(connection=conn)
