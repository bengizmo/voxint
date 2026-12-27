"""The broker checks ``voxint restore`` runs (#872).

An idle Voxint holds no database connection, so restore finds a running one
through its worker, which answers a broadcast. Most tests start a real Celery
worker on a throwaway Redis. They need ``VOXINT_TEST_REDIS_URL`` (a Redis no
other program uses: the tests purge it) and skip without it. The silent-Redis
test needs no Redis.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Iterator

import pytest
from celery import Celery
from celery.contrib.testing.worker import start_worker
from kombu.exceptions import OperationalError

from voxint.backup.queue import CeleryQueue

REDIS_URL = os.environ.get("VOXINT_TEST_REDIS_URL")
needs_redis = pytest.mark.skipif(REDIS_URL is None, reason="VOXINT_TEST_REDIS_URL not set")


def _app(name: str, task: str) -> Celery:
    celery = Celery(name, broker=REDIS_URL, backend=None)
    celery.conf.worker_hijack_root_logger = False
    celery.loader.import_module("celery.contrib.testing.tasks")  # registers celery.ping

    @celery.task(name=task, shared=False)  # shared tasks would join every app
    def noop() -> None:
        return None

    return celery


@pytest.fixture()
def app() -> Iterator[Celery]:
    celery = _app("voxint-backup-queue-test", "voxint.test.noop")  # a Voxint-named task
    yield celery
    celery.close()


def _wait_for_workers(queue: CeleryQueue, seconds: float = 15.0) -> list[str]:
    deadline = time.monotonic() + seconds
    workers: list[str] = []
    while not workers and time.monotonic() < deadline:
        workers = queue.running_workers()
    return workers


@needs_redis
def test_no_worker_means_none_running(app: Celery) -> None:
    queue = CeleryQueue(app, broadcast_seconds=0.5, attempts=2)
    queue.check()
    started = time.monotonic()
    assert queue.running_workers() == []
    assert time.monotonic() - started >= 1.0  # it asked more than once


@needs_redis
def test_a_running_voxint_worker_is_found(app: Celery) -> None:
    queue = CeleryQueue(app, broadcast_seconds=1.0)
    with start_worker(app, perform_ping_check=False, pool="solo", loglevel="WARNING"):
        workers = _wait_for_workers(queue)
    assert len(workers) == 1 and "@" in workers[0]


@needs_redis
def test_a_worker_of_another_app_is_not_voxint(app: Celery) -> None:
    # Same default "celery" queue, but none of Voxint's tasks.
    other = _app("someone-elses-app", "emails.send")
    # Voxint's tasks are shared_task: in a process that imported them (another
    # test did) they join every app. A real other app runs in its own process.
    other.finalize()
    for name in [t for t in other.tasks if t.startswith("voxint.")]:
        del other.tasks[name]
    try:
        with start_worker(other, perform_ping_check=False, pool="solo", loglevel="WARNING"):
            time.sleep(2.0)  # let it come up and listen
            assert CeleryQueue(app, broadcast_seconds=1.0, attempts=2).running_workers() == []
    finally:
        other.close()


@needs_redis
def test_purge_empties_the_queue(app: Celery) -> None:
    for _ in range(3):
        app.tasks["voxint.test.noop"].delay()
    with app.connection_for_write() as conn:
        assert conn.default_channel.client.llen("celery") >= 3
    CeleryQueue(app).purge()
    with app.connection_for_write() as conn:
        assert conn.default_channel.client.llen("celery") == 0


def test_an_unreachable_broker_raises() -> None:
    dead = Celery("voxint-backup-queue-dead", broker="redis://127.0.0.1:1/0")
    with pytest.raises(OperationalError):
        CeleryQueue(dead).running_workers()


def test_a_redis_that_never_answers_does_not_hang() -> None:
    # Accepts the connection, then says nothing (a paused container).
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    held: list[socket.socket] = []
    stop = threading.Event()

    def accept() -> None:
        server.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = server.accept()
                held.append(conn)
            except OSError:
                continue

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    silent = Celery(
        "voxint-backup-queue-silent", broker=f"redis://127.0.0.1:{server.getsockname()[1]}/0"
    )
    started = time.monotonic()
    try:
        with pytest.raises(Exception) as exc:
            CeleryQueue(silent).check()
    finally:
        stop.set()
        thread.join()
        for conn in held:
            conn.close()
        server.close()
    assert time.monotonic() - started < 30
    assert exc.value is not None
