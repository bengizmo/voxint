"""The broker checks ``voxint restore`` runs, against a real Redis (#872).

An idle Voxint holds no database connection, so restore finds a running one
through its worker, which answers a broadcast ping. These tests start a real
Celery worker on a throwaway Redis. They need ``VOXINT_TEST_REDIS_URL`` (a
Redis no other program uses: the tests purge it) and skip without it.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator

import pytest
from celery import Celery
from celery.contrib.testing.worker import start_worker

from voxint.backup.queue import CeleryQueue

REDIS_URL = os.environ.get("VOXINT_TEST_REDIS_URL")
pytestmark = pytest.mark.skipif(REDIS_URL is None, reason="VOXINT_TEST_REDIS_URL not set")


@pytest.fixture()
def app() -> Iterator[Celery]:
    celery = Celery("voxint-backup-queue-test", broker=REDIS_URL, backend=None)
    celery.conf.worker_hijack_root_logger = False
    celery.loader.import_module("celery.contrib.testing.tasks")  # registers celery.ping
    yield celery
    celery.close()


def test_no_worker_means_none_running(app: Celery) -> None:
    queue = CeleryQueue(app, ping_seconds=1.0)
    queue.check()
    assert queue.running_workers() == []


def test_a_running_worker_is_found(app: Celery) -> None:
    queue = CeleryQueue(app, ping_seconds=1.0)
    with start_worker(app, perform_ping_check=False, pool="solo", loglevel="WARNING"):
        deadline = time.monotonic() + 15
        workers: list[str] = []
        while not workers and time.monotonic() < deadline:
            workers = queue.running_workers()
    assert len(workers) == 1 and "@" in workers[0]


def test_purge_empties_the_queue(app: Celery) -> None:
    @app.task(name="voxint.test.noop")
    def noop() -> None:
        return None

    for _ in range(3):
        noop.delay()
    with app.connection_for_write() as conn:
        assert conn.default_channel.client.llen("celery") >= 3
    CeleryQueue(app).purge()
    with app.connection_for_write() as conn:
        assert conn.default_channel.client.llen("celery") == 0


def test_an_unreachable_broker_raises() -> None:
    dead = Celery("voxint-backup-queue-dead", broker="redis://127.0.0.1:1/0")
    from kombu.exceptions import OperationalError

    with pytest.raises(OperationalError):
        CeleryQueue(dead).running_workers()
