"""Job workers stop on a recording trashed after enqueue (#903).

Every worker that sends a run's text (or audio) to the language model or a
model service checks, in its claim and right before each call, that the run's
recording is still shown. A hidden one ends the job CANCELLED with the stored
reason and makes no further call; a failure verdict reached after the trash
resolves the same way, and the success stamp refuses a hidden recording. A
shown recording still processes. Trashing does not touch the job rows, so a
recording restored before the worker reaches its job just runs.
"""

import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_cleanup_jobs import FakeCleanupLLM
from tests.integration.test_cleanup_writer import seed as seed_cleanup_run
from tests.integration.test_run_assets import SUMMARY_BODY
from tests.integration.test_run_assets import FakeLLM as FakeAssetLLM
from tests.integration.test_run_assets import make_settings as asset_settings
from tests.integration.test_translation_jobs import FakeLLM as FakeTranslationLLM
from tests.integration.test_translation_jobs import make_settings, seed_run
from tests.integration.test_web_researcher import _ruled_recording, research_settings, seed_speaker
from tests.unit.test_research_agent import (
    ACTION_READ,
    ACTION_SEARCH,
    CLAIM_OK,
    PAGE_TEXT,
    PUBLIC_A,
    SEARCH_RESULT,
    FakeProvider,
    conclude,
    page_factory,
    resolver_map,
)
from tests.unit.test_research_agent import FakeLLM as FakeResearchLLM
from voxint.adjudication.review_scope import JOB_MEDIA_HIDDEN_REASON, any_run_hidden
from voxint.clients.llm import ChatMessage, LLMError
from voxint.db.models import (
    CleanupJob,
    CleanupJobStatus,
    DiarizationTurn,
    EnrichmentProducerRun,
    MediaItem,
    PipelineRun,
    ResearchJob,
    ResearchJobStatus,
    RunAssetJob,
    RunAssetJobStatus,
    RunAssetKind,
    SynthdetectJob,
    SynthdetectJobStatus,
    SynthdetectScore,
    TranslationJob,
    TranslationJobStatus,
)
from voxint.enrichment import asset_jobs, cleanup_jobs, research_jobs, translation_jobs
from voxint.enrichment.cleanups import current_cleanup
from voxint.enrichment.run_assets import latest_assets
from voxint.enrichment.translations import current_translation
from voxint.plugins.synthdetect import jobs as synthdetect_jobs

TRASHED = JOB_MEDIA_HIDDEN_REASON


def _hide(session_factory: sessionmaker[Session], run_id: uuid.UUID) -> None:
    """Trash the run's recording from another session."""
    now = datetime.now(UTC)
    with session_factory() as session:
        media_id = session.execute(
            select(PipelineRun.media_item_id).where(PipelineRun.id == run_id)
        ).scalar_one()
        session.execute(
            update(MediaItem)
            .where(MediaItem.id == media_id)
            .values(trashed_at=now)
        )
        session.commit()


def _get(session_factory: sessionmaker[Session], model: type[Any], job_id: uuid.UUID) -> Any:
    with session_factory() as session:
        row = session.get(model, job_id)
        assert row is not None
        session.expunge(row)
        return row


def test_any_run_hidden_reads_the_trash(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        run_id = seed_run(session)
        other = seed_run(session)
        assert not any_run_hidden(session, [run_id, other, None])
        assert not any_run_hidden(session, [])
    _hide(session_factory, run_id)
    with session_factory() as session:
        assert any_run_hidden(session, [other, run_id])
        assert not any_run_hidden(session, [other])


# ------------------------------------------------------------------ clean-up


def _cleanup_job(session_factory: sessionmaker[Session], run_id: uuid.UUID) -> uuid.UUID:
    with session_factory() as session:
        job, _ = cleanup_jobs.create_job(
            session, pipeline_run_id=run_id, settings=make_settings()
        )
        assert job is not None
        session.commit()
        return job.id


class TestCleanup:
    def test_trashed_after_queueing_makes_no_call(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_cleanup_run(session)
        job_id = _cleanup_job(session_factory, run_id)
        _hide(session_factory, run_id)
        llm = FakeCleanupLLM()
        cleanup_jobs.execute_job(session_factory, job_id, settings=make_settings(), llm=llm)
        assert llm.calls == 0
        row = _get(session_factory, CleanupJob, job_id)
        assert row.status == CleanupJobStatus.CANCELLED.value
        assert row.error == TRASHED and row.cleanup_id is None

    def test_trashed_mid_job_stops_at_the_next_call(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_cleanup_run(session)
        job_id = _cleanup_job(session_factory, run_id)
        llm = FakeCleanupLLM(on_call=lambda _call: _hide(session_factory, run_id))
        cleanup_jobs.execute_job(
            session_factory, job_id, settings=make_settings(llm_batch_max_segments=1), llm=llm
        )
        assert llm.calls == 1
        row = _get(session_factory, CleanupJob, job_id)
        assert row.status == CleanupJobStatus.CANCELLED.value and row.error == TRASHED
        with session_factory() as session:
            assert current_cleanup(session, run_id) is None

    def test_a_trash_racing_the_success_stamp_keeps_nothing(
        self, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with session_factory() as session:
            run_id = seed_cleanup_run(session)
        job_id = _cleanup_job(session_factory, run_id)
        real = cleanup_jobs.record_cleanup

        def trash_then_record(*args: Any, **kwargs: Any) -> Any:
            _hide(session_factory, run_id)
            return real(*args, **kwargs)

        monkeypatch.setattr(cleanup_jobs, "record_cleanup", trash_then_record)
        cleanup_jobs.execute_job(
            session_factory, job_id, settings=make_settings(), llm=FakeCleanupLLM()
        )
        row = _get(session_factory, CleanupJob, job_id)
        assert row.status == CleanupJobStatus.CANCELLED.value and row.error == TRASHED
        with session_factory() as session:
            assert current_cleanup(session, run_id) is None

    def test_a_plain_cancel_stores_no_reason(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_cleanup_run(session)
        job_id = _cleanup_job(session_factory, run_id)

        def cancel(_call: int) -> None:
            with session_factory() as inner:
                assert cleanup_jobs.request_cancel(inner, job_id)
                inner.commit()

        cleanup_jobs.execute_job(
            session_factory,
            job_id,
            settings=make_settings(llm_batch_max_segments=1),
            llm=FakeCleanupLLM(on_call=cancel),
        )
        row = _get(session_factory, CleanupJob, job_id)
        assert row.status == CleanupJobStatus.CANCELLED.value and row.error is None

    def test_shown_recording_still_processes(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_cleanup_run(session)
        job_id = _cleanup_job(session_factory, run_id)
        llm = FakeCleanupLLM()
        cleanup_jobs.execute_job(session_factory, job_id, settings=make_settings(), llm=llm)
        assert llm.calls >= 1
        row = _get(session_factory, CleanupJob, job_id)
        assert row.status == CleanupJobStatus.SUCCEEDED.value and row.error is None


# ------------------------------------------------------------------ translation


def _translation_job(session_factory: sessionmaker[Session], run_id: uuid.UUID) -> uuid.UUID:
    with session_factory() as session:
        job, _ = translation_jobs.create_job(
            session, pipeline_run_id=run_id, target_language="es", settings=make_settings()
        )
        assert job is not None
        session.commit()
        return job.id


class TestTranslation:
    def test_trashed_after_queueing_makes_no_call(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        job_id = _translation_job(session_factory, run_id)
        _hide(session_factory, run_id)
        llm = FakeTranslationLLM()
        translation_jobs.execute_job(session_factory, job_id, settings=make_settings(), llm=llm)
        assert llm.calls == 0
        row = _get(session_factory, TranslationJob, job_id)
        assert row.status == TranslationJobStatus.CANCELLED.value
        assert row.error == TRASHED and row.translation_id is None

    def test_trashed_mid_job_stops_at_the_next_call(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        job_id = _translation_job(session_factory, run_id)
        llm = FakeTranslationLLM(on_first_call=lambda: _hide(session_factory, run_id))
        translation_jobs.execute_job(
            session_factory, job_id, settings=make_settings(llm_batch_max_segments=1), llm=llm
        )
        assert llm.calls == 1
        row = _get(session_factory, TranslationJob, job_id)
        assert row.status == TranslationJobStatus.CANCELLED.value and row.error == TRASHED
        with session_factory() as session:
            assert current_translation(session, run_id, "es") is None

    def test_a_failure_after_a_trash_resolves_cancelled(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session, texts=("Hello there.",))
        job_id = _translation_job(session_factory, run_id)
        llm = FakeTranslationLLM(
            bodies=[LLMError("boom")], on_first_call=lambda: _hide(session_factory, run_id)
        )
        translation_jobs.execute_job(
            session_factory, job_id, settings=make_settings(llm_attempts_per_batch=1), llm=llm
        )
        assert llm.calls == 1
        row = _get(session_factory, TranslationJob, job_id)
        assert row.status == TranslationJobStatus.CANCELLED.value and row.error == TRASHED

    def test_a_retry_after_a_trash_is_not_sent(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session, texts=("Hello there.",))
        job_id = _translation_job(session_factory, run_id)
        llm = FakeTranslationLLM(
            bodies=[LLMError("boom")], on_first_call=lambda: _hide(session_factory, run_id)
        )
        translation_jobs.execute_job(
            session_factory, job_id, settings=make_settings(llm_attempts_per_batch=2), llm=llm
        )
        assert llm.calls == 1
        row = _get(session_factory, TranslationJob, job_id)
        assert row.status == TranslationJobStatus.CANCELLED.value and row.error == TRASHED

    def test_shown_recording_still_processes(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        job_id = _translation_job(session_factory, run_id)
        llm = FakeTranslationLLM()
        translation_jobs.execute_job(session_factory, job_id, settings=make_settings(), llm=llm)
        assert llm.calls >= 1
        row = _get(session_factory, TranslationJob, job_id)
        assert row.status == TranslationJobStatus.SUCCEEDED.value


# ------------------------------------------------------------------ run assets


class _TrashingAssetLLM(FakeAssetLLM):
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        run_id: uuid.UUID,
        bodies: Sequence[object] = (SUMMARY_BODY,),
    ) -> None:
        super().__init__(bodies)
        self._hide = lambda: _hide(session_factory, run_id)

    def chat_json(self, messages: object) -> dict[str, object]:
        self._hide()
        return super().chat_json(messages)


def _asset_job(session_factory: sessionmaker[Session], run_id: uuid.UUID) -> uuid.UUID:
    with session_factory() as session:
        created, _ = asset_jobs.create_jobs(
            session,
            pipeline_run_id=run_id,
            kinds=(RunAssetKind.SUMMARY,),
            settings=asset_settings(),
        )
        session.commit()
        return created[0].id


class TestRunAssets:
    def test_trashed_after_queueing_makes_no_call(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        job_id = _asset_job(session_factory, run_id)
        _hide(session_factory, run_id)
        llm = FakeAssetLLM([SUMMARY_BODY])
        asset_jobs.execute_job(session_factory, job_id, settings=asset_settings(), llm=llm)
        assert llm.calls == 0
        row = _get(session_factory, RunAssetJob, job_id)
        assert row.status == RunAssetJobStatus.CANCELLED.value
        assert row.error == TRASHED and row.asset_id is None

    def test_trashed_during_the_call_keeps_no_asset(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        job_id = _asset_job(session_factory, run_id)
        llm = _TrashingAssetLLM(session_factory, run_id)
        asset_jobs.execute_job(session_factory, job_id, settings=asset_settings(), llm=llm)
        assert llm.calls == 1
        row = _get(session_factory, RunAssetJob, job_id)
        assert row.status == RunAssetJobStatus.CANCELLED.value and row.error == TRASHED
        with session_factory() as session:
            assert latest_assets(session, run_id) == {}

    def test_trashed_while_the_source_loads_makes_no_call(
        self, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        job_id = _asset_job(session_factory, run_id)
        real = asset_jobs.load_source

        def load_then_trash(*args: Any, **kwargs: Any) -> Any:
            source = real(*args, **kwargs)
            _hide(session_factory, run_id)
            return source

        monkeypatch.setattr(asset_jobs, "load_source", load_then_trash)
        llm = FakeAssetLLM([SUMMARY_BODY])
        asset_jobs.execute_job(session_factory, job_id, settings=asset_settings(), llm=llm)
        assert llm.calls == 0
        row = _get(session_factory, RunAssetJob, job_id)
        assert row.status == RunAssetJobStatus.CANCELLED.value and row.error == TRASHED

    def test_a_failure_after_a_trash_resolves_cancelled(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        job_id = _asset_job(session_factory, run_id)
        llm = _TrashingAssetLLM(session_factory, run_id, bodies=[LLMError("boom")])
        asset_jobs.execute_job(session_factory, job_id, settings=asset_settings(), llm=llm)
        assert llm.calls == 1
        row = _get(session_factory, RunAssetJob, job_id)
        assert row.status == RunAssetJobStatus.CANCELLED.value and row.error == TRASHED

    def test_shown_recording_still_processes(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        job_id = _asset_job(session_factory, run_id)
        llm = FakeAssetLLM([SUMMARY_BODY])
        asset_jobs.execute_job(session_factory, job_id, settings=asset_settings(), llm=llm)
        assert llm.calls == 1
        row = _get(session_factory, RunAssetJob, job_id)
        assert row.status == RunAssetJobStatus.SUCCEEDED.value


# ------------------------------------------------------------------ research


class _TrashingResearchLLM(FakeResearchLLM):
    """Trashes ``run_id``'s recording during each call, then replies."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        run_id: uuid.UUID,
        replies: Sequence[dict[str, object]] = (ACTION_SEARCH, ACTION_READ, conclude(CLAIM_OK)),
    ) -> None:
        super().__init__(list(replies))
        self._hide = lambda: _hide(session_factory, run_id)

    def chat_json(self, messages: Sequence[ChatMessage]) -> dict[str, object]:
        self._hide()
        return super().chat_json(messages)


class _TrashingProvider(FakeProvider):
    """Trashes ``run_id``'s recording during its first search."""

    def __init__(self, session_factory: sessionmaker[Session], run_id: uuid.UUID) -> None:
        super().__init__([SEARCH_RESULT])
        self._hide = lambda: _hide(session_factory, run_id)

    def search(self, query: str, *, max_results: int) -> list[Any]:
        if not self.queries:
            self._hide()
        return super().search(query, max_results=max_results)


def _research(
    session_factory: sessionmaker[Session],
    run_id: uuid.UUID | None,
    speaker_id: uuid.UUID | None = None,
) -> uuid.UUID:
    settings = research_settings()
    speaker_id = speaker_id or seed_speaker(session_factory)
    with session_factory() as session:
        job = research_jobs.create_job(
            session, speaker_id=speaker_id, settings=settings, pipeline_run_id=run_id
        )
        job_id = job.id
        session.commit()
    return job_id


def _run_research(
    session_factory: sessionmaker[Session],
    job_id: uuid.UUID,
    llm: FakeResearchLLM,
    provider: FakeProvider,
    fetched: list[str] | None = None,
) -> None:
    research_jobs.execute_job(
        session_factory,
        job_id,
        settings=research_settings(),
        llm=llm,
        search_provider=provider,
        read_client_factory=page_factory(PAGE_TEXT, [] if fetched is None else fetched),
        read_resolver=resolver_map({"example.com": [PUBLIC_A]}),
    )


def _producer_runs(session_factory: sessionmaker[Session]) -> list[EnrichmentProducerRun]:
    with session_factory() as session:
        return list(
            session.execute(
                select(EnrichmentProducerRun).where(
                    EnrichmentProducerRun.producer == "web_researcher"
                )
            ).scalars()
        )


class TestResearch:
    def test_trashed_after_queueing_makes_no_call(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        llm, provider = FakeResearchLLM([]), FakeProvider([SEARCH_RESULT])
        job_id = _research(session_factory, run_id)
        _hide(session_factory, run_id)
        _run_research(session_factory, job_id, llm, provider)
        assert llm.transcripts == [] and provider.queries == []
        row = _get(session_factory, ResearchJob, job_id)
        assert row.status == ResearchJobStatus.CANCELLED.value and row.error == TRASHED
        assert _producer_runs(session_factory) == []

    def test_trashed_mid_job_stops_before_the_next_round(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        llm, provider = _TrashingResearchLLM(session_factory, run_id), FakeProvider(
            [SEARCH_RESULT]
        )
        job_id = _research(session_factory, run_id)
        _run_research(session_factory, job_id, llm, provider)
        assert len(llm.transcripts) == 1
        row = _get(session_factory, ResearchJob, job_id)
        assert row.status == ResearchJobStatus.CANCELLED.value and row.error == TRASHED
        assert _producer_runs(session_factory) == []

    def test_a_trash_before_the_repair_retry_sends_no_repair(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        llm = _TrashingResearchLLM(session_factory, run_id, replies=[{"bogus": True}])
        provider = FakeProvider([SEARCH_RESULT])
        job_id = _research(session_factory, run_id)
        _run_research(session_factory, job_id, llm, provider)
        assert len(llm.transcripts) == 1 and provider.queries == []
        row = _get(session_factory, ResearchJob, job_id)
        assert row.status == ResearchJobStatus.CANCELLED.value and row.error == TRASHED

    def test_a_trash_between_two_actions_stops_the_second(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        two_searches: dict[str, object] = {
            "actions": [
                {"tool": "web_search", "query": "Jane Doe Building Podcast"},
                {"tool": "web_search", "query": "Jane Doe Acme"},
            ]
        }
        llm = FakeResearchLLM([two_searches])
        provider = _TrashingProvider(session_factory, run_id)
        fetched: list[str] = []
        job_id = _research(session_factory, run_id)
        _run_research(session_factory, job_id, llm, provider, fetched)
        assert provider.queries == ["Jane Doe Building Podcast"]
        assert len(llm.transcripts) == 1 and fetched == []
        row = _get(session_factory, ResearchJob, job_id)
        assert row.status == ResearchJobStatus.CANCELLED.value and row.error == TRASHED
        assert _producer_runs(session_factory) == []

    def test_a_speaker_page_job_stops_when_a_seed_recording_is_trashed(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        speaker_id = seed_speaker(session_factory)
        with session_factory() as session:
            seed_run_id, _ = _ruled_recording(
                session, speaker_id, "Building Podcast", {"S0": "Jane"}
            )
            session.commit()
        llm = _TrashingResearchLLM(session_factory, seed_run_id)
        provider = FakeProvider([SEARCH_RESULT])
        job_id = _research(session_factory, None, speaker_id)
        _run_research(session_factory, job_id, llm, provider)
        # The first reply was in flight when the trash landed: its search is
        # never run, and no second request goes out.
        assert "Building Podcast" in str(llm.transcripts[0])
        assert len(llm.transcripts) == 1 and provider.queries == []
        row = _get(session_factory, ResearchJob, job_id)
        assert row.pipeline_run_id is None
        assert row.status == ResearchJobStatus.CANCELLED.value and row.error == TRASHED
        assert _producer_runs(session_factory) == []

    def test_shown_recording_still_processes(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        with session_factory() as session:
            run_id = seed_run(session)
        llm = FakeResearchLLM([ACTION_SEARCH, ACTION_READ, conclude(CLAIM_OK)])
        provider = FakeProvider([SEARCH_RESULT])
        job_id = _research(session_factory, run_id)
        _run_research(session_factory, job_id, llm, provider)
        assert len(llm.transcripts) == 3
        row = _get(session_factory, ResearchJob, job_id)
        assert row.status == ResearchJobStatus.SUCCEEDED.value and row.error is None


# ------------------------------------------------------------------ synthdetect


class _RecordingSynthdetectClient:
    calls: ClassVar[list[tuple[str, list[dict[str, float]]]]] = []
    on_score: ClassVar[Callable[[], None] | None] = None

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    def score(self, path: str, intervals: list[dict[str, float]]) -> dict[str, object]:
        type(self).calls.append((path, intervals))
        if type(self).on_score is not None:
            type(self).on_score()
        return {"results": [{"raw_score": 0.0, "window_count": 1} for _ in intervals]}


@pytest.fixture
def synthdetect_client(monkeypatch: pytest.MonkeyPatch) -> type[_RecordingSynthdetectClient]:
    _RecordingSynthdetectClient.calls = []
    _RecordingSynthdetectClient.on_score = None
    monkeypatch.setattr(synthdetect_jobs, "HttpSynthdetectClient", _RecordingSynthdetectClient)
    return _RecordingSynthdetectClient


def _synthdetect_job(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    *,
    on_audio: Any = None,
) -> tuple[uuid.UUID, uuid.UUID]:
    with session_factory() as session:
        run_id = seed_run(session)
        session.add(
            DiarizationTurn(
                pipeline_run_id=run_id,
                turn_index=0,
                start_seconds=0.0,
                end_seconds=5.0,
                label="S0",
                skip_reason="test",
            )
        )
        job, _ = synthdetect_jobs.create_job(session, run_id, settings=make_settings())
        assert job is not None
        session.commit()
        job_id = job.id

    def descriptor(*_args: object, **_kwargs: object) -> SimpleNamespace:
        if on_audio is not None:
            on_audio()
        return SimpleNamespace(reclaimed=False, media_relative_path="processed/a.wav")

    monkeypatch.setattr("voxint.plugins.media.run_audio_descriptor", descriptor)
    return run_id, job_id


class TestSynthdetect:
    def test_trashed_after_queueing_makes_no_call(
        self,
        session_factory: sessionmaker[Session],
        monkeypatch: pytest.MonkeyPatch,
        synthdetect_client: type[_RecordingSynthdetectClient],
    ) -> None:
        run_id, job_id = _synthdetect_job(session_factory, monkeypatch)
        _hide(session_factory, run_id)
        synthdetect_jobs.execute_job(
            session_factory, job_id, settings=make_settings(synthdetect_enabled=True)
        )
        assert synthdetect_client.calls == []
        row = _get(session_factory, SynthdetectJob, job_id)
        assert row.status == SynthdetectJobStatus.CANCELLED.value and row.error == TRASHED

    def test_trashed_after_claim_stops_before_the_call(
        self,
        session_factory: sessionmaker[Session],
        monkeypatch: pytest.MonkeyPatch,
        synthdetect_client: type[_RecordingSynthdetectClient],
    ) -> None:
        holder: dict[str, uuid.UUID] = {}
        run_id, job_id = _synthdetect_job(
            session_factory, monkeypatch, on_audio=lambda: _hide(session_factory, holder["run"])
        )
        holder["run"] = run_id
        synthdetect_jobs.execute_job(
            session_factory, job_id, settings=make_settings(synthdetect_enabled=True)
        )
        assert synthdetect_client.calls == []
        row = _get(session_factory, SynthdetectJob, job_id)
        assert row.status == SynthdetectJobStatus.CANCELLED.value and row.error == TRASHED

    def test_trashed_during_scoring_keeps_no_scores(
        self,
        session_factory: sessionmaker[Session],
        monkeypatch: pytest.MonkeyPatch,
        synthdetect_client: type[_RecordingSynthdetectClient],
    ) -> None:
        run_id, job_id = _synthdetect_job(session_factory, monkeypatch)
        synthdetect_client.on_score = lambda: _hide(session_factory, run_id)
        synthdetect_jobs.execute_job(
            session_factory, job_id, settings=make_settings(synthdetect_enabled=True)
        )
        assert len(synthdetect_client.calls) == 1
        row = _get(session_factory, SynthdetectJob, job_id)
        assert row.status == SynthdetectJobStatus.CANCELLED.value and row.error == TRASHED
        with session_factory() as session:
            assert session.execute(select(SynthdetectScore)).scalars().all() == []

    def test_shown_recording_still_processes(
        self,
        session_factory: sessionmaker[Session],
        monkeypatch: pytest.MonkeyPatch,
        synthdetect_client: type[_RecordingSynthdetectClient],
    ) -> None:
        _run_id, job_id = _synthdetect_job(session_factory, monkeypatch)
        synthdetect_jobs.execute_job(
            session_factory, job_id, settings=make_settings(synthdetect_enabled=True)
        )
        assert len(synthdetect_client.calls) == 1
        row = _get(session_factory, SynthdetectJob, job_id)
        assert row.status == SynthdetectJobStatus.SUCCEEDED.value
        with session_factory() as session:
            assert session.execute(select(SynthdetectScore)).scalars().all()
