"""Home, Media, Runs and Speakers agree on what needs review (UX audit B1).

One seeded library with re-runs, a re-run still processing, an archived
re-run, a created_at tie, a trashed recording and a benchmark recording. Every
page must count the same recordings and voices, superseded runs show as
"Older run" on /runs, and the SQL rule picks the same current runs as the
Python rule the speaker aggregates use.
"""

import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.auto_saved import store_auto_save
from tests.integration.conftest import seed_onboarded
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.resolver import adjudication_queue
from voxint.adjudication.review_scope import (
    RunKey,
    counts_toward_review,
    is_current_run,
    is_superseded,
    pick_current_runs,
    superseded_run_ids,
)
from voxint.api.app import create_app
from voxint.api.editor_query import media_detail
from voxint.api.media_query import media_library, media_library_count
from voxint.api.speakers_query import OverviewRow, is_unused_voice, speakers_overview
from voxint.config import Settings
from voxint.db.models import (
    EMBEDDING_DIM,
    AutoEnrollEvidence,
    Decision,
    DiarizationTurn,
    MediaFolder,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    SpeakerAssignment,
    TranscriptSegment,
)
from voxint.speakers.aggregate import canonical_runs, review_runs
from voxint.speakers.auto_enroll import auto_enroll_key
from voxint.speakers.matching import gates_from_settings

CREDS = ("reviewer", "s3cret")
SPACE = "titanet-large-v2"
BASE = datetime(2026, 11, 1, tzinfo=UTC)


@pytest.fixture()
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in list(os.environ):
        if name.upper().startswith("CONSOLE_"):
            monkeypatch.delenv(name)
    return Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        _env_file=None,
    )


@pytest.fixture()
def client(session_factory: sessionmaker[Session], settings: Settings) -> TestClient:
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


@dataclass
class Library:
    counted: dict[str, uuid.UUID] = field(default_factory=dict)  # name -> run
    older: set[uuid.UUID] = field(default_factory=set)
    trashed_run: uuid.UUID | None = None
    retry_media: uuid.UUID | None = None
    panel_media: uuid.UUID | None = None
    trash_only_voice: uuid.UUID | None = None
    benchmark_run: uuid.UUID | None = None
    expected_voices: int = 0


def _media(session: Session, name: str, *, at: datetime, path: str | None = None) -> uuid.UUID:
    media = MediaItem(source_path=path or f"incoming/{name}.wav")
    session.add(media)
    session.flush()
    media.created_at = at
    return media.id


def _run(
    session: Session,
    media_id: uuid.UUID,
    *,
    at: datetime,
    status: RunStatus = RunStatus.COMPLETED,
    labels: tuple[str, ...] = (),
    archived: bool = False,
    run_id: uuid.UUID | None = None,
) -> uuid.UUID:
    run = PipelineRun(media_item_id=media_id, status=status.value)
    if run_id is not None:
        run.id = run_id
    session.add(run)
    session.flush()
    run.created_at = at
    if archived:
        run.archived_at = at
    for index, label in enumerate(labels):
        vector = [0.0] * EMBEDDING_DIM
        vector[index] = 1.0
        session.add(
            DiarizationTurn(
                pipeline_run_id=run.id,
                turn_index=index,
                start_seconds=index * 10.0,
                end_seconds=index * 10.0 + 8.0,
                label=label,
                embedding=vector,
                embedding_space=SPACE,
            )
        )
        session.add(
            TranscriptSegment(
                pipeline_run_id=run.id,
                segment_index=index,
                start_seconds=index * 10.0,
                end_seconds=index * 10.0 + 8.0,
                raw_text="hello there",
                diarization_label=label,
            )
        )
    session.flush()
    return run.id


def _ground(session: Session, run_id: uuid.UUID, label: str, speaker_id: uuid.UUID) -> None:
    session.add(
        SpeakerAssignment(
            pipeline_run_id=run_id,
            diarization_label=label,
            speaker_id=speaker_id,
            method="cosine",
            confidence=0.9,
            grounded=True,
        )
    )


def _auto_created(
    session: Session, run_id: uuid.UUID, label: str, speaker_id: uuid.UUID
) -> None:
    """Auto-enrollment's provenance for a "Voice N": the ledger row plus the
    "created" evidence, which makes it an unnamed voice by the naming path's
    rule (#861). Written on a superseded run's unused label, so no recording's
    review work or numbers change."""
    store_auto_save(
        session,
        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label=label,
            speaker_id=speaker_id,
            decision=Decision.AUTO_ENROLL,
            operator="system:auto_enroll",
            idempotency_key=auto_enroll_key(run_id, label, 1),
        ),
    )
    session.add(
        AutoEnrollEvidence(
            pipeline_run_id=run_id,
            diarization_label=label,
            decision="created",
            reason="synthetic",
        )
    )


def seed_library(session_factory: sessionmaker[Session]) -> Library:
    lib = Library()
    with session_factory() as session:
        jordan = Speaker(display_name="Jordan Rivera (Tutorial)")
        voice = Speaker(display_name="Voice 1")
        stale = Speaker(display_name="Voice 2")
        session.add_all([jordan, voice, stale])
        session.flush()

        # Interview: processed three times. Only the newest run counts; its
        # one open voice is the work. The older runs carry more open voices,
        # which a rule that counted every run would add up.
        interview = _media(session, "interview", at=BASE)
        first = _run(session, interview, at=BASE, labels=("S0", "S1", "S2"))
        second = _run(session, interview, at=BASE + timedelta(hours=1), labels=("S0", "S1"))
        third = _run(
            session, interview, at=BASE + timedelta(hours=2), labels=("S0", "S1")
        )
        _ground(session, third, "S1", jordan.id)
        # Made by hand (no auto-enroll provenance) and heard only on a
        # superseded run: named by the naming rule, never hidden as unused.
        _ground(session, first, "S2", stale.id)
        lib.counted["interview"] = third
        lib.older |= {first, second}
        # Voice 1 was saved automatically and nobody has named it.
        _auto_created(session, second, "S8", voice.id)

        # Lecture: re-run in progress. The finished run still counts.
        lecture = _media(session, "lecture", at=BASE + timedelta(days=1))
        done = _run(
            session, lecture, at=BASE + timedelta(days=1), labels=("S0", "S1", "S2")
        )
        _ground(session, done, "S2", voice.id)
        _run(session, lecture, at=BASE + timedelta(days=1, hours=1), status=RunStatus.RUNNING)
        lib.counted["lecture"] = done

        # Panel: a newer re-run was archived, so the older run is current.
        panel = _media(session, "panel", at=BASE + timedelta(days=2))
        kept = _run(session, panel, at=BASE + timedelta(days=2), labels=("S0",))
        _run(
            session,
            panel,
            at=BASE + timedelta(days=2, hours=1),
            labels=("S0", "S1"),
            archived=True,
        )
        lib.counted["panel"] = kept
        lib.panel_media = panel

        # Retry: a re-run FAILED. The finished run is still the one to review,
        # and the file sits in a folder, whose badge must count it once.
        folder = MediaFolder(path="interviews")
        session.add(folder)
        session.flush()
        retry = _media(session, "retry", at=BASE + timedelta(days=2, hours=6))
        session.get_one(MediaItem, retry).media_folder_id = folder.id
        finished = _run(
            session, retry, at=BASE + timedelta(days=2, hours=6), labels=("S0",)
        )
        _run(session, retry, at=BASE + timedelta(days=2, hours=7), status=RunStatus.FAILED)
        lib.counted["retry"] = finished
        lib.retry_media = retry

        # Tie: two runs with the same created_at. The larger id wins.
        tie = _media(session, "tie", at=BASE + timedelta(days=3))
        low = uuid.UUID("00000000-0000-4000-8000-000000000001")
        high = uuid.UUID("ffffffff-ffff-4fff-bfff-fffffffffff1")
        _run(session, tie, at=BASE + timedelta(days=3), labels=("S0", "S1"), run_id=low)
        _run(session, tie, at=BASE + timedelta(days=3), labels=("S0",), run_id=high)
        lib.counted["tie"] = high
        lib.older.add(low)

        # Reviewed: one run, no voices left to rule on.
        reviewed = _media(session, "reviewed", at=BASE + timedelta(days=4))
        _run(session, reviewed, at=BASE + timedelta(days=4))

        # In the trash, and benchmark media: current runs, but not counted.
        trashed = _media(session, "trashed", at=BASE + timedelta(days=5))
        lib.trashed_run = _run(
            session, trashed, at=BASE + timedelta(days=5), labels=("S0", "S1")
        )
        # A voice heard only on the trashed recording: Home leaves it out, so
        # Speakers must too (review M4).
        trash_voice = Speaker(display_name="Voice 7")
        session.add(trash_voice)
        session.flush()
        _ground(session, lib.trashed_run, "S1", trash_voice.id)
        _auto_created(session, second, "S9", trash_voice.id)
        lib.trash_only_voice = trash_voice.id
        session.get_one(MediaItem, trashed).trashed_at = BASE + timedelta(days=6)
        bench = _media(
            session, "bench", at=BASE + timedelta(days=5), path="benchmark/bench.wav"
        )
        lib.benchmark_run = _run(session, bench, at=BASE + timedelta(days=5), labels=("S0",))
        session.commit()

    # Open voices on the counted runs: interview S0, lecture S0+S1, panel S0,
    # retry S0, tie S0.
    lib.expected_voices = 1 + 2 + 1 + 1 + 1
    return lib


def _attention_counts(html: str) -> list[int]:
    return [int(n) for n in re.findall(r'class="attention-count">(\d+)<', html)]


def test_every_page_counts_the_same_review_work(
    session_factory: sessionmaker[Session], client: TestClient, settings: Settings
) -> None:
    lib = seed_library(session_factory)
    gates = gates_from_settings(settings)
    counted = set(lib.counted.values())

    # Home: recordings to review and voices without a name.
    with session_factory() as session:
        queue = adjudication_queue(session, gates=gates)
    assert {entry.run_id for entry in queue} == counted
    home = client.get("/")
    assert home.status_code == 200
    recordings, voices, _failed = _attention_counts(home.text)
    assert (recordings, voices) == (len(counted), lib.expected_voices)
    assert "recordings to review" in home.text

    # Media: the "Needs review" filter Home's arrow links to.
    with session_factory() as session:
        assert media_library_count(session, status="needs_review", gates=gates) == len(counted)
    media = client.get("/media?status=needs_review")
    assert media.status_code == 200
    assert f"{len(counted)} recordings" in media.text
    for name in lib.counted:
        assert f"{name}.wav" in media.text
    assert "trashed.wav" not in media.text and "bench.wav" not in media.text
    chip_total = sum(
        int(n) for n in re.findall(r"(\d+) voices? needs? review", media.text)
    )
    assert chip_total == lib.expected_voices
    # The failed re-run is shown, and the earlier run's count stays visible.
    assert media.text.count("data-latest-failed") == 1
    retry_row = _media_row_html(media.text, lib.retry_media)
    assert "retry.wav" in retry_row
    assert "data-latest-failed" in retry_row
    assert "1 voice needs review" in retry_row
    # The folder counts the file once, as failed, never also as needing review.
    library = client.get("/media")
    assert "1 failed" in library.text
    assert "1 needs review" not in library.text

    # Runs: the Needs attention tab lists exactly the counted runs.
    runs = client.get("/runs?view=needs_attention")
    assert runs.status_code == 200
    listed = set(re.findall(r'data-run-short-id="([0-9a-f]{8})"', runs.text))
    assert listed == {run_id.hex[:8] for run_id in counted}
    chip_total = sum(int(n) for n in re.findall(r"(\d+) voices? needs? review", runs.text))
    assert chip_total == lib.expected_voices

    # Runs, All: superseded runs say "Older run" and carry no review chip.
    every = client.get("/runs?view=all")
    assert every.status_code == 200
    assert every.text.count("data-run-older") == len(lib.older)
    for run_id in lib.older:
        row = _row_html(every.text, run_id)
        assert "Older run" in row
        assert "need review" not in row and "needs review" not in row
        assert f"/review/{run_id}" not in row
    # A trashed recording's runs leave the list altogether (#901).
    assert f'id="run-row-{lib.trashed_run}"' not in every.text
    # An older run with open voices is in neither review filter, by design.
    for review in ("needed", "resolved"):
        filtered = client.get(f"/runs?view=all&review={review}").text
        for run_id in lib.older:
            assert f'id="run-row-{run_id}"' not in filtered, review

    # The editor opens the run the counts use, never a newer archived one.
    with session_factory() as session:
        assert lib.panel_media is not None and lib.retry_media is not None
        for media_id, expected in (
            (lib.panel_media, lib.counted["panel"]),
            (lib.retry_media, lib.counted["retry"]),
        ):
            detail = media_detail(session, media_id)
            assert detail is not None and detail.selected_run is not None
            assert detail.selected_run.id == expected
    assert "Benchmark" in _row_html(every.text, lib.benchmark_run)


@pytest.mark.parametrize("view", ["table", "cards"])
def test_the_trash_asks_for_no_review(
    session_factory: sessionmaker[Session], client: TestClient, settings: Settings, view: str
) -> None:
    """A trashed recording is left out of every review count (#901), so its
    trash row shows no review chip and no Review link, though its run still
    has an open voice."""
    lib = seed_library(session_factory)
    with session_factory() as session:
        trash = media_library(
            session, trashed=True, limit=50, gates=gates_from_settings(settings)
        )
        trashed_media = session.get_one(PipelineRun, lib.trashed_run).media_item_id
    (row,) = [r for r in trash.items if r.id == trashed_media]
    assert row.unresolved_count > 0  # the data still has the open voice

    page = client.get(f"/media?trashed=1&view={view}")
    assert page.status_code == 200
    assert "trashed.wav" in page.text
    assert not re.search(r"needs? review", page.text, re.IGNORECASE)
    assert "Review →" not in page.text
    assert "all reviewed" not in page.text


def _media_row_html(html: str, media_id: uuid.UUID | None) -> str:
    """One media row: from its selection checkbox to the next row's."""
    assert media_id is not None
    marker = 'name="media_id" value="'
    start = html.index(f'{marker}{media_id}"')
    end = html.find(marker, start + 1)
    return html[start : end if end != -1 else len(html)]


def _row_html(html: str, run_id: uuid.UUID | None) -> str:
    assert run_id is not None
    start = html.index(f'id="run-row-{run_id}"')
    end = html.find('id="run-row-', start + 1)
    return html[start : end if end != -1 else len(html)]


def test_sql_and_python_rules_pick_the_same_current_runs(
    session_factory: sessionmaker[Session],
) -> None:
    lib = seed_library(session_factory)
    with session_factory() as session:
        rows = session.execute(
            select(
                PipelineRun.id,
                PipelineRun.media_item_id,
                PipelineRun.status,
                PipelineRun.archived_at,
                PipelineRun.created_at,
            )
        ).all()
        keys = [
            RunKey(r.id, r.media_item_id, r.status, r.archived_at is not None, r.created_at)
            for r in rows
        ]
        sql_current = set(session.scalars(select(PipelineRun.id).where(is_current_run())))
        sql_superseded = set(session.scalars(select(PipelineRun.id).where(is_superseded())))
        sql_counted = set(
            session.scalars(select(PipelineRun.id).where(counts_toward_review()))
        )
        review_set = {run_id for run_id, _media, _at in review_runs(session)}
        lifetime_set = {run_id for run_id, _media, _at in canonical_runs(session)}

    assert sql_current == set(pick_current_runs(keys).values())
    assert sql_superseded == superseded_run_ids(keys) == lib.older
    # Counting toward review is the current run minus trashed and benchmark
    # media; whether it still has open voices is the resolver's question.
    assert sql_counted == sql_current - {lib.trashed_run, lib.benchmark_run}
    assert set(lib.counted.values()) <= sql_counted
    # Speakers' review figures (the waiting sections and the strip) read
    # exactly the runs Home counts.
    assert review_set == sql_counted
    # canonical_runs keeps every live recording's current run, trashed and
    # benchmark ones included: verification reads them all, and the shown
    # numbers drop trashed ones themselves (#903).
    assert lifetime_set == sql_current
    assert {lib.trashed_run, lib.benchmark_run} <= lifetime_set


def test_speakers_sections_and_strip_agree_with_the_rule(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    lib = seed_library(session_factory)
    # A voice heard only on a trashed recording is not review work, as on
    # Home: by default it is in neither section nor the strip.
    default = client.get("/speakers").text
    assert "Voice 7" not in default
    assert 'data-unused-voices="' in default
    page = client.get("/speakers?unused=1")
    assert page.status_code == 200
    html = page.text
    # #872: the heading says these are saved voices, counted once each, so it
    # never reads as Home's per-recording "voices without a name".
    unnamed_header = re.search(r"Saved voices waiting for a name <span[^>]*>\((\d+)\)", html)
    named_header = re.search(r"Named, not yet confirmed <span[^>]*>\((\d+)\)", html)
    assert unnamed_header is not None and named_header is not None
    unnamed_section = html[html.index('id="unnamed-voices"') : html.index('id="named-unconfirmed"')]
    named_section = html[html.index('id="named-unconfirmed"') :]
    # Each heading counts its own cards.
    assert unnamed_section.count("<li>") == int(unnamed_header.group(1))
    # The tutorial-style named speaker is not filed under the unnamed group.
    assert "Jordan Rivera (Tutorial)" not in unnamed_section
    assert "Jordan Rivera (Tutorial)" in named_section
    assert "Voice 1" in unnamed_section
    assert "Unnamed voices" not in html
    # Shown on request, its numbers leave the trashed recording out, as every
    # list does (#903); it is still filed as a saved voice waiting for a name.
    with session_factory() as session:
        assert lib.trash_only_voice is not None
        stale = session.get_one(Speaker, lib.trash_only_voice)
        assert stale.display_name == "Voice 7"
    card = unnamed_section[unnamed_section.index("Voice 7") :]
    assert "0 recordings" in card[:600]
    # The strip never names it.
    assert "Voice 7" not in html[: html.index('id="unnamed-voices"')]
    # Nobody has a human ruling, so nobody is "verified by you".
    assert "0 verified by you" in html


def test_home_feed_never_calls_a_new_speaker_row_verified(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    """Home's feed listed every new speaker row as "Speaker verified", so it
    disagreed with Speakers' "0 verified by you": auto-enrollment's "Voice N"
    rows and the tutorial's seeded speaker are additions, not verifications."""
    with session_factory() as session:
        seeded = Speaker(display_name="Jordan Rivera (Tutorial)")
        auto = Speaker(display_name="Voice 9")
        session.add_all([seeded, auto])
        media = _media(session, "auto", at=BASE)
        run_id = _run(session, media, at=BASE, labels=("S0",))
        session.flush()
        store_auto_save(
            session,
            record_decision(
                session,
                pipeline_run_id=run_id,
                diarization_label="S0",
                speaker_id=auto.id,
                decision=Decision.AUTO_ENROLL,
                operator="system:auto_enroll",
                idempotency_key=auto_enroll_key(run_id, "S0", 1),
            ),
        )
        session.add(
            AutoEnrollEvidence(
                pipeline_run_id=run_id,
                diarization_label="S0",
                decision="created",
                reason="synthetic",
            )
        )
        session.commit()
    home = client.get("/").text
    assert "Speaker verified" not in home
    # Titled by where it was saved, never by its stored "Voice 9" (#935).
    assert re.search(r"Voice saved automatically: <a[^>]*>S0 in auto\.wav</a>", home)
    assert "Voice 9" not in home
    assert re.search(r"Speaker added: <a[^>]*>Jordan Rivera \(Tutorial\)</a>", home)


def test_trashing_a_confirmed_speakers_only_recording_keeps_them_verified(
    session_factory: sessionmaker[Session], client: TestClient, settings: Settings
) -> None:
    """Delta review: a person confirmed on one recording stays verified, a
    Known speaker, after that recording goes to the trash. Their numbers leave
    the trashed recording out (#903) and come back when it is restored."""
    with session_factory() as session:
        dana = Speaker(display_name="Dana Lopez")
        session.add(dana)
        media = _media(session, "only", at=BASE)
        run_id = _run(session, media, at=BASE, labels=("S0",))
        session.flush()
        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label="S0",
            speaker_id=dana.id,
            decision=Decision.ASSIGN,
            operator="reviewer",
            idempotency_key=f"assign:{run_id}:S0",
        )
        session.commit()
        dana_id = dana.id

    def overview_row() -> OverviewRow:
        with session_factory() as session:
            overview = speakers_overview(session, gates_from_settings(settings))
        (row,) = [r for r in overview.rows if r.entry.speaker.id == dana_id]
        assert overview.verified_count == 1
        assert row not in overview.unnamed and row not in overview.named_unconfirmed
        return row

    before = overview_row()
    assert before.aggregate.verified and before.aggregate.files == 1

    with session_factory() as session:
        session.get_one(MediaItem, media).trashed_at = BASE + timedelta(days=1)
        session.commit()

    after = overview_row()
    assert after.aggregate.verified
    assert (after.aggregate.files, after.aggregate.seconds) == (0, 0.0)
    assert after.aggregate.hidden_files == 1
    assert after.aggregate.review_files == 0
    assert not is_unused_voice(after)
    page = client.get("/speakers").text
    assert "1 verified by you" in page
    assert "Dana Lopez" in page
    # Nothing on Home asks to review the trashed recording.
    recordings, voices, _failed = _attention_counts(client.get("/").text)
    assert (recordings, voices) == (0, 0)

    with session_factory() as session:
        session.get_one(MediaItem, media).trashed_at = None
        session.commit()
    restored = overview_row()
    assert (restored.aggregate.files, restored.aggregate.seconds) == (
        before.aggregate.files,
        before.aggregate.seconds,
    )
