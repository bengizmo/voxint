"""Download menu and reading view polish from the first-run audit (#833).

The menu offers the enhanced variant only when the run has enhanced text,
says which voices a download would still call "Voice N", and links the
reading-copy .txt to the speaker-turns layout. The reading view is titled with
the recording's name. The reading .txt link asks for the named ``style=reading``
profile and the timed .txt link for ``style=clock``; the default txt bytes do
not change.
"""

import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_editor_ux_batch3 import _auto_enroll, _decide, _viewer_client
from tests.integration.test_translation_jobs import record_spanish
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.transcript import TranscriptText
from voxint.adjudication.turns import IdentityKey, load_turn_inputs, project_turns
from voxint.api.app import create_app
from voxint.api.export_menu import (
    export_identities,
    run_has_enhanced_text,
    unnamed_voice_names,
    unnamed_voices,
)
from voxint.config import Settings
from voxint.db.models import (
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    Stage,
    StageRun,
    StageStatus,
    TranscriptSegment,
)
from voxint.pipeline.enhancement_outcome import METRICS_KEY, EnhancementOutcome

CREDS = ("reviewer", "s3cret")
_ENHANCED_FORMATS = ("txt", "md", "srt", "vtt", "json")
BASE = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)


def _client(session_factory: sessionmaker[Session]) -> TestClient:
    with TemporaryDirectory() as tmpdir:
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            voxint_user=CREDS[0],
            voxint_password=CREDS[1],
            media_root=Path(tmpdir),
        )
        seed_onboarded(session_factory)
        client = TestClient(create_app(settings=settings, session_factory=session_factory))
        client.auth = CREDS
        return client


def _seed(
    session: Session,
    *,
    labels: tuple[str, ...] = ("SPEAKER_00", "SPEAKER_01"),
    enhanced: bool = False,
    sidecar_title: str | None = None,
    source: str | None = None,
    status: RunStatus = RunStatus.COMPLETED,
) -> tuple[uuid.UUID, uuid.UUID]:
    """A run (completed by default), one line and one diarization turn per label."""
    media = MediaItem(
        source_path=source or f"interviews/{uuid.uuid4().hex}/morning-show.wav",
        duration_seconds=4.0 * len(labels),
    )
    session.add(media)
    session.flush()
    run = PipelineRun(media_item_id=media.id, status=status.value)
    if sidecar_title is not None:
        run.sidecar = {"title": sidecar_title}
    session.add(run)
    session.flush()
    for index, label in enumerate(labels):
        start = 4.0 * index
        session.add(TranscriptSegment(
            pipeline_run_id=run.id,
            segment_index=index,
            start_seconds=start,
            end_seconds=start + 3.0,
            raw_text=f"line {index} um",
            enhanced_text=f"Line {index}." if enhanced and index == 0 else None,
            diarization_label=label,
        ))
        session.add(DiarizationTurn(
            pipeline_run_id=run.id,
            turn_index=index,
            start_seconds=start,
            end_seconds=start + 3.0,
            label=label,
            skip_reason="synthetic",
        ))
    session.commit()
    return media.id, run.id


def _record_pass(session: Session, run_id: uuid.UUID, *, succeeded: int, total: int = 2) -> None:
    outcome = EnhancementOutcome(
        batches_total=total, batches_succeeded=succeeded, batches_failed=total - succeeded,
        segments_total=total, segments_succeeded=succeeded, segments_failed=total - succeeded,
        stopped=None if succeeded == total else "circuit",
        unprocessed=((succeeded, total - 1),) if succeeded < total else (),
    )
    session.add(StageRun(
        pipeline_run_id=run_id,
        stage=Stage.ENHANCE_MATCH.value,
        status=StageStatus.COMPLETED.value,
        attempt=1,
        processing_cycle=1,
        started_at=BASE,
        finished_at=BASE + timedelta(seconds=30),
        metrics={METRICS_KEY: outcome.as_metrics()},
    ))
    session.commit()


def _identities(session: Session, run_id: uuid.UUID) -> list[tuple[IdentityKey, str]]:
    states, spans, emissions = load_turn_inputs(session, run_id)
    turns = project_turns(emissions, spans, states, text=TranscriptText.CORRECTED)
    return export_identities(emissions, turns)


def _menu(html: str) -> str:
    menu = re.search(r'(<div class="export-menu".*?\n</div>)', html, re.S)
    assert menu is not None
    return menu[1]


def _menu_links(html: str) -> list[str]:
    return re.findall(r'href="([^"]+)"', _menu(html))


def _read(client: TestClient, run_id: uuid.UUID) -> str:
    response = client.get(f"/runs/{run_id}/transcript?read=1&text=corrected&timestamps=false")
    assert response.status_code == 200
    return response.text


def _editor(client: TestClient, media_id: uuid.UUID) -> str:
    response = client.get(f"/media/{media_id}/editor")
    assert response.status_code == 200
    return response.text


# ------------------------------------------------------------------ enhanced variant


def test_no_enhancement_means_no_enhanced_variant(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _media, run_id = _seed(session)
        assert run_has_enhanced_text(session, run_id) is False


def test_stored_enhanced_text_counts_without_a_pass_record(
    session_factory: sessionmaker[Session],
) -> None:
    """A run from before #769 has enhanced text but no outcome record."""
    with session_factory() as session:
        _media, run_id = _seed(session, enhanced=True)
        assert run_has_enhanced_text(session, run_id) is True


@pytest.mark.parametrize("succeeded", [0, 1, 2])
def test_a_pass_that_changed_nothing_is_no_enhanced_variant(
    session_factory: sessionmaker[Session], succeeded: int,
) -> None:
    """With every enhanced_text NULL the enhanced copy equals the raw one,
    however many segments the model processed, so it is not offered."""
    with session_factory() as session:
        _media, run_id = _seed(session)
        _record_pass(session, run_id, succeeded=succeeded)
        assert run_has_enhanced_text(session, run_id) is False


def test_a_partial_pass_that_changed_a_segment_has_an_enhanced_variant(
    session_factory: sessionmaker[Session],
) -> None:
    """#769: one of two segments processed and changed is still a variant."""
    with session_factory() as session:
        _media, run_id = _seed(session, enhanced=True)
        _record_pass(session, run_id, succeeded=1)
        assert run_has_enhanced_text(session, run_id) is True


@pytest.mark.parametrize("page", ["read", "editor"])
def test_menu_hides_enhanced_downloads_without_enhanced_text(
    session_factory: sessionmaker[Session], page: str,
) -> None:
    with session_factory() as session:
        media_id, run_id = _seed(session)
    client = _client(session_factory)
    html = _read(client, run_id) if page == "read" else _editor(client, media_id)
    menu = _menu(html)
    assert not [link for link in _menu_links(html) if "text=enhanced" in link]
    assert "<strong>Enhanced</strong>" not in menu
    assert "For the transcriber's exact words" in menu
    assert (
        "There is no enhanced version: neither the language model nor your"
        " corrections list changed this run's words." in menu
    )
    # Raw stays available for every format that takes a variant.
    for fmt in _ENHANCED_FORMATS:
        assert any(f"export.{fmt}?text=raw" in link for link in _menu_links(html))


@pytest.mark.parametrize("page", ["read", "editor"])
def test_menu_offers_enhanced_downloads_with_enhanced_text(
    session_factory: sessionmaker[Session], page: str,
) -> None:
    with session_factory() as session:
        media_id, run_id = _seed(session, enhanced=True)
    client = _client(session_factory)
    html = _read(client, run_id) if page == "read" else _editor(client, media_id)
    menu = _menu(html)
    enhanced = [link for link in _menu_links(html) if "text=enhanced" in link]
    base = f"/review/{run_id}/export"
    assert enhanced == [
        f"{base}.txt?text=enhanced&amp;style=reading",
        f"{base}.txt?text=enhanced&amp;style=clock",
        f"{base}.md?text=enhanced&amp;timestamps=false",
        f"{base}.md?text=enhanced",
        f"{base}.srt?text=enhanced",
        f"{base}.vtt?text=enhanced",
        f"{base}.json?text=enhanced",
    ]
    assert (
        "<strong>Enhanced</strong> is the text before your edits, "
        "after Voxint's automatic clean-up."
    ) in menu
    assert "For enhanced or raw variants" in menu
    assert "There is no enhanced version" not in menu
    for link in enhanced:
        assert client.get(link.replace("&amp;", "&")).status_code == 200


# ------------------------------------------------------------------ unnamed voices


def test_unnamed_voices_are_placeholders_and_unresolved_labels(
    session_factory: sessionmaker[Session],
) -> None:
    """Unresolved SPEAKER_00 prints "Voice 1"; an auto-created "Voice 9" is a
    placeholder, printed as its own label's "Voice 2" (#880); a named person
    and a person someone chose to call "Voice 3" are not; an annotated ruling
    is a deliberate choice, not a missing name."""
    with session_factory() as session:
        _media, run_id = _seed(
            session, labels=("SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_03", "SPEAKER_04"),
        )
        placeholder = Speaker(display_name="Voice 9")
        priya = Speaker(display_name="Priya")
        chosen = Speaker(display_name="Voice 3")
        session.add_all([placeholder, priya, chosen])
        session.flush()
        _auto_enroll(session, run_id, "SPEAKER_01", placeholder, "created")
        _decide(session, run_id, "SPEAKER_02", Decision.ASSIGN, priya.id)
        _decide(session, run_id, "SPEAKER_03", Decision.ASSIGN, chosen.id)
        _decide(session, run_id, "SPEAKER_04", Decision.UNKNOWN)
        session.commit()
        identities = _identities(session, run_id)
        assert {name for _key, name in identities} == {
            "Voice 1", "Voice 2", "Priya", "Voice 3", "Voice 5 (can't tell)",
        }
        assert unnamed_voice_names(session, identities) == ("Voice 1", "Voice 2")


def test_a_voice_heard_only_inside_another_line_is_counted(
    session_factory: sessionmaker[Session],
) -> None:
    """The reading copies print turn-level speakers, so a voice with no line
    of its own (#847's B3 case) still appears in a download."""
    with session_factory() as session:
        _media, run_id = _seed(session, labels=("SPEAKER_00",))
        priya = Speaker(display_name="Priya")
        session.add(priya)
        session.flush()
        _decide(session, run_id, "SPEAKER_00", Decision.ASSIGN, priya.id)
        first = session.query(DiarizationTurn).filter_by(pipeline_run_id=run_id).one()
        first.end_seconds = 1.0
        for index, (label, start, end) in enumerate(
            [("SPEAKER_01", 1.0, 2.0), ("SPEAKER_00", 2.0, 3.0)], start=1,
        ):
            session.add(DiarizationTurn(
                pipeline_run_id=run_id, turn_index=index, start_seconds=start,
                end_seconds=end, label=label, skip_reason="synthetic",
            ))
        segment = session.query(TranscriptSegment).filter_by(pipeline_run_id=run_id).one()
        segment.words = [
            {"start": 0.0, "end": 0.5, "word": "line"},
            {"start": 1.2, "end": 1.6, "word": " 0"},
            {"start": 2.5, "end": 2.9, "word": " um"},
        ]
        session.commit()
        identities = _identities(session, run_id)
        assert "Voice 2" in {name for _key, name in identities}
        assert unnamed_voice_names(session, identities) == ("Voice 2",)


def test_a_nameless_voice_sharing_a_chosen_name_is_still_counted(
    session_factory: sessionmaker[Session],
) -> None:
    """Review M1: unresolved SPEAKER_02 prints "Voice 3" while a person someone
    deliberately named "Voice 3" also speaks. Namelessness is per identity, so
    the person does not hide the voice."""
    with session_factory() as session:
        _media, run_id = _seed(session, labels=("SPEAKER_00", "SPEAKER_01", "SPEAKER_02"))
        chosen = Speaker(display_name="Voice 3")
        priya = Speaker(display_name="Priya")
        session.add_all([chosen, priya])
        session.flush()
        _decide(session, run_id, "SPEAKER_00", Decision.ASSIGN, chosen.id)
        _decide(session, run_id, "SPEAKER_01", Decision.ASSIGN, priya.id)
        session.commit()
        identities = _identities(session, run_id)
        # #846: the person's "Voice 3" clashes with the unnamed one, so it
        # prints with the qualifier.
        assert [name for _key, name in identities[:3]] == [
            "Voice 3 (saved voice)", "Priya", "Voice 3",
        ]
        assert unnamed_voice_names(session, identities) == ("Voice 3",)


def test_a_line_overridden_to_a_placeholder_is_counted(
    session_factory: sessionmaker[Session],
) -> None:
    """A per-line override to another recording's unnamed placeholder prints
    that placeholder's name, so the note lists it."""
    with session_factory() as session:
        _media, run_id = _seed(session, labels=("SPEAKER_00", "SPEAKER_01"))
        _other_media, other_run = _seed(session, labels=("SPEAKER_00",))
        placeholder = Speaker(display_name="Voice 7")
        priya = Speaker(display_name="Priya")
        session.add_all([placeholder, priya])
        session.flush()
        _auto_enroll(session, other_run, "SPEAKER_00", placeholder, "created")
        _decide(session, run_id, "SPEAKER_00", Decision.ASSIGN, priya.id)
        _decide(session, run_id, "SPEAKER_01", Decision.ASSIGN, priya.id)
        segment = session.query(TranscriptSegment).filter_by(
            pipeline_run_id=run_id, segment_index=1,
        ).one()
        record_decision(
            session, pipeline_run_id=run_id, diarization_label="SPEAKER_01",
            speaker_id=placeholder.id, decision=Decision.ASSIGN, operator="seed",
            idempotency_key=str(uuid.uuid4()), transcript_segment_id=segment.id,
        )
        session.commit()
        identities = _identities(session, run_id)
        assert "Voice 7" in {name for _key, name in identities}
        assert unnamed_voice_names(session, identities) == ("Voice 7",)


def test_menu_names_one_unnamed_voice_and_links_to_the_editor(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        media_id, run_id = _seed(session, labels=("SPEAKER_00", "SPEAKER_01"))
        priya = Speaker(display_name="Priya")
        session.add(priya)
        session.flush()
        _decide(session, run_id, "SPEAKER_00", Decision.ASSIGN, priya.id)
        session.commit()
    client = _client(session_factory)
    read_menu = _menu(_read(client, run_id))
    editor_menu = _menu(_editor(client, media_id))
    sentence = (
        "One voice has no name yet, so the transcript and subtitle files call it Voice 2."
    )
    assert sentence in read_menu
    assert sentence in editor_menu
    assert (
        f'<a href="/media/{media_id}/editor?run={run_id}">Name it in the editor</a>'
        " to put real names in the download." in read_menu
    )
    assert '<a href="#transcript-editor">Name it in the editor</a>' in editor_menu
    assert 'id="transcript-editor"' in _editor(client, media_id)


def test_menu_lists_several_unnamed_voices(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        _media, run_id = _seed(session, labels=("SPEAKER_00", "SPEAKER_01", "SPEAKER_02"))
    menu = _menu(_read(_client(session_factory), run_id))
    assert (
        "3 voices have no name yet, so the transcript and subtitle files call them"
        " Voice 1, Voice 2 and Voice 3."
        in menu
    )
    assert ">Name them in the editor</a>" in menu


def test_menu_says_nothing_when_every_voice_is_named(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        media_id, run_id = _seed(session, labels=("SPEAKER_00",))
        priya = Speaker(display_name="Priya")
        session.add(priya)
        session.flush()
        _decide(session, run_id, "SPEAKER_00", Decision.ASSIGN, priya.id)
        session.commit()
    client = _client(session_factory)
    for html in (_read(client, run_id), _editor(client, media_id)):
        assert "no name yet" not in _menu(html)
        assert "export-unnamed" not in _menu(html)


# ------------------------------------------------------------------ reading copy and title


def test_reading_copy_link_downloads_the_reading_profile(
    session_factory: sessionmaker[Session],
) -> None:
    """The menu's reading .txt is the named reading profile: the recording's
    name, then one paragraph per turn with a blank line between."""
    with session_factory() as session:
        _media, run_id = _seed(
            session, labels=("SPEAKER_00", "SPEAKER_01"), source="shows/Morning show.wav",
        )
    client = _client(session_factory)
    links = _menu_links(_read(client, run_id))
    reading = f"/review/{run_id}/export.txt?text=corrected&amp;style=reading&amp;marks=apply"
    assert reading in links
    response = client.get(reading.replace("&amp;", "&"))
    assert response.status_code == 200
    assert response.text == "Morning show.wav\n\nVoice 1: line 0 um\n\nVoice 2: line 1 um\n"
    assert "reading.txt" in response.headers["content-disposition"]
    # The turns style the link used before is unchanged.
    turns = client.get(f"/review/{run_id}/export.txt?text=corrected&timestamps=false&style=turns")
    assert turns.text == "Voice 1: line 0 um\n\nVoice 2: line 1 um\n"
    # The un-styled reading copy, still served to anyone who asks for it, is unchanged.
    plain = client.get(f"/review/{run_id}/export.txt?text=corrected&timestamps=false")
    assert plain.text == "Voice 1: line 0 um\nVoice 2: line 1 um\n"


def test_timed_link_downloads_the_clock_profile(
    session_factory: sessionmaker[Session],
) -> None:
    """The menu's timed .txt stamps each line with its m:ss start; the
    bracketed-seconds default it linked before is still served unchanged."""
    with session_factory() as session:
        _media, run_id = _seed(session, labels=("SPEAKER_00", "SPEAKER_01"))
    client = _client(session_factory)
    links = _menu_links(_read(client, run_id))
    timed = f"/review/{run_id}/export.txt?text=corrected&amp;style=clock&amp;marks=apply"
    assert timed in links
    assert f"/review/{run_id}/export.txt?text=corrected" not in links
    response = client.get(timed.replace("&amp;", "&"))
    assert response.status_code == 200
    assert response.text == "[0:00] Voice 1: line 0 um\n[0:04] Voice 2: line 1 um\n"
    assert "timed.txt" in response.headers["content-disposition"]
    default = client.get(f"/review/{run_id}/export.txt?text=corrected")
    assert default.text == (
        "[     0.00      3.00] Voice 1: line 0 um\n[     4.00      7.00] Voice 2: line 1 um\n"
    )


def test_reading_view_is_titled_with_the_recording_name(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _media, run_id = _seed(session, source="shows/Morning show ep 12.wav")
    html = _read(_client(session_factory), run_id)
    assert "<title>Voxint — Morning show ep 12.wav</title>" in html
    assert "<h1>Morning show ep 12.wav</h1>" in html
    assert f"Transcript <code>{run_id.hex[:8]}</code>" not in html


def test_reading_view_prefers_the_sidecar_title_and_escapes_it(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _media, run_id = _seed(session, sidecar_title="Q&A <live>")
    html = _read(_client(session_factory), run_id)
    assert "<title>Voxint — Q&amp;A &lt;live&gt;</title>" in html
    assert "<h1>Q&amp;A &lt;live&gt;</h1>" in html


_FINAL_LINE = (
    "There is no enhanced version: neither the language model nor your"
    " corrections list changed this run's words."
)
_YET_LINE = "There is no enhanced version yet: the run has not finished."


@pytest.mark.parametrize("status,enhance_done,final", [
    (RunStatus.RUNNING, False, False),
    (RunStatus.AWAITING_ADJUDICATION, False, False),
    # Review L8: the enhance step already ran, so the answer is final.
    (RunStatus.AWAITING_ADJUDICATION, True, True),
    (RunStatus.RUNNING, True, True),
    # Review L8: a stopped run will never produce one.
    (RunStatus.FAILED, False, True),
    (RunStatus.CANCELLED, False, True),
    (RunStatus.COMPLETED, False, True),
])
def test_no_enhanced_copy_says_yet_only_while_it_could_still_appear(
    session_factory: sessionmaker[Session], status: RunStatus, enhance_done: bool, final: bool,
) -> None:
    """Review L6/L8: "yet" only while enhancement could still change the words."""
    with session_factory() as session:
        _media, run_id = _seed(session, status=status)
        if enhance_done:
            _record_pass(session, run_id, succeeded=2)
    menu = _menu(_read(_client(session_factory), run_id))
    assert (_FINAL_LINE in menu) is final
    assert (_YET_LINE in menu) is not final


def test_an_enhanced_copy_equal_to_raw_is_no_enhanced_variant(
    session_factory: sessionmaker[Session],
) -> None:
    """Review L7: runs before #82 stored the model's reply even when it
    repeated the raw words; such a copy is not offered."""
    with session_factory() as session:
        _media, run_id = _seed(session)
        for segment in session.query(TranscriptSegment).filter_by(pipeline_run_id=run_id):
            segment.enhanced_text = segment.raw_text
        session.commit()
        assert run_has_enhanced_text(session, run_id) is False


def test_a_segment_with_no_label_is_not_a_voice(
    session_factory: sessionmaker[Session],
) -> None:
    """Review D1: a segment that overlapped no diarization turn prints
    "(no speaker)"; nobody can name it, so the note does not count it."""
    with session_factory() as session:
        media_id, run_id = _seed(session, labels=("SPEAKER_00",))
        priya = Speaker(display_name="Priya")
        session.add(priya)
        session.flush()
        _decide(session, run_id, "SPEAKER_00", Decision.ASSIGN, priya.id)
        session.add(TranscriptSegment(
            pipeline_run_id=run_id, segment_index=1, start_seconds=8.0, end_seconds=9.0,
            raw_text="music", diarization_label=None,
        ))
        session.commit()
        identities = _identities(session, run_id)
        assert "(no speaker)" in {name for _key, name in identities}
        assert unnamed_voices(session, identities) == []
    client = _client(session_factory)
    for html in (_read(client, run_id), _editor(client, media_id)):
        assert "no name yet" not in _menu(html)


def test_two_voices_with_one_printed_name_count_as_two(
    session_factory: sessionmaker[Session],
) -> None:
    """Review L9: unresolved SPEAKER_01 and a line overridden to another
    recording's placeholder both read "Voice 2"; that is two voices, and the
    placeholder prints with "(saved voice)" (#846)."""
    with session_factory() as session:
        _media, run_id = _seed(session, labels=("SPEAKER_00", "SPEAKER_01"))
        _other_media, other_run = _seed(session, labels=("SPEAKER_00",))
        placeholder = Speaker(display_name="Voice 2")
        priya = Speaker(display_name="Priya")
        session.add_all([placeholder, priya])
        session.flush()
        _auto_enroll(session, other_run, "SPEAKER_00", placeholder, "created")
        _decide(session, run_id, "SPEAKER_00", Decision.ASSIGN, priya.id)
        segment = session.query(TranscriptSegment).filter_by(
            pipeline_run_id=run_id, segment_index=0,
        ).one()
        record_decision(
            session, pipeline_run_id=run_id, diarization_label="SPEAKER_00",
            speaker_id=placeholder.id, decision=Decision.ASSIGN, operator="seed",
            idempotency_key=str(uuid.uuid4()), transcript_segment_id=segment.id,
        )
        session.commit()
        identities = _identities(session, run_id)
        assert len(unnamed_voices(session, identities)) == 2
        # #846: the two no longer print alike; the placeholder is qualified.
        assert unnamed_voice_names(session, identities) == (
            "Voice 2 (saved voice)", "Voice 2",
        )
    menu = _menu(_read(_client(session_factory), run_id))
    assert (
        "2 voices have no name yet, so the transcript and subtitle files call them"
        " Voice 2 (saved voice) and Voice 2." in menu
    )


def test_translated_reading_copy_downloads_speaker_turns(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _media, run_id = _seed(session)
        record_spanish(session, run_id)
        session.commit()
    client = _client(session_factory)
    link = f"/review/{run_id}/export.txt?lang=es&amp;style=reading"
    assert link in _menu_links(_read(client, run_id))
    response = client.get(link.replace("&amp;", "&"))
    assert response.status_code == 200
    assert response.text == "morning-show.wav\n\nVoice 1: ES:line 0 um\n\nVoice 2: ES:line 1 um\n"
    assert "reading (es).txt" in response.headers["content-disposition"]


def test_read_only_viewer_gets_the_note_without_the_naming_link(
    session_factory: sessionmaker[Session], tmp_path: Path,
) -> None:
    with session_factory() as session:
        media_id, run_id = _seed(session)
    client = _viewer_client(session_factory, tmp_path)
    for html in (_read(client, run_id), _editor(client, media_id)):
        menu = _menu(html)
        assert "2 voices have no name yet" in menu
        assert "in the editor</a>" not in menu


def _tabs(html: str) -> list[str]:
    nav = re.search(r'aria-label="Transcript version">(.*?)</nav>', html, re.S)
    assert nav is not None
    # #893: the tabs read in plain words; map them back to their text variants.
    names = {
        "With your edits": "corrected",
        "Before your edits": "enhanced",
        "As transcribed": "raw",
    }
    found = re.findall(
        r">(With your edits|Before your edits|As transcribed|corrected|enhanced|raw)</a>",
        nav[1],
    )
    assert not set(found) & {"corrected", "enhanced", "raw"}, "a tab shows its internal name"
    return [names[label] for label in found]


def test_reading_view_tabs_follow_the_enhanced_rule(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _media, plain = _seed(session)
        _media2, enhanced = _seed(session, enhanced=True)
    client = _client(session_factory)
    assert _tabs(_read(client, plain)) == ["corrected", "raw"]
    assert _tabs(_read(client, enhanced)) == ["corrected", "enhanced", "raw"]
    # An enhanced view opened by URL keeps its own tab, so the page is never orphaned.
    opened = client.get(f"/runs/{plain}/transcript?read=1&text=enhanced&timestamps=false")
    assert _tabs(opened.text) == ["corrected", "enhanced", "raw"]
