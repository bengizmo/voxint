"""Editor first-run fixes (audit P5, P3, B3) against real Postgres.

P5: the editor opens on a one-line header, with notes, other runs and the run
page one click away. P3: the island gets this recording's display names (the
transcript's own rule) and knows which roster speakers are unnamed placeholders.
B3: diarization turns carry their label, so the island can find a voice that
speaks but has no transcript line.
"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.auto_saved import store_auto_save
from tests.integration.conftest import seed_onboarded
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.naming import placeholder_speaker_ids
from voxint.api.app import create_app
from voxint.api.auth import SESSION_COOKIE
from voxint.api.csrf import CSRF_LOGIN, mint_csrf_token
from voxint.api.presentation import normalize_error
from voxint.config import Settings
from voxint.db.models import (
    AutoEnrollEvidence,
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    TranscriptSegment,
    UserRole,
)
from voxint.speakers.auto_enroll import auto_enroll_key
from voxint.users import create_user

CREDS = ("reviewer", "s3cret")
_CSRF_KEY = "editor-batch3-csrf"
_ADMIN_PW = "admin-pass-123"  # pragma: allowlist secret
_VIEWER_PW = "viewer-pass-789"  # pragma: allowlist secret


def _client(session_factory: sessionmaker[Session]) -> TestClient:
    with TemporaryDirectory() as tmpdir:
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            voxint_user=CREDS[0],
            voxint_password=CREDS[1],
            media_root=Path(tmpdir),
            csrf_secret=_CSRF_KEY,
        )
        seed_onboarded(session_factory)
        return TestClient(create_app(settings=settings, session_factory=session_factory))


def _viewer_client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    """A signed-in read-only operator (multi-user mode, viewer role)."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_multi_user=True,
        voxint_user="ignored",
        voxint_password="ignored",  # pragma: allowlist secret
        csrf_secret=_CSRF_KEY,
        media_root=tmp_path / "media",
    )
    settings.media_root.mkdir(parents=True, exist_ok=True)
    with session_factory() as db:
        # The first account is always promoted to admin, so the viewer comes second.
        create_user(db, username="admin", password=_ADMIN_PW)
        create_user(db, username="viewer", password=_VIEWER_PW, role=UserRole.VIEWER)
        db.commit()
    seed_onboarded(session_factory)
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    resp = client.post(
        "/login",
        data={
            "username": "viewer",
            "password": _VIEWER_PW,
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_LOGIN),
            "next": "/",
        },
        follow_redirects=False,
    )
    assert resp.status_code == 303, f"login failed: {resp.status_code}"
    assert SESSION_COOKIE in client.cookies
    return client


def _turn(session: Session, run_id: uuid.UUID, index: int, label: str, start: float) -> None:
    session.add(
        DiarizationTurn(
            pipeline_run_id=run_id,
            turn_index=index,
            start_seconds=start,
            end_seconds=start + 0.5,
            label=label,
            skip_reason="synthetic",
        )
    )


def _decide(
    session: Session,
    run_id: uuid.UUID,
    label: str,
    decision: Decision,
    speaker_id: uuid.UUID | None = None,
) -> None:
    record_decision(
        session,
        pipeline_run_id=run_id,
        diarization_label=label,
        speaker_id=speaker_id,
        decision=decision,
        operator="seed",
        idempotency_key=str(uuid.uuid4()),
    )


def _auto_enroll(
    session: Session, run_id: uuid.UUID, label: str, speaker: Speaker, evidence: str
) -> None:
    store_auto_save(
        session,
        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label=label,
            speaker_id=speaker.id,
            decision=Decision.AUTO_ENROLL,
            operator="system:auto_enroll",
            idempotency_key=auto_enroll_key(run_id, label, 1),
        ),
    )
    session.add(
        AutoEnrollEvidence(
            pipeline_run_id=run_id,
            diarization_label=label,
            decision=evidence,
            reason="synthetic",
            top_speaker_id=speaker.id if evidence == "linked" else None,
            similarity=0.99 if evidence == "linked" else None,
        )
    )


def _seed(session: Session) -> tuple[uuid.UUID, uuid.UUID, dict[str, uuid.UUID]]:
    """A completed 11 s run like the audit's clip: one transcript line given to
    SPEAKER_00, with SPEAKER_01 talking 0-3 s inside it (no line of its own).
    Another recording holds an unnamed placeholder "Voice 7"."""
    media = MediaItem(source_path=f"audit/{uuid.uuid4().hex}.wav", duration_seconds=11.0)
    session.add(media)
    session.flush()
    run = PipelineRun(
        media_item_id=media.id,
        status=RunStatus.COMPLETED.value,
        created_at=datetime(2026, 12, 1, tzinfo=UTC),
    )
    other_media = MediaItem(source_path=f"audit/{uuid.uuid4().hex}.wav", duration_seconds=5.0)
    session.add_all([run, other_media])
    session.flush()
    other_run = PipelineRun(media_item_id=other_media.id, status=RunStatus.COMPLETED.value)
    session.add(other_run)
    session.flush()
    session.add(
        TranscriptSegment(
            pipeline_run_id=run.id,
            segment_index=0,
            start_seconds=0.0,
            end_seconds=10.78,
            raw_text="Number 10, Fresh Nelly is waiting on you. Good night, husband.",
            diarization_label="SPEAKER_00",
        )
    )
    for index, (label, start, end) in enumerate(
        [("SPEAKER_01", 0.0, 3.0), ("SPEAKER_00", 3.5, 10.78)]
    ):
        session.add(
            DiarizationTurn(
                pipeline_run_id=run.id,
                turn_index=index,
                start_seconds=start,
                end_seconds=end,
                label=label,
                skip_reason="synthetic",
            )
        )
    session.add(
        DiarizationTurn(
            pipeline_run_id=other_run.id,
            turn_index=0,
            start_seconds=0.0,
            end_seconds=5.0,
            label="SPEAKER_00",
            skip_reason="synthetic",
        )
    )
    priya = Speaker(display_name="Priya")
    placeholder = Speaker(display_name="Voice 7")
    session.add_all([priya, placeholder])
    session.flush()
    _auto_enroll(session, other_run.id, "SPEAKER_00", placeholder, "created")
    session.commit()
    return media.id, run.id, {"priya": priya.id, "placeholder": placeholder.id}


def _header(html: str) -> str:
    """The one-line header and what follows it, up to the editor island."""
    start = html.find('<div class="editor-headline">')
    return html[start : html.find('data-island="media-editor"')]


def _props(html: str, island: str) -> dict[str, object]:
    anchor = html.find(f'data-island="{island}"')
    assert anchor >= 0, island
    start = html.find("data-props='", anchor) + len("data-props='")
    end = html.find("'", start)
    props: dict[str, object] = json.loads(html[start:end])
    return props


def test_placeholder_ids_follow_the_naming_rule(session_factory: sessionmaker[Session]) -> None:
    """Only an auto-created speaker still named ``Voice N`` is a placeholder."""
    with session_factory() as session:
        _media_id, run_id, ids = _seed(session)
        manual = Speaker(display_name="Voice 4")
        renamed = Speaker(display_name="Sam")
        linked = Speaker(display_name="Voice 5")
        session.add_all([manual, renamed])
        session.flush()
        # Auto-created then renamed: no longer a placeholder.
        _auto_enroll(session, run_id, "SPEAKER_00", renamed, "created")
        # A linked speaker existed before the pass that matched it, so it is
        # committed first (creation is proven by sharing the transaction, #881).
        session.add(linked)
        session.commit()
        # Linked, not created, by auto-enrollment: an existing identity.
        _auto_enroll(session, run_id, "SPEAKER_01", linked, "linked")
        # "created" evidence, but the decision is not the auto-enroll job's own
        # (another operator): not a placeholder. The idempotency key is not
        # part of the rule since its format gained a cycle (#881); only the
        # auto-enroll stage writes the system operator's rows.
        other_operator = Speaker(display_name="Voice 9")
        session.add_all([other_operator])
        session.flush()
        for speaker, label, operator, key in (
            (other_operator, "SPEAKER_03", "seed", auto_enroll_key(run_id, "SPEAKER_03", 1)),
        ):
            record_decision(
                session,
                pipeline_run_id=run_id,
                diarization_label=label,
                speaker_id=speaker.id,
                decision=Decision.AUTO_ENROLL,
                operator=operator,
                idempotency_key=key,
            )
            session.add(
                AutoEnrollEvidence(
                    pipeline_run_id=run_id,
                    diarization_label=label,
                    decision="created",
                    reason="synthetic",
                )
            )
        session.commit()
        roster = list(session.query(Speaker).all())
        assert placeholder_speaker_ids(session, roster) == {ids["placeholder"]}
        assert placeholder_speaker_ids(session, []) == set()


def test_editor_opens_on_a_one_line_header(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media_id, run_id, _ids = _seed(session)
        session.add(
            PipelineRun(
                media_item_id=media_id,
                status=RunStatus.FAILED.value,
                created_at=datetime(2026, 11, 1, tzinfo=UTC),
            )
        )
        session.commit()
    html = _client(session_factory).get(f"/media/{media_id}/editor", auth=CREDS).text

    start = html.find('<div class="editor-headline">')
    head = html[start : html.find('data-island="media-editor"')]
    assert head, "the one-line header renders"
    assert "0:11" in head
    assert f'href="/runs/{run_id}"' in head and "Run details" in head
    assert "<summary>Notes</summary>" in head
    assert 'action="/runs/' in head and "Save notes" in head
    assert "<summary>Other runs (1)</summary>" in head
    # The three metadata cards are gone; their content lives in the header.
    assert "<h2>Media</h2>" not in html
    assert "<h2>Run</h2>" not in html


def test_notes_disclosure_says_when_notes_exist(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media_id, run_id, _ids = _seed(session)
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.operator_notes = "Interview with the harbour master."
        session.commit()
    html = _client(session_factory).get(f"/media/{media_id}/editor", auth=CREDS).text
    assert "<summary>Notes (added)</summary>" in html
    assert "Interview with the harbour master." in html


def test_header_panels_close_each_other(session_factory: sessionmaker[Session]) -> None:
    """The header's disclosures share one ``name``, so opening one closes the
    others (native exclusive accordion) and they never stack over the editor."""
    with session_factory() as session:
        media_id, _run_id, _ids = _seed(session)
        session.add(PipelineRun(media_item_id=media_id, status=RunStatus.FAILED.value))
        session.commit()
    html = _client(session_factory).get(f"/media/{media_id}/editor", auth=CREDS).text
    head = _header(html)
    assert head.count('<details class="editor-pop" name="editor-pop">') == 2
    assert '<details class="editor-pop">' not in head


def test_run_error_shows_below_the_header(session_factory: sessionmaker[Session]) -> None:
    error = "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB"
    with session_factory() as session:
        media_id, _run_id, _ids = _seed(session)
        failed = PipelineRun(media_item_id=media_id, status=RunStatus.FAILED.value, error=error)
        session.add(failed)
        session.commit()
        failed_id = failed.id
    html = _client(session_factory).get(
        f"/media/{media_id}/editor?run={failed_id}", auth=CREDS
    ).text
    nerr = normalize_error(error)
    assert nerr is not None
    headline_end = html.find("</div>", html.find('<div class="editor-headline">'))
    notice = html.find('<div class="notice text-sm" role="note">', headline_end)
    assert notice > headline_end, "the run error renders under the header line"
    block = html[notice : html.find("</div>", notice)]
    assert nerr.label in block
    if nerr.hint:
        assert nerr.hint in block
    if nerr.raw != nerr.label:
        assert "<summary>Details</summary>" in block and "CUDA out of memory" in block


def test_read_only_viewer_sees_notes_but_no_form(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as session:
        media_id, run_id, _ids = _seed(session)
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.operator_notes = "Two speakers, one phone line."
        session.commit()
    client = _viewer_client(session_factory, tmp_path)
    html = client.get(f"/media/{media_id}/editor").text
    head = _header(html)
    assert "<summary>Notes (added)</summary>" in head
    assert "Two speakers, one phone line." in head
    assert "Save notes" not in head and 'action="/runs/' not in head


def test_read_only_viewer_gets_no_empty_notes_panel(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as session:
        media_id, _run_id, _ids = _seed(session)
    client = _viewer_client(session_factory, tmp_path)
    html = client.get(f"/media/{media_id}/editor").text
    head = _header(html)
    assert head, "the header renders for a viewer"
    assert "<summary>Notes" not in head
    assert "No notes." not in html


def test_no_selected_run_shows_the_run_chooser(session_factory: sessionmaker[Session]) -> None:
    """With no completed run and none asked for, the page offers the runs."""
    with session_factory() as session:
        media = MediaItem(source_path=f"audit/{uuid.uuid4().hex}.wav", duration_seconds=4.0)
        session.add(media)
        session.flush()
        failed = PipelineRun(media_item_id=media.id, status=RunStatus.FAILED.value)
        session.add(failed)
        session.commit()
        media_id, failed_id = media.id, failed.id
    html = _client(session_factory).get(f"/media/{media_id}/editor", auth=CREDS).text
    assert "<h2>Runs</h2>" in html
    card = html[html.find("<h2>Runs</h2>") :]
    assert f"?run={failed_id}" in card[: card.find("</div>")]
    head = html[html.find('<div class="editor-headline">') : html.find("<h2>Runs</h2>")]
    assert "<summary>Notes" not in head and "Run details" not in head
    assert 'data-island="media-editor"' not in html


def test_island_names_voices_like_the_transcript(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media_id, run_id, ids = _seed(session)
        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label="SPEAKER_00",
            speaker_id=ids["priya"],
            decision=Decision.ASSIGN,
            operator="seed",
            idempotency_key=str(uuid.uuid4()),
        )
        session.commit()
    html = _client(session_factory).get(f"/media/{media_id}/editor", auth=CREDS).text
    props = _props(html, "media-editor")

    names = {s["label"]: s["displayName"] for s in props["labelStates"]}  # type: ignore[attr-defined,index]
    assert names == {"SPEAKER_00": "Priya", "SPEAKER_01": "Voice 2"}
    flags = {s["displayName"]: s["placeholder"] for s in props["speakers"]}  # type: ignore[attr-defined,index]
    assert flags == {"Priya": False, "Voice 7": True}
    turns = props["turns"]
    assert [t["label"] for t in turns] == ["SPEAKER_01", "SPEAKER_00"]  # type: ignore[attr-defined,index]

    timeline = _props(html, "speaker-timeline")
    lanes = {lane["label"]: lane["display_name"] for lane in timeline["lanes"]}  # type: ignore[attr-defined,index]
    assert lanes == {"SPEAKER_00": "Priya", "SPEAKER_01": "Voice 2"}
    # The JS-off timeline list uses the same names, not the raw labels.
    fallback = html[html.find('data-island="speaker-timeline"') :]
    fallback = fallback[fallback.find("<ul") : fallback.find("</ul>")]
    assert "Priya (0m 7s)" in fallback and "Voice 2 (0m 3s)" in fallback
    assert "SPEAKER_" not in fallback


def test_labels_response_carries_display_names_and_placeholders(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _media_id, run_id, _ids = _seed(session)
    resp = _client(session_factory).get(f"/review/{run_id}/labels", auth=CREDS)
    assert resp.status_code == 200
    data = resp.json()
    assert {s["label"]: s["displayName"] for s in data["labels"]} == {
        "SPEAKER_00": "Voice 1",
        "SPEAKER_01": "Voice 2",
    }
    assert {s["displayName"]: s["placeholder"] for s in data["speakers"]} == {
        "Priya": False,
        "Voice 7": True,
    }


def _seed_rulings(session: Session) -> tuple[uuid.UUID, uuid.UUID]:
    """Two labels on Priya, one ruled unknown, one excluded, one left open."""
    media_id, run_id, ids = _seed(session)
    for index, label in enumerate(("SPEAKER_02", "SPEAKER_03", "SPEAKER_04"), start=2):
        _turn(session, run_id, index, label, 4.0 + index)
    session.flush()
    _decide(session, run_id, "SPEAKER_00", Decision.ASSIGN, ids["priya"])
    _decide(session, run_id, "SPEAKER_01", Decision.ASSIGN, ids["priya"])
    _decide(session, run_id, "SPEAKER_02", Decision.UNKNOWN)
    _decide(session, run_id, "SPEAKER_03", Decision.EXCLUDE)
    session.commit()
    return media_id, run_id


_RULED_NAMES = {
    "SPEAKER_00": "Priya",
    "SPEAKER_01": "Priya",
    "SPEAKER_02": "Voice 3 (can't tell)",
    "SPEAKER_03": "Voice 4 (not a person)",
    "SPEAKER_04": "Voice 5",
}


def test_editor_names_every_kind_of_ruling(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media_id, _run_id = _seed_rulings(session)
    html = _client(session_factory).get(f"/media/{media_id}/editor", auth=CREDS).text
    props = _props(html, "media-editor")
    names = {s["label"]: s["displayName"] for s in props["labelStates"]}  # type: ignore[attr-defined,index]
    assert names == _RULED_NAMES
    lanes = _props(html, "speaker-timeline")["lanes"]
    assert {lane["label"]: lane["display_name"] for lane in lanes} == _RULED_NAMES  # type: ignore[attr-defined,index]


def test_labels_route_names_every_kind_of_ruling(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        _media_id, run_id = _seed_rulings(session)
    data = _client(session_factory).get(f"/review/{run_id}/labels", auth=CREDS).json()
    assert {s["label"]: s["displayName"] for s in data["labels"]} == _RULED_NAMES

