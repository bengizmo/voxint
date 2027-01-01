"""The editor's heard-name chip (#833) against real Postgres.

The chip is computed on render from the transcript as it stands: the
operator's correction or the raw ASR text (never the LLM-enhanced text), only
lines still attributed to their own voice, only unresolved voices, English
runs with a confident detection score, and never with a button when the name
already belongs to someone. A click is the ordinary enroll; nothing here
writes.
"""

import dataclasses
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.auto_saved import store_auto_save
from tests.integration.conftest import seed_onboarded
from tests.integration.test_review_api import _CSRF_KEY, SPACE, claim_token, unit
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.resolver import label_states
from voxint.adjudication.review_state import set_correction
from voxint.adjudication.transcript import TranscriptText, attributed_transcript
from voxint.adjudication.voice_names import run_voice_names
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_CLAIM, mint_csrf_token
from voxint.api.heard_names_view import heard_name_payloads
from voxint.config import Settings
from voxint.db.models import (
    AdjudicationDecision,
    AutoEnrollEvidence,
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    SpeakerEmbedding,
    SpeakerNameEvent,
    TranscriptSegment,
)
from voxint.speakers.auto_enroll import auto_enroll_key

CREDS = ("reviewer", "s3cret")

Line = tuple[str, str, str | None]  # label, raw_text, enhanced_text


def _settings(media_root: Path, **overrides: Any) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=media_root,
        review_claim_ttl_seconds=600,
        csrf_secret=_CSRF_KEY,
        **overrides,
    )


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    test_client = TestClient(
        create_app(settings=_settings(tmp_path), session_factory=session_factory)
    )
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _seed(
    session: Session,
    lines: list[Line],
    *,
    language: str | None = "en",
    probability: float | None = 0.97,
) -> tuple[uuid.UUID, uuid.UUID]:
    """A completed run with one line per entry and an enrollable voice per label."""
    media = MediaItem(source_path=f"heard/{uuid.uuid4().hex}.wav", duration_seconds=60.0)
    session.add(media)
    session.flush()
    run = PipelineRun(
        media_item_id=media.id,
        status=RunStatus.COMPLETED.value,
        created_at=datetime(2026, 12, 1, tzinfo=UTC),
        detected_language=language,
        detected_language_probability=probability,
    )
    session.add(run)
    session.flush()
    labels = sorted({label for label, _raw, _enhanced in lines})
    for index, (label, raw, enhanced) in enumerate(lines):
        session.add(
            TranscriptSegment(
                pipeline_run_id=run.id,
                segment_index=index,
                start_seconds=float(index * 10),
                end_seconds=float(index * 10 + 8),
                raw_text=raw,
                enhanced_text=enhanced,
                diarization_label=label,
            )
        )
        session.add(
            DiarizationTurn(
                pipeline_run_id=run.id,
                turn_index=index,
                start_seconds=float(index * 10),
                end_seconds=float(index * 10 + 8),
                label=label,
                embedding=unit(labels.index(label)),
                embedding_space=SPACE,
            )
        )
    session.commit()
    return media.id, run.id


def _labels_from_page(client: TestClient, media_id: uuid.UUID) -> dict[str, dict[str, Any]]:
    html = client.get(f"/media/{media_id}/editor").text
    anchor = html.find('data-island="media-editor"')
    assert anchor >= 0
    start = html.find("data-props='", anchor) + len("data-props='")
    props = json.loads(html[start : html.find("'", start)])
    return {state["label"]: state for state in props["labelStates"]}


def _heard(client: TestClient, media_id: uuid.UUID) -> dict[str, Any]:
    return {
        label: state["heardName"]
        for label, state in _labels_from_page(client, media_id).items()
        if state["heardName"] is not None
    }


INTRO: list[Line] = [
    ("SPEAKER_00", "Hi, I'm Priya, I run the lab.", None),
    ("SPEAKER_01", "Nice to meet you.", None),
]


def test_the_page_carries_the_chip_for_the_introducing_voice(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        media_id, run_id = _seed(session, INTRO)
        segment_id = session.scalar(
            select(TranscriptSegment.id).where(
                TranscriptSegment.pipeline_run_id == run_id,
                TranscriptSegment.segment_index == 0,
            )
        )
    heard = _heard(client, media_id)
    assert set(heard) == {"SPEAKER_00"}
    chip = heard["SPEAKER_00"]
    assert chip["name"] == "Priya"
    assert chip["quote"]["name"] == "Priya"
    assert chip["quote"]["before"].endswith("I'm ")
    assert chip["start"] == 0.0
    assert chip["segmentId"] == str(segment_id)
    assert chip["wordStart"] is None
    assert chip["lineText"] == "Hi, I'm Priya, I run the lab."
    assert chip["blocked"] is None


def test_enhanced_text_is_never_evidence(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        media_id, _ = _seed(
            session,
            [
                ("SPEAKER_00", "hi im pria", "Hi, I'm Priya."),
                ("SPEAKER_01", "Nice to meet you.", None),
            ],
        )
    assert _heard(client, media_id) == {}


def test_raw_text_is_evidence_and_the_shown_text_is_the_staleness_key(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        media_id, _ = _seed(
            session,
            [
                ("SPEAKER_00", "Hi, I'm Priya.", "Hi, I am Priya!"),
                ("SPEAKER_01", "Nice to meet you.", None),
            ],
        )
    chip = _heard(client, media_id)["SPEAKER_00"]
    assert chip["name"] == "Priya"
    assert chip["quote"] == {"before": "Hi, I'm ", "name": "Priya", "after": "."}
    assert chip["lineText"] == "Hi, I am Priya!"


def test_an_operator_correction_is_evidence(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        media_id, run_id = _seed(
            session,
            [("SPEAKER_00", "Hi, I'm Pria.", None), ("SPEAKER_01", "Hello.", None)],
        )
        segment = session.scalars(
            select(TranscriptSegment).where(
                TranscriptSegment.pipeline_run_id == run_id,
                TranscriptSegment.segment_index == 0,
            )
        ).one()
        set_correction(session, segment=segment, text="Hi, I'm Priya.")
        session.commit()
    assert _heard(client, media_id)["SPEAKER_00"]["name"] == "Priya"


@pytest.mark.parametrize(
    ("language", "probability"),
    [("es", 0.99), ("en", None), ("en", 0.5), (None, None)],
)
def test_language_gate_on_the_run(
    client: TestClient,
    session_factory: sessionmaker[Session],
    language: str | None,
    probability: float | None,
) -> None:
    with session_factory() as session:
        media_id, _ = _seed(session, INTRO, language=language, probability=probability)
    assert _heard(client, media_id) == {}


def test_name_suggestions_switched_off_means_no_chip(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    off = TestClient(
        create_app(
            settings=_settings(tmp_path, enrichment_names_enabled=False),
            session_factory=session_factory,
        )
    )
    off.auth = CREDS
    seed_onboarded(session_factory)
    with session_factory() as session:
        media_id, _ = _seed(session, INTRO)
    assert _heard(off, media_id) == {}


@pytest.mark.parametrize(
    ("owner_name", "archived", "blocked"),
    [
        ("Priya", False, "name_taken"),
        ("priya", False, "name_taken"),
        ("Priya", True, "name_unavailable"),
    ],
)
def test_a_name_someone_already_has_shows_the_line_without_a_button(
    client: TestClient,
    session_factory: sessionmaker[Session],
    owner_name: str,
    archived: bool,
    blocked: str,
) -> None:
    with session_factory() as session:
        media_id, _ = _seed(session, INTRO)
        session.add(
            Speaker(
                display_name=owner_name,
                deleted_at=datetime(2026, 12, 2, tzinfo=UTC) if archived else None,
            )
        )
        session.commit()
    chip = _heard(client, media_id)["SPEAKER_00"]
    assert chip["blocked"] == blocked


def test_the_clash_check_folds_apostrophes_and_spacing(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        media_id, _ = _seed(
            session,
            [("SPEAKER_00", "Hi, I'm Liam O'Neil.", None), ("SPEAKER_01", "Hello.", None)],
        )
        session.add(Speaker(display_name="liam  O\u2019Neil"))
        session.commit()
    chip = _heard(client, media_id)["SPEAKER_00"]
    assert chip["name"] == "Liam O'Neil"
    assert chip["blocked"] == "name_taken"


def test_an_active_owner_wins_over_an_archived_one(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        media_id, _ = _seed(session, INTRO)
        session.add_all(
            [
                Speaker(display_name="PRIYA", deleted_at=datetime(2026, 12, 2, tzinfo=UTC)),
                Speaker(display_name="Priya"),
            ]
        )
        session.commit()
    assert _heard(client, media_id)["SPEAKER_00"]["blocked"] == "name_taken"


def test_a_confirmable_match_blocks_the_button(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    with session_factory() as session:
        _, run_id = _seed(session, INTRO)
        sam = Speaker(display_name="Sam")
        priya = Speaker(display_name="Priya")
        session.add_all([sam, priya])
        session.commit()
        run = session.get(PipelineRun, run_id)
        assert run is not None
        states = label_states(session, run_id)

        def _with_candidate(speaker: Speaker, name: str) -> list[Any]:
            return [
                dataclasses.replace(
                    s,
                    candidate_speaker_id=speaker.id,
                    candidate_speaker_name=name,
                    candidate_prompt_allowed=True,
                )
                if s.label == "SPEAKER_00"
                else s
                for s in states
            ]

        lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
        names = run_voice_names(session, run_id)
        other = heard_name_payloads(
            session, run, _with_candidate(sam, "Sam"), settings, lines, names
        )
        assert other["SPEAKER_00"]["blocked"] == "voice_match"
        # The match already is the heard name: Confirm names them, the line backs it.
        same = heard_name_payloads(
            session, run, _with_candidate(priya, "priya"), settings, lines, names
        )
        assert same["SPEAKER_00"]["blocked"] == "voice_agrees"


def test_a_line_given_to_someone_else_is_not_the_voices_line(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        media_id, run_id = _seed(session, INTRO)
        sam = Speaker(display_name="Sam")
        session.add(sam)
        session.flush()
        segment_id = session.scalar(
            select(TranscriptSegment.id).where(
                TranscriptSegment.pipeline_run_id == run_id,
                TranscriptSegment.segment_index == 0,
            )
        )
        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label="SPEAKER_00",
            decision=Decision.ASSIGN,
            speaker_id=sam.id,
            transcript_segment_id=segment_id,
            operator="seed",
            idempotency_key=str(uuid.uuid4()),
        )
        session.commit()
    assert _heard(client, media_id) == {}


def test_two_voices_claiming_one_name_get_no_chip(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        media_id, _ = _seed(
            session,
            [
                ("SPEAKER_00", "Hi, I'm Priya.", None),
                ("SPEAKER_01", "My name is Priya Sharma.", None),
            ],
        )
    assert _heard(client, media_id) == {}


def test_a_saved_placeholder_voice_gets_a_placeholder_chip(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """An unnamed auto-saved "Voice N" now gets the chip too; its click goes
    through the shared naming path, which renames the placeholder in place."""
    with session_factory() as session:
        media_id, run_id = _seed(session, INTRO)
        placeholder = Speaker(display_name="Voice 3")
        session.add(placeholder)
        session.flush()
        store_auto_save(
            session,
            record_decision(
                session,
                pipeline_run_id=run_id,
                diarization_label="SPEAKER_00",
                speaker_id=placeholder.id,
                decision=Decision.AUTO_ENROLL,
                operator="system:auto_enroll",
                idempotency_key=auto_enroll_key(run_id, "SPEAKER_00", 1),
            ),
        )
        session.add(
            AutoEnrollEvidence(
                pipeline_run_id=run_id,
                diarization_label="SPEAKER_00",
                decision="created",
                reason="synthetic",
            )
        )
        session.commit()
    chip = _heard(client, media_id)["SPEAKER_00"]
    assert chip["placeholder"] is True and chip["blocked"] is None
    # A person-named speaker that only looks like "Voice N" is not a placeholder.
    with session_factory() as session:
        session.add(
            SpeakerNameEvent(
                speaker_id=placeholder.id,
                kind="rename",
                old_name="Voice 3",
                new_name="Voice 3",
                placeholder=True,
                affected_run_ids=[],
                undo_expires_at=datetime.now(UTC),
                operator="ben",
                idempotency_key=uuid.uuid4().hex,
            )
        )
        # What the naming path writes with that event (migration 0079).
        named = session.get_one(Speaker, placeholder.id)
        named.is_placeholder = False
        session.commit()
    assert _heard(client, media_id) == {}


def test_the_click_is_the_ordinary_enroll_and_undo_brings_the_chip_back(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        media_id, run_id = _seed(session, INTRO)
    chip = _heard(client, media_id)["SPEAKER_00"]
    token = claim_token(client, run_id)
    # Exactly what typing the name and choosing Create posts.
    resp = client.post(
        f"/review/{run_id}/labels/SPEAKER_00/enroll",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": uuid.uuid4().hex,
            "display_name": chip["name"],
        },
        headers={"accept": "application/json"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    labels = {state["label"]: state for state in body["labels"]}
    assert labels["SPEAKER_00"]["resolution"] == "human_assign"
    assert labels["SPEAKER_00"]["displayName"] == "Priya"
    assert labels["SPEAKER_00"]["heardName"] is None
    assert body["undo"]["kind"] == "enroll"
    with session_factory() as session:
        priya = session.scalars(select(Speaker).where(Speaker.display_name == "Priya")).one()
        assert (
            session.scalar(
                select(func.count())
                .select_from(SpeakerEmbedding)
                .where(SpeakerEmbedding.speaker_id == priya.id)
            )
            == 1
        )
        assert (
            session.scalar(
                select(func.count())
                .select_from(AdjudicationDecision)
                .where(
                    AdjudicationDecision.pipeline_run_id == run_id,
                    AdjudicationDecision.speaker_id == priya.id,
                    AdjudicationDecision.decision == Decision.ASSIGN.value,
                )
            )
            == 1
        )

    undone = client.post(
        f"/review/{run_id}/undo/enroll",
        data={
            "token": token,
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            "decision_id": body["undo"]["decisionId"],
            "nonce": uuid.uuid4().hex,
        },
        headers={"accept": "application/json"},
    )
    assert undone.status_code == 200, undone.text
    after = {state["label"]: state for state in undone.json()["labels"]}
    assert after["SPEAKER_00"]["resolution"] == "unresolved"
    assert after["SPEAKER_00"]["heardName"]["name"] == "Priya"
    # Undoing an enrollment archives the person it created, as it does after a
    # typed Create, so the name now shows the line without the button.
    assert after["SPEAKER_00"]["heardName"]["blocked"] == "name_unavailable"
