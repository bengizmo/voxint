"""Which voices can't be saved as a new person, and why (#880 item 6).

The codes come from the enrollment's own test (eligible turns, then a non-zero
centroid), so a voice the label state flags is exactly one naming refuses. The
console shows the reason on the card before a name is typed, and a refusal
carries the same code with plain words.
"""

import uuid

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_editor_ux_batch3 import _props
from tests.integration.test_review_api import claim_token
from tests.integration.test_shared_naming import _form, client  # noqa: F401
from tests.integration.test_speaker_enrollment import (
    GATES,
    SPACE,
    add_turn,
    make_completed_run,
    unit,
)
from tests.integration.test_speakers_name_cli import rule
from voxint.adjudication.enrollment import NoSpeakerAudioError, enroll_new_speaker
from voxint.api.transcript_view import speaker_choices
from voxint.db.models import (
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    Speaker,
    TranscriptSegment,
)
from voxint.speakers.sample_problems import voice_sample_problems

JSON = {"accept": "application/json"}


def _skipped(session: Session, run_id: uuid.UUID, index: int, label: str, reason: str) -> None:
    session.add(
        DiarizationTurn(
            pipeline_run_id=run_id, turn_index=index, start_seconds=float(index * 20),
            end_seconds=float(index * 20) + 5.0, label=label, skip_reason=reason,
        )
    )


def test_each_voice_without_a_sample_gets_its_real_reason(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = make_completed_run(s)
        add_turn(s, run, 0, "OK")  # one clean sampled turn: has a sample
        _skipped(s, run, 1, "SHORT", "too_short")
        _skipped(s, run, 2, "SHORT", "too_short")
        _skipped(s, run, 3, "NOISY", "low_snr")
        _skipped(s, run, 4, "BOTH", "too_short")
        _skipped(s, run, 5, "BOTH", "low_snr")
        _skipped(s, run, 6, "OTHER", "something else")
        # Sampled, but every turn overlaps someone else past the 20% gate.
        add_turn(s, run, 7, "OVER", duration=8.0, overlap_seconds=4.0)
        # Mixed causes (review L1): one turn too short, the sampled one
        # overlapped. Neither one-cause sentence is true, so no_sample.
        _skipped(s, run, 10, "MIXED", "too_short")
        add_turn(s, run, 11, "MIXED", duration=8.0, overlap_seconds=4.0)
        # Sampled in two embedding spaces: matching drops the voice.
        add_turn(s, run, 12, "SPACES", vector=unit(5))
        add_turn(s, run, 13, "SPACES", vector=unit(6), space="other-space")
        # Sampled within the gate, but the two vectors cancel to zero.
        add_turn(s, run, 8, "ZERO", vector=unit(3))
        add_turn(s, run, 9, "ZERO", vector=[-v for v in unit(3)])
        s.flush()
        problems = voice_sample_problems(s, run, GATES)
        assert problems == {
            "SHORT": "too_short",
            "NOISY": "noisy",
            "BOTH": "short_or_noisy",
            "OTHER": "no_sample",
            "OVER": "overlapped",
            "ZERO": "unusable",
            "MIXED": "no_sample",
            "SPACES": "unusable",
        }
        # The same set enrollment refuses, voice by voice.
        for label in ["OK", *problems]:
            try:
                enroll_new_speaker(
                    s, run_id=run, diarization_label=label, display_name=f"P {label}",
                    operator="op", idempotency_key=uuid.uuid4().hex, gates=GATES,
                )
                refused = False
            except NoSpeakerAudioError:
                refused = True
            assert refused == (label in problems), label
        s.rollback()


def test_a_recording_with_no_samples_says_so(session_factory: sessionmaker[Session]) -> None:
    # The audit's case: voice matching never ran, so no turn was sampled for
    # any reason the voice model names (here the e2e seed's own skip text).
    with session_factory() as s:
        run = make_completed_run(s)
        for index in range(9):
            _skipped(s, run, index, "SPEAKER_00", "not sampled")
        s.flush()
        assert voice_sample_problems(s, run, GATES) == {"SPEAKER_00": "no_samples_in_recording"}
        s.rollback()


def _seed_unsampled_run(session_factory: sessionmaker[Session]) -> tuple[uuid.UUID, uuid.UUID]:
    """A run with nine lines of SPEAKER_00, 45 s, and no voice samples at all."""
    with session_factory() as s:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        s.add(media)
        s.flush()
        run = PipelineRun(media_item_id=media.id, status="completed")
        s.add(run)
        s.flush()
        for index in range(9):
            s.add(TranscriptSegment(
                pipeline_run_id=run.id, segment_index=index, start_seconds=index * 5.0,
                end_seconds=index * 5.0 + 5.0, raw_text=f"line {index}",
                diarization_label="SPEAKER_00",
            ))
            _skipped(s, run.id, index, "SPEAKER_00", "not sampled")
        s.commit()
        return run.id, media.id


def test_naming_refusal_and_label_state_carry_the_code(
    client: TestClient,  # noqa: F811
    session_factory: sessionmaker[Session],
) -> None:
    run, media = _seed_unsampled_run(session_factory)
    token = claim_token(client, run)
    labels = client.get(f"/review/{run}/labels", params={"token": token}, headers=JSON).json()
    assert labels["labels"][0]["sampleProblem"] == "no_samples_in_recording"
    # The editor page's first paint carries it too.
    page = client.get(f"/media/{media}/editor")
    states = _props(page.text, "media-editor")["labelStates"]
    assert [st["sampleProblem"] for st in states] == ["no_samples_in_recording"]  # type: ignore[attr-defined]

    with session_factory() as s:
        before = s.scalar(select(func.count()).select_from(Speaker))
    resp = client.post(
        f"/review/{run}/labels/SPEAKER_00/name",
        data=_form(token, display_name="Maria Chen"),
        headers=JSON,
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["reason"] == "no_samples_in_recording"
    assert body["detail"] == (
        "Voxint took no voice samples from this recording. This voice can't be saved "
        "as a new person, so choose someone already named instead."
    )
    # Never the old wording, which read as false for a voice with 45 s of speech.
    assert "too little" not in body["detail"]
    with session_factory() as s:
        assert s.scalar(select(func.count()).select_from(Speaker)) == before


def test_a_voice_with_a_sample_has_no_problem(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run = make_completed_run(s)
        add_turn(s, run, 0, "A", vector=unit(1), space=SPACE)
        _skipped(s, run, 1, "A", "too_short")
        s.flush()
        assert voice_sample_problems(s, run, GATES) == {}
        s.rollback()


def test_an_archived_name_is_refused_in_plain_words(
    client: TestClient,  # noqa: F811
    session_factory: sessionmaker[Session],
) -> None:
    # Review point (b): the card showed "speaker 'Maria Chen' is archived —
    # restore it instead of re-creating it".
    import datetime as dt

    with session_factory() as s:
        run = make_completed_run(s)
        add_turn(s, run, 0, "SPEAKER_00")
        s.add(Speaker(display_name="Maria Chen", deleted_at=dt.datetime.now(dt.UTC)))
        s.commit()
    token = claim_token(client, run)
    resp = client.post(
        f"/review/{run}/labels/SPEAKER_00/name",
        data=_form(token, display_name="Maria Chen"),
        headers=JSON,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == (
        "Maria Chen is archived. Restore them on the Speakers page if this is them, "
        "or choose another name."
    )


def test_a_merged_name_says_who_it_went_to(
    client: TestClient,  # noqa: F811
    session_factory: sessionmaker[Session],
) -> None:
    # Delta review D5: "Choose that person instead" never said who.
    import datetime as dt

    with session_factory() as s:
        run = make_completed_run(s)
        add_turn(s, run, 0, "SPEAKER_00")
        ada = Speaker(display_name="Ada")
        s.add(ada)
        s.flush()
        s.add(Speaker(display_name="Sam", merged_into_id=ada.id, merged_at=dt.datetime.now(dt.UTC)))
        s.commit()
    token = claim_token(client, run)
    resp = client.post(
        f"/review/{run}/labels/SPEAKER_00/name",
        data=_form(token, display_name="Sam"),
        headers=JSON,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == (
        "Sam was merged into Ada. Choose Ada instead, or choose another name."
    )


def test_an_auto_saved_voice_with_no_sample_is_renamed_in_place(
    client: TestClient,  # noqa: F811
    session_factory: sessionmaker[Session],
) -> None:
    # Browser lane bug 1: naming an auto-saved "Voice 7" renames that speaker,
    # so it needs no voice sample even when the voice has none to give.
    with session_factory() as s:
        run = make_completed_run(s)
        _skipped(s, run, 0, "SPEAKER_00", "too_short")
        voice = Speaker(display_name="Voice 7")
        s.add(voice)
        s.flush()
        rule(s, run, voice, Decision.AUTO_ENROLL, label="SPEAKER_00")
        voice_id = voice.id
        assert voice_sample_problems(s, run, GATES) == {"SPEAKER_00": "too_short"}
        # The pickers mark it a placeholder, which is what lets the card offer naming.
        assert {"id": str(voice_id), "displayName": "Voice 7", "placeholder": True} in (
            speaker_choices(s)
        )
        s.commit()
    token = claim_token(client, run)
    unconfirmed = client.post(
        f"/review/{run}/labels/SPEAKER_00/name",
        data=_form(token, display_name="Sam"),
        headers=JSON,
    )
    # A naming plan (#935: "name" for a saved voice), not a sample refusal.
    assert unconfirmed.status_code == 409, unconfirmed.text
    plan = unconfirmed.json()["plan"]
    assert plan["action"] == "name" and plan["placeholder"] is True
    resp = client.post(
        f"/review/{run}/labels/SPEAKER_00/name",
        data=_form(token, display_name="Sam", expected=plan["fingerprint"]),
        headers=JSON,
    )
    assert resp.status_code == 200, resp.text
    with session_factory() as s:
        renamed = s.get(Speaker, voice_id)
        assert renamed is not None and renamed.display_name == "Sam"
        named = select(func.count()).select_from(Speaker).where(Speaker.display_name == "Sam")
        assert s.scalar(named) == 1
