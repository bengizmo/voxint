"""The editor's word-marks read names the words whose speaker is unclear (slice 8)."""

import uuid

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration import test_segment_undo
from tests.integration.test_word_mark_api import get_marks
from voxint.adjudication.ledger import record_decision
from voxint.db.models import (
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    SegmentSplitBoundary,
    Speaker,
    TranscriptSegment,
)

doubt_client = test_segment_undo.client


def _seed(session: Session, *, rule_line: bool = False) -> tuple[uuid.UUID, uuid.UUID]:
    """Alex speaks 0-1.2 s and Sam 1.6-3 s: " together" (1.1-1.9 s) is said
    over both; " now" (1.25-1.55 s) lies between their turns, where they
    disagree."""
    media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
    session.add(media)
    session.flush()
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    session.add(run)
    session.flush()
    speakers = [Speaker(display_name=name) for name in ("Alex", "Sam")]
    session.add_all(speakers)
    session.flush()
    for i, (start, end) in enumerate([(0.0, 1.2), (1.6, 3.0)]):
        label = f"SPEAKER_{i:02}"
        session.add(DiarizationTurn(pipeline_run_id=run.id, turn_index=i, start_seconds=start,
                                    end_seconds=end, label=label, skip_reason="too_short"))
        record_decision(session, pipeline_run_id=run.id, diarization_label=label,
                        decision=Decision.ASSIGN, speaker_id=speakers[i].id, operator="test",
                        idempotency_key=str(uuid.uuid4()))
    seg = TranscriptSegment(
        pipeline_run_id=run.id, segment_index=0, start_seconds=0, end_seconds=2.5,
        diarization_label="SPEAKER_00", raw_text=" We go now together",
        words=[{"word": " We", "start": 0.0, "end": 0.4},
               {"word": " go", "start": 0.4, "end": 0.9},
               {"word": " now", "start": 1.25, "end": 1.55},
               {"word": " together", "start": 1.6, "end": 2.4}],
    )
    session.add(seg)
    session.flush()
    if rule_line:
        record_decision(session, pipeline_run_id=run.id, diarization_label="SPEAKER_00",
                        transcript_segment_id=seg.id, decision=Decision.ASSIGN,
                        speaker_id=speakers[0].id, operator="test",
                        idempotency_key=str(uuid.uuid4()))
    session.commit()
    return run.id, seg.id


def test_a_word_no_voice_covers_is_named_with_its_reason(
    session_factory: sessionmaker[Session], doubt_client: TestClient,
) -> None:
    with session_factory() as session:
        run_id, segment_id = _seed(session)
    payload = get_marks(doubt_client, run_id)
    (emission,) = payload["emissions"]
    assert emission["segmentId"] == str(segment_id)
    # Only the doubted word is listed unfocused, with its shown-text offsets.
    assert [(u["start"], u["from"], u["to"], u["speakerDoubt"]) for u in emission["units"]] == [
        (2, 7, 10, "unsupported"),
    ]
    # Focused, every unit is listed and the clear ones carry no doubt.
    focused = get_marks(doubt_client, run_id, segment_id)["emissions"][0]["units"]
    assert [u["speakerDoubt"] for u in focused] == [None, None, "unsupported", None]


def test_two_voices_at_once_are_not_shown(
    session_factory: sessionmaker[Session], doubt_client: TestClient,
) -> None:
    # The projection still computes OVERLAP; the editor leaves it out (slice 8
    # measurement: too many marks, too few of them wrong).
    with session_factory() as session:
        run_id, segment_id = _seed(session)
        session.add(DiarizationTurn(pipeline_run_id=run_id, turn_index=2, start_seconds=0.0,
                                    end_seconds=0.9, label="SPEAKER_01",
                                    skip_reason="too_short"))
        session.commit()
    focused = get_marks(doubt_client, run_id, segment_id)["emissions"][0]["units"]
    assert [u["speakerDoubt"] for u in focused] == [None, None, "unsupported", None]


def test_a_line_ruling_settles_its_words(
    session_factory: sessionmaker[Session], doubt_client: TestClient,
) -> None:
    with session_factory() as session:
        run_id, _ = _seed(session, rule_line=True)
    payload = get_marks(doubt_client, run_id)
    assert all(u["speakerDoubt"] is None for e in payload["emissions"] for u in e["units"])


def test_a_split_piece_keeps_its_doubt_under_the_parents_word_numbers(
    session_factory: sessionmaker[Session], doubt_client: TestClient,
) -> None:
    # A cut before " now" leaves an unruled piece projected over its own
    # words: the doubted word keeps its parent token number and its offsets
    # address the piece's own shown text.
    with session_factory() as session:
        run_id, segment_id = _seed(session)
        session.add(SegmentSplitBoundary(
            id=uuid.uuid4(), pipeline_run_id=run_id, parent_segment_id=segment_id,
            word_index=2, operator="test",
        ))
        session.commit()
    emissions = get_marks(doubt_client, run_id)["emissions"]
    assert [(e["wordStart"], [(u["start"], u["from"], u["to"], u["speakerDoubt"])
                              for u in e["units"]]) for e in emissions] == [
        (2, [(2, 0, 3, "unsupported")]),
    ]
