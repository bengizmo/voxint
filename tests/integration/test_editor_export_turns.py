"""The editor names where an export splits a segment between speakers (#742)."""

import json
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_editor_api import CREDS, _app
from voxint.adjudication.ledger import record_decision
from voxint.api.transcript_view import _run_island_segments
from voxint.db.models import (
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    TranscriptSegment,
)


def _seed(
    session_factory: sessionmaker[Session], *, rule_first: bool
) -> tuple[uuid.UUID, uuid.UUID]:
    """Alex speaks 0-1 s and Sam 1-3 s. Segment 0 crosses the change; segment 1
    is Sam's alone."""
    with session_factory() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        speakers = [Speaker(display_name=name) for name in ("Alex", "Sam")]
        session.add_all(speakers)
        session.flush()
        for i, (speaker, (start, end)) in enumerate(zip(speakers, [(0.0, 1.0), (1.0, 3.0)],
                                                        strict=True)):
            label = f"SPEAKER_{i:02}"
            session.add(DiarizationTurn(pipeline_run_id=run.id, turn_index=i,
                                        start_seconds=start, end_seconds=end, label=label,
                                        skip_reason="too_short"))
            record_decision(session, pipeline_run_id=run.id, diarization_label=label,
                            decision=Decision.ASSIGN, speaker_id=speaker.id, operator="test",
                            idempotency_key=str(uuid.uuid4()))
        first = TranscriptSegment(
            pipeline_run_id=run.id, segment_index=0, start_seconds=0, end_seconds=2,
            diarization_label="SPEAKER_00", raw_text=" Good morning, thanks",
            words=[{"word": " Good", "start": 0.0, "end": 0.4},
                   {"word": " morning,", "start": 0.4, "end": 0.9},
                   {"word": " thanks", "start": 1.2, "end": 1.8}],
        )
        second = TranscriptSegment(
            pipeline_run_id=run.id, segment_index=1, start_seconds=2, end_seconds=3,
            diarization_label="SPEAKER_01", raw_text=" for joining.",
            words=[{"word": " for", "start": 2.0, "end": 2.3},
                   {"word": " joining.", "start": 2.3, "end": 2.9}],
        )
        session.add_all([first, second])
        session.flush()
        if rule_first:
            # A whole-segment ruling: the export keeps the line under one speaker.
            record_decision(session, pipeline_run_id=run.id, diarization_label="SPEAKER_00",
                            transcript_segment_id=first.id, decision=Decision.ASSIGN,
                            speaker_id=speakers[0].id, operator="test",
                            idempotency_key=str(uuid.uuid4()))
        session.commit()
        return media.id, run.id


def _editor_segments(client: TestClient, media_id: uuid.UUID) -> list[dict[str, Any]]:
    resp = client.get(f"/media/{media_id}/editor", auth=CREDS, follow_redirects=False)
    assert resp.status_code == 200
    text = resp.text
    anchor = text.find('data-island="media-editor"')
    start = text.find("data-props='", anchor) + len("data-props='")
    segments: list[dict[str, Any]] = json.loads(text[start:text.find("'", start)])["segments"]
    return segments


SPLIT = [
    {"speaker": "Alex", "text": "Good morning,", "start": 0.0},
    {"speaker": "Sam", "text": "thanks", "start": 1.2},
]


@pytest.mark.parametrize("rule_first", [False, True])
def test_editor_payload_carries_export_turns(
    session_factory: sessionmaker[Session], rule_first: bool
) -> None:
    media_id, run_id = _seed(session_factory, rule_first=rule_first)
    client = _app(session_factory)
    segments = _editor_segments(client, media_id)
    expected = None if rule_first else SPLIT
    assert [s["exportTurns"] for s in segments] == [expected, None]
    # The reconcile a split or relabel returns carries the same field, so a
    # live write and a reload agree.
    with session_factory() as session:
        reconciled = _run_island_segments(session, run_id)
    assert [s["exportTurns"] for s in reconciled] == [expected, None]
