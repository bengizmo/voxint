"""A split piece with no ruling follows who spoke its own words (#901).

The audit's line: SPEAKER_00 (ruled Audit Person) says "Hey, Fever!" and
SPEAKER_01 (no ruling, shown as Voice 2) says "Pearl saw it.". The whisper
segment's own label is SPEAKER_02 (Voice 3), the voice of a later line. Before
#901, cutting the line before "Pearl" put both pieces under Voice 3 in every
download and dropped the editor's note. Now each unruled piece is projected
over its own words, exactly as a whole line is, and a ruling on the piece or on
the line still wins.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_editor_api import CREDS
from tests.integration.test_editor_api import _app as _editor_app
from tests.integration.test_editor_export_turns import _editor_segments
from tests.integration.test_translation_view_export import _build_client
from tests.integration.test_voice_split_exports import _bodies
from tests.integration.test_word_mark_surfaces import mark
from voxint.adjudication.attribution import walk_attributions
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.split_join import join_split, split_revision
from voxint.adjudication.splits import record_split
from voxint.adjudication.transcript import TranscriptText
from voxint.adjudication.turns import emission_anchors, export_walk, word_unit_times
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    TranscriptSegment,
    WordMarkAction,
)

FORMATS: list[tuple[str, str | None]] = [
    ("txt", None), ("txt", "clock"), ("txt", "turns"), ("md", "blocks"),
    ("srt", None), ("vtt", None), ("json", None),
]

# The audit line cut before "Pearl": each piece goes to the voice of its words.
SPLIT_AT_CHANGE: dict[tuple[str, str | None], str] = {
    ("txt", None): (
        "[     0.00      0.90] Audit Person: Hey, Fever!\n"
        "[     1.20      2.60] Voice 2: Pearl saw it.\n"
        "[     5.00      6.00] Voice 3:  Later.\n"
    ),
    ("txt", "clock"): (
        "[0:00] Audit Person: Hey, Fever!\n[0:01] Voice 2: Pearl saw it.\n[0:05] Voice 3: Later.\n"
    ),
    ("txt", "turns"): (
        "[00:00:00] Audit Person: Hey, Fever!\n\n"
        "[00:00:01] Voice 2: Pearl saw it.\n\n"
        "[00:00:05] Voice 3: Later.\n"
    ),
    ("md", "blocks"): (
        "## Audit Person\n\n> [00:00:00.000\u201300:00:00.900] Hey, Fever!\n\n"
        "## Voice 2\n\n> [00:00:01.200\u201300:00:02.600] Pearl saw it.\n\n"
        "## Voice 3\n\n> [00:00:05.000\u201300:00:06.000] Later.\n"
    ),
    ("srt", None): (
        "1\n00:00:00,000 --> 00:00:00,900\nAudit Person: Hey, Fever!\n\n"
        "2\n00:00:01,200 --> 00:00:02,600\nVoice 2: Pearl saw it.\n\n"
        "3\n00:00:05,000 --> 00:00:06,000\nVoice 3: Later.\n"
    ),
    ("vtt", None): (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:00.900\nAudit Person: Hey, Fever!\n\n"
        "00:00:01.200 --> 00:00:02.600\nVoice 2: Pearl saw it.\n\n"
        "00:00:05.000 --> 00:00:06.000\nVoice 3: Later.\n"
    ),
    # A piece whose words all belong to one voice is an ordinary line under
    # that voice: json's ``speaker`` names it and there is no ``voices`` list.
    ("json", None): json.dumps([
        {"start_seconds": 0.0, "end_seconds": 0.9, "speaker": "Audit Person",
         "text": "Hey, Fever!"},
        {"start_seconds": 1.2, "end_seconds": 2.6, "speaker": "Voice 2",
         "text": "Pearl saw it."},
        {"start_seconds": 5.0, "end_seconds": 6.0, "speaker": "Voice 3", "text": " Later."},
    ], indent=2) + "\n",
}

HEY = {"speaker": "Audit Person", "text": "Hey, Fever!", "start": 0.0}
PEARL = {"speaker": "Voice 2", "text": "Pearl saw it.", "start": 1.2}


def _seed(sf: sessionmaker[Session]) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    """The audit line (segment 0, label SPEAKER_02) and a later SPEAKER_02 line."""
    with sf() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        audit = Speaker(display_name="Audit Person")
        session.add(audit)
        session.flush()
        for i, (start, end) in enumerate([(0.0, 1.0), (1.0, 3.0), (5.0, 6.0)]):
            session.add(DiarizationTurn(
                pipeline_run_id=run.id, turn_index=i, start_seconds=start, end_seconds=end,
                label=f"SPEAKER_{i:02}", skip_reason="too_short",
            ))
        record_decision(session, pipeline_run_id=run.id, diarization_label="SPEAKER_00",
                        decision=Decision.ASSIGN, speaker_id=audit.id, operator="test",
                        idempotency_key=str(uuid.uuid4()))
        line = TranscriptSegment(
            pipeline_run_id=run.id, segment_index=0, start_seconds=0, end_seconds=3,
            diarization_label="SPEAKER_02", raw_text=" Hey, Fever! Pearl saw it.",
            words=[{"word": " Hey,", "start": 0.0, "end": 0.3},
                   {"word": " Fever!", "start": 0.3, "end": 0.9},
                   {"word": " Pearl", "start": 1.2, "end": 1.6},
                   {"word": " saw", "start": 1.6, "end": 2.0},
                   {"word": " it.", "start": 2.0, "end": 2.6}],
        )
        later = TranscriptSegment(
            pipeline_run_id=run.id, segment_index=1, start_seconds=5, end_seconds=6,
            diarization_label="SPEAKER_02", raw_text=" Later.",
            words=[{"word": " Later.", "start": 5.0, "end": 5.5}],
        )
        session.add_all([line, later])
        session.commit()
        return media.id, run.id, line.id


def _split(sf: sessionmaker[Session], segment_id: uuid.UUID, word_index: int) -> None:
    with sf() as session:
        segment = session.get(TranscriptSegment, segment_id)
        assert segment is not None
        assert record_split(session, parent=segment, word_index=word_index, operator="test")
        session.commit()


def _speaker_id(sf: sessionmaker[Session], name: str) -> uuid.UUID:
    with sf() as session:
        speaker = session.scalars(select(Speaker).where(Speaker.display_name == name)).one()
        return speaker.id


def _rule(
    sf: sessionmaker[Session], run_id: uuid.UUID, segment_id: uuid.UUID | None,
    speaker_id: uuid.UUID, *, label: str = "SPEAKER_02",
    words: tuple[int, int] | None = None,
) -> None:
    with sf() as session:
        record_decision(
            session, pipeline_run_id=run_id, diarization_label=label,
            transcript_segment_id=segment_id, decision=Decision.ASSIGN,
            speaker_id=speaker_id, operator="test", idempotency_key=str(uuid.uuid4()),
            start_word_index=words[0] if words else None,
            end_word_index=words[1] if words else None,
        )
        session.commit()


def _all(
    sf: sessionmaker[Session], run_id: uuid.UUID, **params: str,
) -> dict[tuple[str, str | None], str]:
    client = _build_client(sf)
    out = {}
    for fmt, style in FORMATS:
        query = {**params, **({"style": style} if style else {})}
        response = client.get(f"/review/{run_id}/export.{fmt}", params=query)
        assert response.status_code == 200, response.text
        out[fmt, style] = response.text
    return out


def _editor(sf: sessionmaker[Session], media_id: uuid.UUID) -> list[dict[str, Any]]:
    return [
        {k: s[k] for k in ("speaker", "text", "wordStart", "lineSpeaker", "exportTurns")}
        for s in _editor_segments(_editor_app(sf), media_id)
    ]


def _marked_notes(sf: sessionmaker[Session], run_id: uuid.UUID) -> dict[str, Any]:
    response = _editor_app(sf).get(f"/review/{run_id}/word-marks", auth=CREDS)
    assert response.status_code == 200, response.text
    turns: dict[str, Any] = response.json()["exportTurns"]
    return turns


@pytest.mark.parametrize(("fmt", "style"), FORMATS)
def test_each_piece_keeps_the_voice_of_its_words_on_every_surface(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    fmt: str, style: str | None,
) -> None:
    _, run_id, line_id = _seed(session_factory)
    _split(session_factory, line_id, 2)
    expected = SPLIT_AT_CHANGE[fmt, style].encode()
    assert _bodies(session_factory, monkeypatch, tmp_path, run_id, fmt, style) == [expected] * 3


def test_the_editor_names_each_pieces_voice(session_factory: sessionmaker[Session]) -> None:
    media_id, run_id, line_id = _seed(session_factory)
    before = _editor(session_factory, media_id)
    assert before[0]["exportTurns"] == [HEY, PEARL]
    _split(session_factory, line_id, 2)
    pieces = _editor(session_factory, media_id)
    # Each piece carries its own note, keyed by its own first word.
    assert [(p["wordStart"], p["lineSpeaker"], p["exportTurns"]) for p in pieces] == [
        (0, "Voice 3", [HEY]), (2, "Voice 3", [PEARL]), (None, None, None),
    ]
    assert _marked_notes(session_factory, run_id) == {
        f"{line_id}:0": [HEY], f"{line_id}:2": [PEARL],
    }


def test_a_piece_holding_two_voices_splits_like_a_whole_line(
    session_factory: sessionmaker[Session],
) -> None:
    # Cut before "it.": the first piece holds both voices, the second only Voice 2.
    media_id, run_id, line_id = _seed(session_factory)
    _split(session_factory, line_id, 4)
    pieces = _editor(session_factory, media_id)
    assert [p["exportTurns"] for p in pieces] == [
        [HEY, {"speaker": "Voice 2", "text": "Pearl saw", "start": 1.2}],
        [{"speaker": "Voice 2", "text": "it.", "start": 2.0}],
        None,
    ]
    first = json.loads(_all(session_factory, run_id)["json", None])[0]
    assert first["speaker"] == "Voice 3" and first["text"] == "Hey, Fever! Pearl saw"
    assert [(v["speaker"], v["text"]) for v in first["voices"]] == [
        ("Audit Person", "Hey, Fever!"), ("Voice 2", "Pearl saw"),
    ]


def test_a_piece_in_its_lines_own_voice_carries_no_note(
    session_factory: sessionmaker[Session],
) -> None:
    # Every word of the line in SPEAKER_02's turn: the pieces stay Voice 3.
    media_id, run_id, line_id = _seed(session_factory)
    with session_factory() as session:
        turns = session.scalars(select(DiarizationTurn).where(
            DiarizationTurn.pipeline_run_id == run_id,
        )).all()
        for turn in turns:
            turn.label = "SPEAKER_02"
        session.commit()
    _split(session_factory, line_id, 2)
    assert [p["exportTurns"] for p in _editor(session_factory, media_id)] == [None] * 3
    assert "voices" not in _all(session_factory, run_id)["json", None]


def test_rulings_win_over_the_projection(session_factory: sessionmaker[Session]) -> None:
    """Range ruling > whole-line ruling > projection > the line's label."""
    media_id, run_id, line_id = _seed(session_factory)
    _split(session_factory, line_id, 2)
    with session_factory() as session:
        session.add(Speaker(display_name="Whole Line"))
        session.add(Speaker(display_name="Just Pearl"))
        session.commit()
    _rule(session_factory, run_id, line_id, _speaker_id(session_factory, "Whole Line"))
    txt = _all(session_factory, run_id)["txt", None]
    assert txt.splitlines()[:2] == [
        "[     0.00      0.90] Whole Line: Hey, Fever!",
        "[     1.20      2.60] Whole Line: Pearl saw it.",
    ]
    assert [p["exportTurns"] for p in _editor(session_factory, media_id)] == [None] * 3
    _rule(session_factory, run_id, line_id, _speaker_id(session_factory, "Just Pearl"),
          words=(2, 5))
    txt = _all(session_factory, run_id)["txt", None]
    assert txt.splitlines()[:2] == [
        "[     0.00      0.90] Whole Line: Hey, Fever!",
        "[     1.20      2.60] Just Pearl: Pearl saw it.",
    ]


def test_a_range_ruling_on_one_piece_leaves_the_other_projected(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, run_id, line_id = _seed(session_factory)
    _split(session_factory, line_id, 2)
    _rule(session_factory, run_id, line_id, _speaker_id(session_factory, "Audit Person"),
          words=(2, 5))
    assert [p["exportTurns"] for p in _editor(session_factory, media_id)] == [
        [HEY], None, None,
    ]
    assert _all(session_factory, run_id)["txt", "turns"] == (
        "[00:00:00] Audit Person: Hey, Fever! Pearl saw it.\n\n[00:00:05] Voice 3: Later.\n"
    )


def test_a_later_relabel_moves_the_piece(session_factory: sessionmaker[Session]) -> None:
    # Naming SPEAKER_01 after the split reaches the piece: nothing was frozen.
    _, run_id, line_id = _seed(session_factory)
    _split(session_factory, line_id, 2)
    with session_factory() as session:
        session.add(Speaker(display_name="Pearl Teller"))
        session.commit()
    _rule(session_factory, run_id, None, _speaker_id(session_factory, "Pearl Teller"),
          label="SPEAKER_01")
    assert _all(session_factory, run_id)["txt", None].splitlines()[1] == (
        "[     1.20      2.60] Pearl Teller: Pearl saw it."
    )


def test_a_split_and_its_join_write_no_speaker_rulings_and_restore_the_bytes(
    session_factory: sessionmaker[Session],
) -> None:
    _, run_id, line_id = _seed(session_factory)
    before = _all(session_factory, run_id)

    def rulings() -> int:
        with session_factory() as session:
            return session.scalar(select(func.count()).select_from(AdjudicationDecision)) or 0

    count = rulings()
    _split(session_factory, line_id, 2)
    assert rulings() == count
    with session_factory() as session:
        segment = session.get(TranscriptSegment, line_id)
        assert segment is not None
        revision = split_revision(session, segment)
        assert revision is not None
        result = join_split(session, segment=segment, expected_revision=revision,
                            join_key=str(uuid.uuid4()), operator="test")
        session.commit()
    # No piece held a ruling, so the join resets nothing and writes nothing.
    assert result.resets == 0
    assert rulings() == count
    assert _all(session_factory, run_id) == before


def test_an_omit_mark_inside_a_piece_moves_that_pieces_note_and_caption(
    session_factory: sessionmaker[Session],
) -> None:
    # Omit "Pearl": the second piece now starts at "saw" (1.6 s) in the
    # editor's downloads, and only that piece's note follows.
    media_id, run_id, line_id = _seed(session_factory)
    _split(session_factory, line_id, 2)
    with session_factory() as session:
        mark(session, run_id, line_id, 2, WordMarkAction.OMIT)
    saw = {"speaker": "Voice 2", "text": "Saw it.", "start": 1.6}
    assert _marked_notes(session_factory, run_id) == {
        f"{line_id}:0": [HEY], f"{line_id}:2": [saw],
    }
    assert [p["exportTurns"] for p in _editor(session_factory, media_id)] == [[HEY], [saw], None]
    marked = _all(session_factory, run_id, marks="apply")
    assert marked["srt", None].split("\n\n")[1] == (
        "2\n00:00:01,600 --> 00:00:02,600\nVoice 2: Saw it."
    )
    assert marked["txt", "turns"].split("\n\n")[1] == "[00:00:01] Voice 2: Saw it."


def test_word_unit_times_cover_every_anchor_of_an_unruled_piece(
    session_factory: sessionmaker[Session],
) -> None:
    _, run_id, line_id = _seed(session_factory)
    _split(session_factory, line_id, 2)
    with session_factory() as session:
        emissions, lines = export_walk(session, run_id, text=TranscriptText.CORRECTED)
        pieces = [e for e in emissions if e.child is not None]
        assert [e.child.word_start for e in pieces if e.child] == [0, 2]
        for emission in pieces:
            times = word_unit_times(emission)
            anchors = emission_anchors(emission, text=TranscriptText.CORRECTED).anchors
            assert anchors
            assert set(times) == {(a.token_start, a.token_end) for a in anchors}
        assert word_unit_times(pieces[1]) == {(2, 3): (1.2, 1.6), (3, 4): (1.6, 2.0),
                                              (4, 5): (2.0, 2.6)}
        # The line's caption words carry the same timings.
        assert [(w.start_seconds, w.end_seconds) for w in lines[1].words] == [
            (1.2, 1.6), (1.6, 2.0), (2.0, 2.6),
        ]
    # A ruled piece keeps one interval: no unit times.
    _rule(session_factory, run_id, line_id, _speaker_id(session_factory, "Audit Person"),
          words=(2, 5))
    with session_factory() as session:
        ruled = [e for e in walk_attributions(session, run_id) if e.child is not None][1]
        assert word_unit_times(ruled) == {}


def _json_first(sf: sessionmaker[Session], run_id: uuid.UUID) -> dict[str, Any]:
    first: dict[str, Any] = json.loads(_all(sf, run_id, marks="apply")["json", None])[0]
    return first


@pytest.mark.parametrize(("omitted", "left"), [
    ((0, 1), {"speaker": "Voice 2", "text": "Pearl saw", "start": 1.2}),
    ((2, 3), HEY),
])
def test_marks_that_leave_one_other_voice_in_a_piece_name_that_voice(
    session_factory: sessionmaker[Session], omitted: tuple[int, int], left: dict[str, Any],
) -> None:
    # Cut before "it.": the first piece holds Audit Person and Voice 2, neither
    # of them the line's own voice. Omitting one voice's words leaves the other.
    _, run_id, line_id = _seed(session_factory)
    _split(session_factory, line_id, 4)
    with session_factory() as session:
        for index in omitted:
            mark(session, run_id, line_id, index, WordMarkAction.OMIT)
    assert _marked_notes(session_factory, run_id)[f"{line_id}:0"] == [left]
    first = _json_first(session_factory, run_id)
    assert (first["speaker"], first["text"]) == (left["speaker"], left["text"])
    assert "voices" not in first


@pytest.mark.parametrize("omit_own", [False, True])
def test_marks_on_a_piece_holding_its_lines_own_voice(
    session_factory: sessionmaker[Session], omit_own: bool,
) -> None:
    # SPEAKER_01's turn relabelled to the line's own SPEAKER_02: the first piece
    # holds Audit Person and the line's own Voice 3. Omitting Audit Person's
    # words leaves only the line's voice, so the note goes; omitting Voice 3's
    # leaves Audit Person alone, so the piece goes to Audit Person.
    _, run_id, line_id = _seed(session_factory)
    with session_factory() as session:
        turn = session.scalars(select(DiarizationTurn).where(
            DiarizationTurn.pipeline_run_id == run_id, DiarizationTurn.label == "SPEAKER_01",
        )).one()
        turn.label = "SPEAKER_02"
        session.commit()
    _split(session_factory, line_id, 4)
    assert _marked_notes(session_factory, run_id)[f"{line_id}:0"] == [
        HEY, {"speaker": "Voice 3", "text": "Pearl saw", "start": 1.2},
    ]
    with session_factory() as session:
        for index in ((2, 3) if omit_own else (0, 1)):
            mark(session, run_id, line_id, index, WordMarkAction.OMIT)
    notes = _marked_notes(session_factory, run_id)
    first = _json_first(session_factory, run_id)
    assert "voices" not in first
    if omit_own:
        assert notes[f"{line_id}:0"] == [HEY]
        assert (first["speaker"], first["text"]) == ("Audit Person", "Hey, Fever!")
    else:
        assert f"{line_id}:0" not in notes
        assert (first["speaker"], first["text"]) == ("Voice 3", "Pearl saw")
