"""A split piece with no ruling follows who spoke its own words (#901).

The audit's line: SPEAKER_00 (ruled Audit Person) says "Hey, Fever!" and
SPEAKER_01 (no ruling, shown as Voice 2) says "Pearl saw it.". The whisper
segment's own label is SPEAKER_02 (Voice 3), the voice of a later line. Before
#901, cutting the line before "Pearl" put both pieces under Voice 3 in every
download and dropped the editor's note. Now each unruled piece is projected
over its own words, exactly as a whole line is, and a ruling on the piece or on
the line still wins.

Since #935 the editor, the rail and every other reader also credit an unruled
piece to its own voice (the one holding most of its words' time), so the
editor's note appears only on a piece whose words hold another voice too.
"""

import json
import uuid
from datetime import UTC, datetime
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
from voxint.adjudication.split_join import join_split, pieces_token, split_revision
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
    # Each piece shows the voice of its words on its own badge (#935), so no
    # piece needs a note; the line's speaker stays Voice 3.
    assert [
        (p["wordStart"], p["speaker"], p["lineSpeaker"], p["exportTurns"]) for p in pieces
    ] == [
        (0, "Audit Person", "Voice 3", None), (2, "Voice 2", "Voice 3", None),
        (None, "Voice 3", None, None),
    ]
    assert _marked_notes(session_factory, run_id) == {}


def test_a_piece_holding_two_voices_splits_like_a_whole_line(
    session_factory: sessionmaker[Session],
) -> None:
    # Cut before "it.": the first piece holds both voices, the second only Voice 2.
    # The first piece goes to Audit Person, who speaks most of its time (0.9 s
    # against 0.8 s, #935), and keeps its note for the other voice.
    media_id, run_id, line_id = _seed(session_factory)
    _split(session_factory, line_id, 4)
    pieces = _editor(session_factory, media_id)
    assert [(p["speaker"], p["exportTurns"]) for p in pieces] == [
        ("Audit Person", [HEY, {"speaker": "Voice 2", "text": "Pearl saw", "start": 1.2}]),
        ("Voice 2", None),
        ("Voice 3", None),
    ]
    first = json.loads(_all(session_factory, run_id)["json", None])[0]
    assert first["speaker"] == "Audit Person" and first["text"] == "Hey, Fever! Pearl saw"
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
    # The unruled first piece shows its own voice, so it carries no note.
    assert [(p["speaker"], p["exportTurns"]) for p in _editor(session_factory, media_id)] == [
        ("Audit Person", None), ("Audit Person", None), ("Voice 3", None),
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
        pieces = pieces_token(session, segment)
        assert pieces is not None
        result = join_split(session, segment=segment, expected_revision=revision,
                            expected_pieces_token=pieces,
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
    # editor's downloads. Each piece already shows its own voice (#935), so
    # neither needs a note.
    media_id, run_id, line_id = _seed(session_factory)
    _split(session_factory, line_id, 2)
    with session_factory() as session:
        mark(session, run_id, line_id, 2, WordMarkAction.OMIT)
    assert _marked_notes(session_factory, run_id) == {}
    assert [p["exportTurns"] for p in _editor(session_factory, media_id)] == [None, None, None]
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


@pytest.mark.parametrize(("omitted", "left", "note"), [
    ((0, 1), {"speaker": "Voice 2", "text": "Pearl saw", "start": 1.2}, True),
    ((2, 3), HEY, False),
])
def test_marks_that_leave_one_other_voice_in_a_piece_name_that_voice(
    session_factory: sessionmaker[Session], omitted: tuple[int, int], left: dict[str, Any],
    note: bool,
) -> None:
    # Cut before "it.": the first piece holds Audit Person and Voice 2, neither
    # of them the line's own voice. Omitting one voice's words leaves the other.
    # The piece shows Audit Person (#935), so only a piece left to Voice 2
    # needs a note.
    _, run_id, line_id = _seed(session_factory)
    _split(session_factory, line_id, 4)
    with session_factory() as session:
        for index in omitted:
            mark(session, run_id, line_id, index, WordMarkAction.OMIT)
    assert _marked_notes(session_factory, run_id).get(f"{line_id}:0") == (
        [left] if note else None
    )
    first = _json_first(session_factory, run_id)
    assert (first["speaker"], first["text"]) == (left["speaker"], left["text"])
    assert "voices" not in first


@pytest.mark.parametrize("omit_own", [False, True])
def test_marks_on_a_piece_holding_its_lines_own_voice(
    session_factory: sessionmaker[Session], omit_own: bool,
) -> None:
    # SPEAKER_01's turn relabelled to the line's own SPEAKER_02: the first piece
    # holds Audit Person (0.9 s, so the piece shows Audit Person, #935) and the
    # line's own Voice 3 (0.8 s). Omitting Voice 3's words leaves only the
    # piece's voice, so the note goes; omitting Audit Person's leaves Voice 3
    # alone, so the downloads give the piece to Voice 3.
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
        assert f"{line_id}:0" not in notes
        assert (first["speaker"], first["text"]) == ("Audit Person", "Hey, Fever!")
    else:
        assert notes[f"{line_id}:0"] == [{"speaker": "Voice 3", "text": "Pearl saw", "start": 1.2}]
        assert (first["speaker"], first["text"]) == ("Voice 3", "Pearl saw")


# ---- One answer to who said a piece (#935) ----------------------------------
#
# A line diarized under A ("alpha bravo" | "golf hotel india") is cut before
# "golf". The second piece's words all sit in B's turn. A is Ada, B is Bea
# (label rulings), so with no ruling on the piece every reader must credit it
# to Bea: the editor's badge and colour, the rail, the attributed intervals,
# the speakers list, Explore, voice samples, insights, search paragraphs and
# every download.

QUIET_WORDS = [(" alpha", 0.0, 2.5), (" bravo", 2.5, 5.0), (" golf", 5.0, 6.5),
               (" hotel", 6.5, 8.0), (" india", 8.0, 10.0)]
# B owns the second piece's words; "pooled" gives them to B, C and A instead
# (1.5 s, 1.5 s and 2 s), with C resolved to Bea too; "unsupported" leaves
# them in no turn.
QUIET_TURNS = {
    "plain": [("A", 0, 5), ("B", 5, 10), ("A", 10, 15)],
    "pooled": [("A", 0, 5), ("B", 5, 6.5), ("C", 6.5, 8), ("A", 8, 10), ("A", 10, 15)],
    "unsupported": [("A", 0, 5), ("A", 10, 15)],
}


def _quiet_seed(
    sf: sessionmaker[Session], turns: str = "plain", *, name_b: bool = True,
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    with sf() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        ada, bea = Speaker(display_name="Ada"), Speaker(display_name="Bea")
        session.add_all([ada, bea])
        session.flush()
        for i, (label, start, end) in enumerate(QUIET_TURNS[turns]):
            session.add(DiarizationTurn(
                pipeline_run_id=run.id, turn_index=i, start_seconds=start, end_seconds=end,
                label=label, skip_reason="too_short",
            ))
        session.flush()
        rulings = [("A", ada.id)] + ([("B", bea.id)] if name_b else [])
        rulings += [("C", bea.id)] if turns == "pooled" else []
        for label, speaker_id in rulings:
            record_decision(session, pipeline_run_id=run.id, diarization_label=label,
                            decision=Decision.ASSIGN, speaker_id=speaker_id, operator="test",
                            idempotency_key=str(uuid.uuid4()))
        line = TranscriptSegment(
            pipeline_run_id=run.id, segment_index=0, start_seconds=0, end_seconds=10,
            diarization_label="A", raw_text="".join(w for w, _, _ in QUIET_WORDS),
            words=[{"word": w, "start": s, "end": e} for w, s, e in QUIET_WORDS],
        )
        later = TranscriptSegment(
            pipeline_run_id=run.id, segment_index=1, start_seconds=10, end_seconds=15,
            diarization_label="A", raw_text=" kilo lima",
            words=[{"word": " kilo", "start": 10.0, "end": 12.0},
                   {"word": " lima", "start": 12.0, "end": 14.0}],
        )
        session.add_all([line, later])
        session.commit()
        return media.id, run.id, line.id


QUIET_TXT = (
    "[     0.00      5.00] Ada: alpha bravo\n"
    "[     5.00     10.00] {piece}: golf hotel india\n"
    "[    10.00     15.00] Ada:  kilo lima\n"
)


def _surfaces(
    sf: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, media_id: uuid.UUID,
    run_id: uuid.UUID, line_id: uuid.UUID,
) -> dict[str, Any]:
    """The second piece's speaker as every reader shows it."""
    from voxint.adjudication.attribution import attributed_intervals
    from voxint.adjudication.transcript import attributed_transcript
    from voxint.adjudication.turns import translated_turns
    from voxint.api import speaker_insights
    from voxint.api.explore_query import KWICFilters, kwic_search
    from voxint.enrichment.producers.segment_embeddings import load_embedding_source
    from voxint.speakers.aggregate import aggregate_speakers
    from voxint.speakers.voice_sample import run_clean_spans

    names = {}
    with sf() as session:
        for speaker in session.scalars(select(Speaker)):
            names[speaker.id] = speaker.display_name
    out: dict[str, Any] = {}
    segments = _editor_segments(_editor_app(sf), media_id)
    piece = segments[1]
    out["editor"] = (piece["speaker"], piece["label"], piece["paletteIndex"])
    out["editor_note"] = piece["exportTurns"]
    with sf() as session:
        intervals = attributed_intervals(session, run_id)
        second = intervals[1]
        out["interval"] = (names.get(second.speaker_id), second.diarization_label)
        out["lines"] = [
            line.speaker for line in attributed_transcript(
                session, run_id, text=TranscriptText.CORRECTED)
        ]
        # A translation keeps each line whole under the line's speaker; the
        # turns group consecutive lines of one voice.
        texts = [f"text {i}" for i in range(len(out["lines"]))]
        out["translated"] = [
            turn.speaker for turn in translated_turns(session, run_id, texts)
        ]
        out["paragraphs"] = [p.speaker for p in load_embedding_source(session, run_id).paragraphs]
        aggregates = aggregate_speakers(session).by_speaker
        out["aggregate"] = {
            names[speaker_id]: (agg.seconds, agg.segments)
            for speaker_id, agg in aggregates.items()
            if speaker_id in names and any(a.run_id == run_id for a in agg.appearances)
        }
        out["samples"] = {
            names[speaker_id]: span
            for speaker_id, span in run_clean_spans(session, run_id, set(names)).items()
        }

        def explore(speaker: str | None) -> list[str | None]:
            speaker_id = next((k for k, v in names.items() if v == speaker), None)
            rows = kwic_search(session, KWICFilters(query="hotel", speaker_id=speaker_id)).rows
            return [row.speaker_name for row in rows if row.segment_id == line_id]

        out["explore"] = {who: explore(who) for who in (None, "Ada", "Bea")}
        monkeypatch.setattr(speaker_insights, "_MIN_SPEAKER_TOKENS", 1)
        monkeypatch.setattr(speaker_insights, "_MIN_SPEAKER_RECORDINGS", 1)
        insights = speaker_insights._batch_compute_all_speakers(
            session, [(run_id, media_id, datetime.now(UTC))],
        )
        out["insights"] = {
            names[speaker_id]: payload["speaker_token_count"]
            for speaker_id, payload in insights.items()
        }
    exports = _all(sf, run_id)
    out["txt"] = exports["txt", None]
    out["json"] = [o["speaker"] for o in json.loads(exports["json", None])]
    out["exports"] = exports
    return out


def _expect_piece(
    out: dict[str, Any], piece: str, label: str, *, divided: bool = False,
) -> None:
    """Every reader credits the second piece to ``piece`` (diarized ``label``).
    A ``divided`` piece holds two voices, so the plain downloads give each
    its share, under the piece's speaker."""
    palette = {"A": 0, "B": 1, "C": 2}
    assert out["editor"] == (piece, label, palette[label])
    assert out["interval"] == (piece, label)
    assert out["lines"] == ["Ada", piece, "Ada"]
    assert out["translated"] == (["Ada", piece, "Ada"] if piece != "Ada" else ["Ada"])
    assert out["json"] == ["Ada", piece, "Ada"]
    if not divided:
        assert out["txt"] == QUIET_TXT.format(piece=piece)
    if not divided and piece != "Ada":
        _expect_exports(out, piece)


def _expect_exports(out: dict[str, Any], piece: str) -> None:
    for (fmt, style), body in out["exports"].items():
        if fmt == "json":
            continue
        assert f"{piece}: golf hotel india" in body or (
            style == "blocks" and f"## {piece}\n\n> [00:00:05.000" in body
        ), (fmt, style)


def test_a_quiet_voice_owns_its_piece_on_every_surface(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
) -> None:
    media_id, run_id, line_id = _quiet_seed(session_factory)
    before = _surfaces(session_factory, monkeypatch, media_id, run_id, line_id)
    # Unsplit, the line is Ada's in the segment views, with Bea in its note.
    assert before["lines"] == ["Ada", "Ada"]
    assert before["aggregate"] == {"Ada": (15.0, 2)}
    assert before["explore"] == {None: ["Ada"], "Ada": ["Ada"], "Bea": []}
    _split(session_factory, line_id, 2)
    out = _surfaces(session_factory, monkeypatch, media_id, run_id, line_id)
    _expect_piece(out, "Bea", "B")
    # The editor shows the voice on the piece itself, so it needs no note.
    assert out["editor_note"] is None
    assert out["paragraphs"] == ["Ada", "Bea", "Ada"]
    assert out["aggregate"] == {"Ada": (10.0, 2), "Bea": (5.0, 1)}
    assert out["samples"] == {"Ada": (0.0, 5.0), "Bea": (5.0, 10.0)}
    assert out["explore"] == {None: ["Bea"], "Ada": [], "Bea": ["Bea"]}
    assert out["insights"] == {"Ada": 4, "Bea": 3}


def test_a_quiet_voice_with_no_name_owns_a_line_in_the_rail(
    session_factory: sessionmaker[Session],
) -> None:
    """With B unresolved and too short to identify, the voice's one piece is a
    line of its own: the rail counts it and the server's needs-you agrees."""
    from voxint.adjudication.resolver import labels_lines_follow

    media_id, run_id, line_id = _quiet_seed(session_factory, name_b=False)
    with session_factory() as session:
        assert labels_lines_follow(session, run_id, ["A", "B"]) == {"A"}
    _split(session_factory, line_id, 2)
    with session_factory() as session:
        assert labels_lines_follow(session, run_id, ["A", "B"]) == {"A", "B"}
        # Asked about B alone, the piece still counts: B holds no line itself.
        assert labels_lines_follow(session, run_id, ["B"]) == {"B"}
    pieces = _editor_segments(_editor_app(session_factory), media_id)
    # The rail's lineOwners and line counts read each line's label.
    assert [(p["label"], p["speaker"]) for p in pieces] == [
        ("A", "Ada"), ("B", "B"), ("A", "Ada"),
    ]


def test_two_labels_of_one_person_pool_their_time_for_a_piece(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
) -> None:
    # B 1.5 s and C 1.5 s (both Bea) outweigh A's 2 s; B has the lower turn index.
    media_id, run_id, line_id = _quiet_seed(session_factory, "pooled")
    _split(session_factory, line_id, 2)
    out = _surfaces(session_factory, monkeypatch, media_id, run_id, line_id)
    _expect_piece(out, "Bea", "B", divided=True)
    assert out["txt"].splitlines()[1:3] == [
        "[     5.00      8.00] Bea: golf hotel", "[     8.00     10.00] Ada: india",
    ]
    # The piece's whole interval counts for Bea, its credited voice.
    assert out["aggregate"]["Bea"] == (5.0, 1)


def test_a_piece_with_no_supported_word_keeps_its_lines_voice(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
) -> None:
    media_id, run_id, line_id = _quiet_seed(session_factory, "unsupported")
    _split(session_factory, line_id, 2)
    out = _surfaces(session_factory, monkeypatch, media_id, run_id, line_id)
    _expect_piece(out, "Ada", "A")
    assert out["exports"]["txt", "turns"] == (
        "[00:00:00] Ada: alpha bravo golf hotel india kilo lima\n"
    )
    assert out["explore"] == {None: ["Ada"], "Ada": ["Ada"], "Bea": []}


def test_a_whole_line_ruling_made_before_the_split_covers_every_piece(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Range ruling > whole-line ruling > piece voice > line voice."""
    media_id, run_id, line_id = _quiet_seed(session_factory)
    with session_factory() as session:
        session.add(Speaker(display_name="Whole Line"))
        session.commit()
    _rule(session_factory, run_id, line_id, _speaker_id(session_factory, "Whole Line"),
          label="A")
    _split(session_factory, line_id, 2)
    out = _surfaces(session_factory, monkeypatch, media_id, run_id, line_id)
    assert out["lines"] == ["Whole Line", "Whole Line", "Ada"]
    assert out["json"] == ["Whole Line", "Whole Line", "Ada"]
    # A ruled piece takes no vote: its label (colour) stays its line's.
    assert out["interval"] == ("Whole Line", "A")
    assert out["editor"] == ("Whole Line", "A", 0)
    assert out["aggregate"]["Whole Line"] == (10.0, 2)
    assert "Bea" not in out["aggregate"]
    assert out["explore"]["Bea"] == []


def test_a_range_ruling_on_a_piece_wins(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
) -> None:
    media_id, run_id, line_id = _quiet_seed(session_factory)
    with session_factory() as session:
        session.add_all([Speaker(display_name="Whole Line"), Speaker(display_name="Ranged")])
        session.commit()
    _split(session_factory, line_id, 2)
    _rule(session_factory, run_id, line_id, _speaker_id(session_factory, "Whole Line"),
          label="A")
    _rule(session_factory, run_id, line_id, _speaker_id(session_factory, "Ranged"),
          label="A", words=(2, 5))
    out = _surfaces(session_factory, monkeypatch, media_id, run_id, line_id)
    assert out["lines"] == ["Whole Line", "Ranged", "Ada"]
    assert out["json"] == ["Whole Line", "Ranged", "Ada"]
    assert out["interval"] == ("Ranged", "A")
    assert out["editor"] == ("Ranged", "A", 0)
    assert out["explore"]["Bea"] == []
    assert out["aggregate"]["Ranged"] == (5.0, 1)


def test_cached_insights_refresh_when_the_attribution_rule_changes(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An upgrade changes who a piece is credited to with no other input
    changing, so insights cached under the earlier rule are recomputed."""
    from voxint.adjudication.piece_voice import ATTRIBUTION_RULE_VERSION
    from voxint.api import speaker_insights

    _, _, line_id = _quiet_seed(session_factory)
    _split(session_factory, line_id, 2)
    monkeypatch.setattr(speaker_insights, "_MIN_SPEAKER_TOKENS", 1)
    monkeypatch.setattr(speaker_insights, "_MIN_SPEAKER_RECORDINGS", 1)
    monkeypatch.setattr(speaker_insights, "ATTRIBUTION_RULE_VERSION", "before-935")
    with session_factory() as session:
        assert speaker_insights.compute_all_speaker_insights(session) == 2
        session.commit()
    with session_factory() as session:
        # Same rule, same inputs: the cache is fresh and nothing is recomputed.
        assert speaker_insights.compute_all_speaker_insights(session) == 0
    monkeypatch.setattr(speaker_insights, "ATTRIBUTION_RULE_VERSION", ATTRIBUTION_RULE_VERSION)
    with session_factory() as session:
        assert speaker_insights.compute_all_speaker_insights(session) == 2
        session.commit()
    with session_factory() as session:
        bea = _speaker_id(session_factory, "Bea")
        cached = speaker_insights.get_speaker_insights(session, bea)
        assert cached is not None and cached["speaker_token_count"] == 3


def _explore_seed(
    sf: sessionmaker[Session],
    words: list[tuple[str, float, float]],
    turns: list[tuple[str, float, float]],
    cut: int,
) -> uuid.UUID:
    """One line of A's with ``words``, cut at ``cut``; A is Ada, B is Bea."""
    with sf() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        ada, bea = Speaker(display_name="Ada"), Speaker(display_name="Bea")
        session.add_all([ada, bea])
        session.flush()
        for i, (label, start, end) in enumerate(turns):
            session.add(DiarizationTurn(
                pipeline_run_id=run.id, turn_index=i, start_seconds=start, end_seconds=end,
                label=label, skip_reason="too_short",
            ))
        session.flush()
        for label, speaker_id in (("A", ada.id), ("B", bea.id)):
            record_decision(session, pipeline_run_id=run.id, diarization_label=label,
                            decision=Decision.ASSIGN, speaker_id=speaker_id, operator="test",
                            idempotency_key=str(uuid.uuid4()))
        line = TranscriptSegment(
            pipeline_run_id=run.id, segment_index=0, start_seconds=words[0][1],
            end_seconds=words[-1][2], diarization_label="A",
            raw_text="".join(w for w, _, _ in words),
            words=[{"word": w, "start": s, "end": e} for w, s, e in words],
        )
        session.add(line)
        session.commit()
        line_id = line.id
    _split(sf, line_id, cut)
    return line_id


def _explore(
    sf: sessionmaker[Session], query: str, speaker: str
) -> tuple[int, list[tuple[str, str, str]], str]:
    from voxint.api.explore_query import KWICFilters, kwic_search

    with sf() as session:
        speaker_id = session.scalars(
            select(Speaker.id).where(Speaker.display_name == speaker)
        ).one()
        result = kwic_search(session, KWICFilters(query=query, speaker_id=speaker_id))
        return (
            result.total,
            [(row.left_context, row.hit, row.right_context) for row in result.rows],
            result.match_mode,
        )


EXPLORE_WORDS = [(" the", 0.0, 2.5), (" alpha", 2.5, 5.0), (" golf", 5.0, 6.5),
                 (" the", 6.5, 8.0), (" india", 8.0, 10.0)]


def test_explore_counts_a_split_line_only_for_the_voice_of_the_hit(
    session_factory: sessionmaker[Session],
) -> None:
    """#935 review: under a speaker filter a split line counts, before the
    page, only when the speaker says the hit. "golf" is in Bea's piece of
    Ada's line, so Ada's search finds nothing, and says so in its total."""
    _explore_seed(session_factory, EXPLORE_WORDS, [("A", 0, 5), ("B", 5, 10)], 2)
    assert _explore(session_factory, "golf", "Ada") == (0, [], "words")
    total, cuts, _ = _explore(session_factory, "golf", "Bea")
    assert (total, [hit for _, hit, _ in cuts]) == (1, ["golf"])


def test_explore_shows_the_occurrence_the_filtered_speaker_says(
    session_factory: sessionmaker[Session],
) -> None:
    """ "the" is said once in each piece. It is a common word, so it runs on
    the exact-phrase path (the capped one). Each speaker's row shows their own
    "the", not the line's first."""
    _explore_seed(session_factory, EXPLORE_WORDS, [("A", 0, 5), ("B", 5, 10)], 2)
    assert _explore(session_factory, "the", "Ada") == (
        1, [("", "the", "alpha golf the india")], "phrase"
    )
    assert _explore(session_factory, "the", "Bea") == (
        1, [("the alpha golf", "the", "india")], "phrase"
    )


def test_explore_finds_a_point_word_at_the_end_of_a_split_line(
    session_factory: sessionmaker[Session],
) -> None:
    """A 0 s last word at the line's end, inside a turn that starts there, is
    Bea's piece; the split-line prefilter's closed bounds keep it."""
    words = [(" alpha", 0.0, 5.0), (" golf", 10.0, 10.0)]
    _explore_seed(session_factory, words, [("A", 0, 5), ("B", 10, 12)], 1)
    total, cuts, _ = _explore(session_factory, "golf", "Bea")
    assert (total, [hit for _, hit, _ in cuts]) == (1, ["golf"])
    assert _explore(session_factory, "golf", "Ada")[0] == 0


def _unsupported_tail_seed(sf: sessionmaker[Session]) -> tuple[uuid.UUID, uuid.UUID]:
    """The audit line with " it." moved to 3.2 s, where no turn is."""
    _, run_id, line_id = _seed(sf)
    with sf() as session:
        line = session.get(TranscriptSegment, line_id)
        assert line is not None
        line.end_seconds = 3.6
        line.words = [*line.words[:4], {"word": " it.", "start": 3.2, "end": 3.6}]
        session.commit()
    return run_id, line_id


def test_plain_downloads_give_an_unsupported_word_its_pieces_voice(
    session_factory: sessionmaker[Session],
) -> None:
    """#935, a deliberate change to plain downloads: a word no turn covers
    prints under the voice of its piece. Unsplit, " it." falls back to the
    line's voice (Voice 3); cut before "Pearl", its piece is Voice 2's, so
    it follows "Pearl saw" instead of being a Voice 3 passage."""
    run_id, line_id = _unsupported_tail_seed(session_factory)
    assert _all(session_factory, run_id)["txt", None] == (
        "[     0.00      0.90] Audit Person: Hey, Fever!\n"
        "[     1.20      2.00] Voice 2: Pearl saw\n"
        "[     3.20      3.60] Voice 3: it.\n"
        "[     5.00      6.00] Voice 3:  Later.\n"
    )
    _split(session_factory, line_id, 2)
    # Before #935 the cut changed nothing here: " it." stayed Voice 3's.
    assert _all(session_factory, run_id)["txt", None] == (
        "[     0.00      0.90] Audit Person: Hey, Fever!\n"
        "[     1.20      3.60] Voice 2: Pearl saw it.\n"
        "[     5.00      6.00] Voice 3:  Later.\n"
    )


def test_a_mixed_piece_json_names_the_voice_that_says_most_of_it(
    session_factory: sessionmaker[Session],
) -> None:
    """#935, a deliberate change: a piece holding two voices is listed in the
    JSON download under the one who says most of it. Before, it carried the
    whole line's voice (Voice 3) as its speaker."""
    _, run_id, line_id = _seed(session_factory)
    hey = {"start_seconds": 0.0, "end_seconds": 0.9, "speaker": "Audit Person",
           "text": "Hey, Fever!"}
    later = {"start_seconds": 5.0, "end_seconds": 6.0, "speaker": "Voice 3", "text": " Later."}
    assert json.loads(_all(session_factory, run_id)["json", None]) == [
        {"start_seconds": 0.0, "end_seconds": 3.0, "speaker": "Voice 3",
         "text": " Hey, Fever! Pearl saw it.",
         "voices": [hey, {"start_seconds": 1.2, "end_seconds": 3.0, "speaker": "Voice 2",
                          "text": "Pearl saw it."}]},
        later,
    ]
    _split(session_factory, line_id, 4)
    # Cut before "it.": the first piece is Audit Person's for 0.9 s and Voice
    # 2's for 0.8 s. Before #935 its "speaker" here was "Voice 3".
    assert json.loads(_all(session_factory, run_id)["json", None]) == [
        {"start_seconds": 0.0, "end_seconds": 2.0, "speaker": "Audit Person",
         "text": "Hey, Fever! Pearl saw",
         "voices": [hey, {"start_seconds": 1.2, "end_seconds": 2.0, "speaker": "Voice 2",
                          "text": "Pearl saw"}]},
        {"start_seconds": 2.0, "end_seconds": 2.6, "speaker": "Voice 2", "text": "it."},
        later,
    ]


def test_explore_finds_a_stemmed_hit_the_filtered_speaker_says(
    session_factory: sessionmaker[Session],
) -> None:
    """#935 delta review: Ada says "budget", Bea "budgets". Word search
    matches both; the exact occurrence is Ada's, but Bea's stemmed one is a
    hit too, so a search filtered to Bea finds her, showing her word."""
    words = [(" budget", 0.0, 5.0), (" budgets", 5.0, 10.0)]
    _explore_seed(session_factory, words, [("A", 0, 5), ("B", 5, 10)], 1)
    assert _explore(session_factory, "budget", "Bea") == (
        1, [("budget", "budgets", "")], "words"
    )
    assert _explore(session_factory, "budget", "Ada") == (
        1, [("", "budget", "budgets")], "words"
    )


def test_explore_places_repeated_hits_with_the_same_context(
    session_factory: sessionmaker[Session],
) -> None:
    """#935 delta review: "term" is said twice, by Ada then Bea, each time with
    the same eight words either side, so the two cuts read alike. Each hit is
    placed by its own offset, so Cy, whose piece holds no "term", is not
    found, and each of the others finds their own."""
    filler = [(" la", float(i), float(i) + 1) for i in range(9)]
    words = [
        *filler, (" term", 9.0, 10.0),
        *[(w, s + 10, e + 10) for w, s, e in filler], (" term", 19.0, 20.0),
        *[(w, s + 20, e + 20) for w, s, e in filler],
    ]
    line_id = _explore_seed(
        session_factory, words, [("A", 0, 10), ("B", 10, 20), ("C", 20, 29)], 10
    )
    _split(session_factory, line_id, 20)
    with session_factory() as session:
        cy = Speaker(display_name="Cy")
        session.add(cy)
        session.flush()
        run_id = session.get(TranscriptSegment, line_id).pipeline_run_id  # type: ignore[union-attr]
        record_decision(session, pipeline_run_id=run_id, diarization_label="C",
                        decision=Decision.ASSIGN, speaker_id=cy.id, operator="test",
                        idempotency_key=str(uuid.uuid4()))
        session.commit()
    assert _explore(session_factory, "term", "Cy")[0] == 0
    assert _explore(session_factory, "term", "Ada")[0] == 1
    assert _explore(session_factory, "term", "Bea")[0] == 1
