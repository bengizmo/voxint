"""A voice with too little speech to identify does not keep a recording open (#901).

The editor files an unresolved voice whose match reason is "too little speech"
and that no line shows under "Too little speech to identify", and never asks
for it. Media, Runs, Home and Trash must agree: such a voice is not review
work. A line that follows the voice brings it back, as it does in the editor.
Each scenario compares every SQL surface to the Python resolver.
"""

import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_undo_review_counts import (
    GATES,
    SPACE,
    Scenario,
    _assert_surfaces_agree,
    _decide,
    _run,
    _speaker,
)
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.resolver import (
    TOO_LITTLE_SPEECH_REASONS,
    label_states,
    too_little_speech,
)
from voxint.adjudication.splits import record_split
from voxint.api.media_query import media_library
from voxint.db.models import Decision, MatchCandidate, MediaItem, Speaker, TranscriptSegment

# Inside S1's first turn (10 to 18 s): a split piece follows the voice of its
# own words (#935), so the line's words must be S1's for its pieces to be.
WORDS = [
    {"word": " Hey,", "start": 10.0, "end": 10.4},
    {"word": " Pearl", "start": 10.5, "end": 10.9},
    {"word": " saw", "start": 11.0, "end": 11.3},
    {"word": " it.", "start": 11.4, "end": 11.8},
]


def _segment(
    session: Session, run_id: uuid.UUID, index: int, label: str, *, words: bool = False
) -> TranscriptSegment:
    segment = TranscriptSegment(
        pipeline_run_id=run_id,
        segment_index=index,
        start_seconds=10.0 if words else float(index * 10),
        end_seconds=12.0 if words else float(index * 10 + 5),
        raw_text="".join(w["word"] for w in WORDS) if words else f"line {index}",
        diarization_label=label,
        words=WORDS if words else None,
    )
    session.add(segment)
    session.flush()
    return segment


def _short_voice(
    session: Session,
    reason: str = "too_little_speech",
    *,
    confirmable: bool = False,
) -> Scenario:
    """S0 named by the operator and shown on a line; S1 unresolved, matched
    with ``reason``. ``confirmable`` gives S1 evidence that clears the gates."""
    scenario = _run(session)
    named = _speaker(session, "Audit Person")
    _decide(session, scenario.run_id, "S0", Decision.ASSIGN, f"s0-{uuid.uuid4()}", named)
    _segment(session, scenario.run_id, 0, "S0")
    candidate = _speaker(session, "Candidate") if confirmable else None
    session.add(
        MatchCandidate(
            pipeline_run_id=scenario.run_id,
            diarization_label="S1",
            decision="accepted" if confirmable else "ineligible",
            reason=reason,
            embedding_space=SPACE,
            top_speaker_id=candidate,
            similarity=0.65 if confirmable else None,
            margin=0.10 if confirmable else None,
            vote_agreement=0.75 if confirmable else None,
            grounded=False if confirmable else None,
            eligible_turns=3 if confirmable else 0,
            eligible_seconds=15.0 if confirmable else 0.0,
            roster_size=2,
        )
    )
    session.flush()
    scenario.speaker_id = named
    return scenario


@pytest.mark.parametrize("reason", sorted(TOO_LITTLE_SPEECH_REASONS))
def test_a_short_voice_alone_counts_as_reviewed_everywhere(
    session_factory: sessionmaker[Session], reason: str
) -> None:
    with session_factory() as session:
        scenario = _short_voice(session, reason)
        session.commit()
        states = {s.label: s for s in label_states(session, scenario.run_id, gates=GATES)}
        assert too_little_speech(states["S1"])
        assert _assert_surfaces_agree(session, scenario, reason) == 0


def test_a_short_voice_in_the_trash_has_no_voice_to_review(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario = _short_voice(session)
        media = session.get(MediaItem, scenario.media_id)
        assert media is not None
        media.trashed_at = media.created_at
        session.commit()
        rows = {
            row.id: row
            for row in media_library(session, limit=100, gates=GATES, trashed=True).items
        }
        assert rows[scenario.media_id].unresolved_count == 0


def test_an_unrelated_reason_still_needs_review(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario = _short_voice(session, "below_threshold")
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "other reason") == 1


def test_a_confirmable_candidate_still_needs_review(
    session_factory: sessionmaker[Session],
) -> None:
    """The editor files a voice it can offer a Confirm for under Needs you."""
    with session_factory() as session:
        scenario = _short_voice(session, confirmable=True)
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "confirmable") == 1


def test_a_line_that_follows_the_short_voice_keeps_it_open(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario = _short_voice(session)
        _segment(session, scenario.run_id, 1, "S1")
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "owns a line") == 1


def test_a_line_given_to_someone_else_does_not_keep_it_open(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario = _short_voice(session)
        segment = _segment(session, scenario.run_id, 1, "S1")
        _give(session, scenario, segment)
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "line given away") == 0


def _split_line(session: Session, scenario: Scenario) -> TranscriptSegment:
    segment = _segment(session, scenario.run_id, 1, "S1", words=True)
    assert record_split(session, parent=segment, word_index=2, operator="ben")
    session.flush()
    return segment


def _give(
    session: Session,
    scenario: Scenario,
    segment: TranscriptSegment,
    start: int | None = None,
    end: int | None = None,
) -> None:
    """Give the line, or its ``[start, end)`` piece, to the named speaker."""
    record_decision(
        session,
        pipeline_run_id=scenario.run_id,
        diarization_label="S1",
        decision=Decision.ASSIGN,
        speaker_id=scenario.speaker_id,
        operator="ben",
        idempotency_key=f"piece-{uuid.uuid4()}",
        transcript_segment_id=segment.id,
        start_word_index=start,
        end_word_index=end,
    )


@pytest.mark.parametrize("given", [(0, 2), (2, 4)])
def test_a_split_line_with_one_piece_left_keeps_it_open(
    session_factory: sessionmaker[Session], given: tuple[int, int]
) -> None:
    with session_factory() as session:
        scenario = _short_voice(session)
        segment = _split_line(session, scenario)
        _give(session, scenario, segment, *given)
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "one piece follows") == 1


def test_a_split_line_with_every_piece_given_away_does_not(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario = _short_voice(session)
        segment = _split_line(session, scenario)
        _give(session, scenario, segment, 0, 2)
        _give(session, scenario, segment, 2, 4)
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "no piece follows") == 0


def _split_and_give_away(session: Session, scenario: Scenario) -> TranscriptSegment:
    segment = _split_line(session, scenario)
    _give(session, scenario, segment, 0, 2)
    _give(session, scenario, segment, 2, 4)
    session.commit()
    assert _assert_surfaces_agree(session, scenario, "pieces given away") == 0
    return segment


@pytest.mark.parametrize(
    "rewrite",
    [
        pytest.param({"enhanced_text": " Hey, Pearl saw it all."}, id="reworded"),
        pytest.param(
            {"correction_trace": {"entries": [{"rule": "colour", "from": "color"}]}},
            id="rule-fired",
        ),
    ],
)
def test_a_restart_that_makes_the_split_line_whole_reopens_it(
    session_factory: sessionmaker[Session], rewrite: dict[str, object]
) -> None:
    """A restart from enhance keeps the cuts but rewrites the line in place
    (review High): it can no longer split, shows whole under the voice, and
    every surface counts the voice again."""
    with session_factory() as session:
        scenario = _short_voice(session)
        segment = _split_and_give_away(session, scenario)
        for column, value in rewrite.items():
            setattr(segment, column, value)
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "after the restart") == 1


@pytest.mark.parametrize(
    "rewrite",
    [
        pytest.param({"enhanced_text": "\n Hey, Pearl saw it.\t "}, id="outer-whitespace"),
        pytest.param({"correction_trace": {"entries": []}}, id="no-rule-fired"),
        # Delta review: Python's strip() trims every Unicode space; SQL must too.
        pytest.param({"enhanced_text": "\u3000Hey, Pearl saw it.\u202f"}, id="unicode-space"),
        # Delta review (Kimi): a trace without an entries array is no rule, not NULL.
        pytest.param({"correction_trace": {}}, id="object-without-entries"),
        pytest.param({"correction_trace": {"entries": "x"}}, id="non-array-entries"),
        pytest.param({"correction_trace": []}, id="default-empty-list"),
    ],
)
def test_a_restart_that_keeps_the_line_splittable_does_not(
    session_factory: sessionmaker[Session], rewrite: dict[str, object]
) -> None:
    with session_factory() as session:
        scenario = _short_voice(session)
        segment = _split_and_give_away(session, scenario)
        for column, value in rewrite.items():
            setattr(segment, column, value)
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "after the restart") == 0


def test_a_merged_candidate_is_followed_to_its_target(
    session_factory: sessionmaker[Session],
) -> None:
    """The resolver follows a merge to the active target and offers Confirm,
    so the voice needs you on every surface (review High)."""
    with session_factory() as session:
        scenario = _short_voice(session, confirmable=True)
        candidate = session.scalar(
            select(MatchCandidate.top_speaker_id).where(
                MatchCandidate.pipeline_run_id == scenario.run_id
            )
        )
        source = session.get(Speaker, candidate)
        assert source is not None
        source.merged_into_id = _speaker(session, "Merged into")
        source.merged_at = source.created_at
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "merged candidate") == 1


def test_a_candidate_merged_into_an_archived_speaker_is_not(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario = _short_voice(session, confirmable=True)
        candidate = session.scalar(
            select(MatchCandidate.top_speaker_id).where(
                MatchCandidate.pipeline_run_id == scenario.run_id
            )
        )
        source = session.get(Speaker, candidate)
        target = session.get(Speaker, _speaker(session, "Archived target"))
        assert source is not None and target is not None
        source.merged_into_id = target.id
        source.merged_at = source.created_at
        target.deleted_at = target.created_at
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "archived target") == 0


def _cut_line(
    session: Session, scenario: Scenario, label: str, times: list[tuple[float, float]]
) -> TranscriptSegment:
    """A ``label`` line of four words at ``times``, cut before the third."""
    words = [
        {"word": w["word"], "start": start, "end": end}
        for w, (start, end) in zip(WORDS, times, strict=True)
    ]
    segment = TranscriptSegment(
        pipeline_run_id=scenario.run_id,
        segment_index=5,
        start_seconds=times[0][0],
        end_seconds=times[-1][1],
        raw_text="".join(w["word"] for w in WORDS),
        diarization_label=label,
        words=words,
    )
    session.add(segment)
    session.flush()
    assert record_split(session, parent=segment, word_index=2, operator="ben")
    session.flush()
    return segment


def test_a_short_voice_owning_only_a_piece_of_another_voices_line_keeps_it_open(
    session_factory: sessionmaker[Session],
) -> None:
    """#935: S0's line is cut, and its second piece's words are in S1's turn
    (10 to 18 s). S1 has no line of its own, but that piece is S1's, so the
    editor asks for S1, and so must every library surface."""
    with session_factory() as session:
        scenario = _short_voice(session)
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "no piece yet") == 0
        _cut_line(session, scenario, "S0", [(6.0, 6.5), (7.0, 7.5), (10.5, 11.0), (11.5, 12.0)])
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "a piece of S0's line") == 1


def test_a_short_voices_line_whose_every_piece_votes_elsewhere_does_not(
    session_factory: sessionmaker[Session],
) -> None:
    """#935: S1's own line is cut, but all its words are in S0's turn (0 to
    8 s), so both pieces show S0 and no line shows S1."""
    with session_factory() as session:
        scenario = _short_voice(session)
        _cut_line(session, scenario, "S1", [(0.0, 0.4), (0.5, 0.9), (1.0, 1.3), (1.4, 1.8)])
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "every piece S0's") == 0
