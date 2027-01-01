"""A speaker-filtered exact-phrase search names only the lines it needs (#935).

The exact-phrase path stops counting at ``PHRASE_SCAN_CAP`` lines. Under a
speaker filter each split line in scope must be named piece by piece before
it counts. The scan walks the candidates in result order, in batches, and
stops once enough verified lines fix the capped count and every page, so a
library with many split lines names only the ones in front of the cap.

The characterization table was recorded before the change; each entry reads
``total capped | name:left[hit]right ...``.
"""

import re
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_split_piece_voices import EXPLORE_WORDS
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.splits import record_split
from voxint.adjudication.voice_names import LineName, LineRef
from voxint.api import explore_query
from voxint.api.explore_query import KWICFilters, kwic_search
from voxint.db.models import (
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    TranscriptSegment,
)

BASE = datetime(2026, 6, 1, tzinfo=UTC)

# "the" is a common word, so a search for it runs on the exact-phrase path.
# split_hit: Ada's line cut before "golf"; each piece holds a "the", so the
# line counts for both. split_miss: the same cut, but Bea's piece holds no
# "the": a candidate for Bea (her turn touches the line) that fails. bea / ada:
# whole lines of one voice.
WORDS = {
    "split_hit": EXPLORE_WORDS,
    "split_miss": [(" the", 0.0, 2.5), (" alpha", 2.5, 5.0), (" golf", 5.0, 7.5),
                   (" india", 7.5, 10.0)],
    "bea": [(" over", 5.0, 7.5), (" the", 7.5, 10.0)],
    "ada": [(" the", 0.0, 2.5), (" end", 2.5, 5.0)],
}
LABEL = {"split_hit": "A", "split_miss": "A", "bea": "B", "ada": "A"}

LIBRARY = ["split_hit", "split_miss", "bea", "ada"] * 3


def _speakers(session: Session) -> dict[str, uuid.UUID]:
    found = {s.display_name: s.id for s in session.scalars(select(Speaker))}
    for name in ("Ada", "Bea"):
        if name not in found:
            speaker = Speaker(display_name=name)
            session.add(speaker)
            session.flush()
            found[name] = speaker.id
    return found


def _seed(
    sf: sessionmaker[Session], kinds: Iterable[str], *, start: int = 0
) -> dict[uuid.UUID, str]:
    """One recording per kind, a minute apart (newest last), named by kind
    and position; segment ids to names."""
    names: dict[uuid.UUID, str] = {}
    with sf() as session:
        speakers = _speakers(session)
        for i, kind in enumerate(kinds, start=start):
            at = BASE + timedelta(minutes=i)
            media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav", created_at=at)
            session.add(media)
            session.flush()
            run = PipelineRun(
                media_item_id=media.id, status=RunStatus.COMPLETED.value,
                created_at=at, updated_at=at,
            )
            session.add(run)
            session.flush()
            for index, (label, begin, end) in enumerate([("A", 0, 5), ("B", 5, 10)]):
                session.add(DiarizationTurn(
                    pipeline_run_id=run.id, turn_index=index, start_seconds=begin,
                    end_seconds=end, label=label, skip_reason="too_short",
                ))
            for label, speaker in (("A", "Ada"), ("B", "Bea")):
                record_decision(
                    session, pipeline_run_id=run.id, diarization_label=label,
                    decision=Decision.ASSIGN, speaker_id=speakers[speaker],
                    operator="test", idempotency_key=str(uuid.uuid4()),
                )
            words = WORDS[kind]
            line = TranscriptSegment(
                pipeline_run_id=run.id, segment_index=0, start_seconds=words[0][1],
                end_seconds=words[-1][2], diarization_label=LABEL[kind],
                raw_text="".join(w for w, _, _ in words),
                words=[{"word": w, "start": s, "end": e} for w, s, e in words],
            )
            session.add(line)
            session.flush()
            if kind.startswith("split"):
                assert record_split(session, parent=line, word_index=2, operator="test")
            names[line.id] = f"{kind}{i}"
        session.commit()
    return names


def _search(
    session: Session, names: dict[uuid.UUID, str], speaker: str | None, limit: int, offset: int,
    query: str = "the",
) -> str:
    speaker_id = _speakers(session)[speaker] if speaker else None
    result = kwic_search(
        session, KWICFilters(query=query, speaker_id=speaker_id), limit=limit, offset=offset
    )
    rows = " ".join(
        f"{names[row.segment_id]}:{row.left_context}[{row.hit}]{row.right_context}"
        for row in result.rows
    )
    return f"{result.total} {result.total_capped} {result.match_mode} | {rows}"


CAPS = [5, 6, 7, 2000]
PAGES = [(2, 0), (2, 2), (2, 4), (50, 0), (3, 5), (2, 6), (1, 7)]
SPEAKERS = ["Bea", "Ada", None]

EXPECTED: dict[str, str] = {
    "5 Bea 2/0": "5 True phrase | bea10:over[the] split_hit8:the alpha golf[the]india",
    "5 Bea 2/2": "5 True phrase | bea6:over[the] split_hit4:the alpha golf[the]india",
    "5 Bea 2/4": "5 True phrase | bea2:over[the]",
    "5 Bea 50/0": (
        "5 True phrase | bea10:over[the] split_hit8:the alpha golf[the]india "
        "bea6:over[the] split_hit4:the alpha golf[the]india bea2:over[the]"
    ),
    "5 Bea 3/5": "5 True phrase | ",
    "5 Bea 2/6": "5 True phrase | ",
    "5 Bea 1/7": "5 True phrase | ",
    "5 Ada 2/0": "5 True phrase | ada11:[the]end split_miss9:[the]alpha golf india",
    "5 Ada 2/2": "5 True phrase | split_hit8:[the]alpha golf the india ada7:[the]end",
    "5 Ada 2/4": "5 True phrase | split_miss5:[the]alpha golf india",
    "5 Ada 50/0": (
        "5 True phrase | ada11:[the]end split_miss9:[the]alpha golf india "
        "split_hit8:[the]alpha golf the india ada7:[the]end split_miss5:[the]alpha golf "
        "india"
    ),
    "5 Ada 3/5": "5 True phrase | ",
    "5 Ada 2/6": "5 True phrase | ",
    "5 Ada 1/7": "5 True phrase | ",
    "5 None 2/0": "5 True phrase | ada11:[the]end bea10:over[the]",
    "5 None 2/2": (
        "5 True phrase | split_miss9:[the]alpha golf india split_hit8:[the]alpha golf the"
        " india"
    ),
    "5 None 2/4": "5 True phrase | ada7:[the]end",
    "5 None 50/0": (
        "5 True phrase | ada11:[the]end bea10:over[the] split_miss9:[the]alpha golf india"
        " split_hit8:[the]alpha golf the india ada7:[the]end"
    ),
    "5 None 3/5": "5 True phrase | ",
    "5 None 2/6": "5 True phrase | ",
    "5 None 1/7": "5 True phrase | ",
    "6 Bea 2/0": "6 False phrase | bea10:over[the] split_hit8:the alpha golf[the]india",
    "6 Bea 2/2": "6 False phrase | bea6:over[the] split_hit4:the alpha golf[the]india",
    "6 Bea 2/4": "6 False phrase | bea2:over[the] split_hit0:the alpha golf[the]india",
    "6 Bea 50/0": (
        "6 False phrase | bea10:over[the] split_hit8:the alpha golf[the]india "
        "bea6:over[the] split_hit4:the alpha golf[the]india bea2:over[the] split_hit0:the"
        " alpha golf[the]india"
    ),
    "6 Bea 3/5": "6 False phrase | split_hit0:the alpha golf[the]india",
    "6 Bea 2/6": "6 False phrase | ",
    "6 Bea 1/7": "6 False phrase | ",
    "6 Ada 2/0": "6 True phrase | ada11:[the]end split_miss9:[the]alpha golf india",
    "6 Ada 2/2": "6 True phrase | split_hit8:[the]alpha golf the india ada7:[the]end",
    "6 Ada 2/4": (
        "6 True phrase | split_miss5:[the]alpha golf india split_hit4:[the]alpha golf the"
        " india"
    ),
    "6 Ada 50/0": (
        "6 True phrase | ada11:[the]end split_miss9:[the]alpha golf india "
        "split_hit8:[the]alpha golf the india ada7:[the]end split_miss5:[the]alpha golf "
        "india split_hit4:[the]alpha golf the india"
    ),
    "6 Ada 3/5": "6 True phrase | split_hit4:[the]alpha golf the india",
    "6 Ada 2/6": "6 True phrase | ",
    "6 Ada 1/7": "6 True phrase | ",
    "6 None 2/0": "6 True phrase | ada11:[the]end bea10:over[the]",
    "6 None 2/2": (
        "6 True phrase | split_miss9:[the]alpha golf india split_hit8:[the]alpha golf the"
        " india"
    ),
    "6 None 2/4": "6 True phrase | ada7:[the]end bea6:over[the]",
    "6 None 50/0": (
        "6 True phrase | ada11:[the]end bea10:over[the] split_miss9:[the]alpha golf india"
        " split_hit8:[the]alpha golf the india ada7:[the]end bea6:over[the]"
    ),
    "6 None 3/5": "6 True phrase | bea6:over[the]",
    "6 None 2/6": "6 True phrase | ",
    "6 None 1/7": "6 True phrase | ",
    "7 Bea 2/0": "6 False phrase | bea10:over[the] split_hit8:the alpha golf[the]india",
    "7 Bea 2/2": "6 False phrase | bea6:over[the] split_hit4:the alpha golf[the]india",
    "7 Bea 2/4": "6 False phrase | bea2:over[the] split_hit0:the alpha golf[the]india",
    "7 Bea 50/0": (
        "6 False phrase | bea10:over[the] split_hit8:the alpha golf[the]india "
        "bea6:over[the] split_hit4:the alpha golf[the]india bea2:over[the] split_hit0:the"
        " alpha golf[the]india"
    ),
    "7 Bea 3/5": "6 False phrase | split_hit0:the alpha golf[the]india",
    "7 Bea 2/6": "6 False phrase | ",
    "7 Bea 1/7": "6 False phrase | ",
    "7 Ada 2/0": "7 True phrase | ada11:[the]end split_miss9:[the]alpha golf india",
    "7 Ada 2/2": "7 True phrase | split_hit8:[the]alpha golf the india ada7:[the]end",
    "7 Ada 2/4": (
        "7 True phrase | split_miss5:[the]alpha golf india split_hit4:[the]alpha golf the"
        " india"
    ),
    "7 Ada 50/0": (
        "7 True phrase | ada11:[the]end split_miss9:[the]alpha golf india "
        "split_hit8:[the]alpha golf the india ada7:[the]end split_miss5:[the]alpha golf "
        "india split_hit4:[the]alpha golf the india ada3:[the]end"
    ),
    "7 Ada 3/5": "7 True phrase | split_hit4:[the]alpha golf the india ada3:[the]end",
    "7 Ada 2/6": "7 True phrase | ada3:[the]end",
    "7 Ada 1/7": "7 True phrase | ",
    "7 None 2/0": "7 True phrase | ada11:[the]end bea10:over[the]",
    "7 None 2/2": (
        "7 True phrase | split_miss9:[the]alpha golf india split_hit8:[the]alpha golf the"
        " india"
    ),
    "7 None 2/4": "7 True phrase | ada7:[the]end bea6:over[the]",
    "7 None 50/0": (
        "7 True phrase | ada11:[the]end bea10:over[the] split_miss9:[the]alpha golf india"
        " split_hit8:[the]alpha golf the india ada7:[the]end bea6:over[the] "
        "split_miss5:[the]alpha golf india"
    ),
    "7 None 3/5": "7 True phrase | bea6:over[the] split_miss5:[the]alpha golf india",
    "7 None 2/6": "7 True phrase | split_miss5:[the]alpha golf india",
    "7 None 1/7": "7 True phrase | ",
    "2000 Bea 2/0": "6 False phrase | bea10:over[the] split_hit8:the alpha golf[the]india",
    "2000 Bea 2/2": "6 False phrase | bea6:over[the] split_hit4:the alpha golf[the]india",
    "2000 Bea 2/4": "6 False phrase | bea2:over[the] split_hit0:the alpha golf[the]india",
    "2000 Bea 50/0": (
        "6 False phrase | bea10:over[the] split_hit8:the alpha golf[the]india "
        "bea6:over[the] split_hit4:the alpha golf[the]india bea2:over[the] split_hit0:the"
        " alpha golf[the]india"
    ),
    "2000 Bea 3/5": "6 False phrase | split_hit0:the alpha golf[the]india",
    "2000 Bea 2/6": "6 False phrase | ",
    "2000 Bea 1/7": "6 False phrase | ",
    "2000 Ada 2/0": "9 False phrase | ada11:[the]end split_miss9:[the]alpha golf india",
    "2000 Ada 2/2": "9 False phrase | split_hit8:[the]alpha golf the india ada7:[the]end",
    "2000 Ada 2/4": (
        "9 False phrase | split_miss5:[the]alpha golf india split_hit4:[the]alpha golf "
        "the india"
    ),
    "2000 Ada 50/0": (
        "9 False phrase | ada11:[the]end split_miss9:[the]alpha golf india "
        "split_hit8:[the]alpha golf the india ada7:[the]end split_miss5:[the]alpha golf "
        "india split_hit4:[the]alpha golf the india ada3:[the]end split_miss1:[the]alpha "
        "golf india split_hit0:[the]alpha golf the india"
    ),
    "2000 Ada 3/5": (
        "9 False phrase | split_hit4:[the]alpha golf the india ada3:[the]end "
        "split_miss1:[the]alpha golf india"
    ),
    "2000 Ada 2/6": "9 False phrase | ada3:[the]end split_miss1:[the]alpha golf india",
    "2000 Ada 1/7": "9 False phrase | split_miss1:[the]alpha golf india",
    "2000 None 2/0": "12 False phrase | ada11:[the]end bea10:over[the]",
    "2000 None 2/2": (
        "12 False phrase | split_miss9:[the]alpha golf india split_hit8:[the]alpha golf "
        "the india"
    ),
    "2000 None 2/4": "12 False phrase | ada7:[the]end bea6:over[the]",
    "2000 None 50/0": (
        "12 False phrase | ada11:[the]end bea10:over[the] split_miss9:[the]alpha golf "
        "india split_hit8:[the]alpha golf the india ada7:[the]end bea6:over[the] "
        "split_miss5:[the]alpha golf india split_hit4:[the]alpha golf the india "
        "ada3:[the]end bea2:over[the] split_miss1:[the]alpha golf india "
        "split_hit0:[the]alpha golf the india"
    ),
    "2000 None 3/5": (
        "12 False phrase | bea6:over[the] split_miss5:[the]alpha golf india "
        "split_hit4:[the]alpha golf the india"
    ),
    "2000 None 2/6": (
        "12 False phrase | split_miss5:[the]alpha golf india split_hit4:[the]alpha golf "
        "the india"
    ),
    "2000 None 1/7": "12 False phrase | split_hit4:[the]alpha golf the india",
    "golf Bea": (
        "6 False words | split_miss1:the alpha[golf]india split_hit8:the alpha[golf]the "
        "india split_miss5:the alpha[golf]india split_miss9:the alpha[golf]india "
        "split_hit0:the alpha[golf]the india split_hit4:the alpha[golf]the india"
    ),
    "golf Ada": "0 False words | ",
    "golf None": (
        "6 False words | split_miss1:the alpha[golf]india split_hit8:the alpha[golf]the "
        "india split_miss5:the alpha[golf]india split_miss9:the alpha[golf]india "
        "split_hit0:the alpha[golf]the india split_hit4:the alpha[golf]the india"
    ),
}


@pytest.fixture()
def library(session_factory: sessionmaker[Session]) -> dict[uuid.UUID, str]:
    return _seed(session_factory, LIBRARY)


@pytest.mark.parametrize("min_batch", [1, 200])
@pytest.mark.parametrize("cap", CAPS)
def test_phrase_pages_are_unchanged(
    session_factory: sessionmaker[Session], library: dict[uuid.UUID, str],
    monkeypatch: pytest.MonkeyPatch, cap: int, min_batch: int,
) -> None:
    """Bea has six lines with "the": below, at and above the cap. A batch
    floor of 1 makes the scan read as few lines at a time as it can."""
    monkeypatch.setattr(explore_query, "PHRASE_SCAN_CAP", cap)
    monkeypatch.setattr(explore_query, "PHRASE_SCAN_MIN_BATCH", min_batch)
    with session_factory() as session:
        for speaker in SPEAKERS:
            for limit, offset in PAGES:
                key = f"{cap} {speaker} {limit}/{offset}"
                assert _search(session, library, speaker, limit, offset) == EXPECTED[key], key


def test_word_search_is_unchanged(
    session_factory: sessionmaker[Session], library: dict[uuid.UUID, str],
) -> None:
    """Word search is not capped: it still names every candidate."""
    with session_factory() as session:
        for speaker in SPEAKERS:
            key = f"golf {speaker}"
            # Equal relevance orders by segment id, random here: compare the set.
            assert _unordered(_search(session, library, speaker, 50, 0, "golf")) == _unordered(
                EXPECTED[key]
            ), key


def _unordered(shown: str) -> tuple[str, list[str]]:
    head, _, rows = shown.partition(" | ")
    return head, sorted(re.split(r" (?=(?:split_hit|split_miss|bea|ada)\d+:)", rows))


# ---- The work the scan does ------------------------------------------------------


@contextmanager
def _named(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """How many line refs each ``line_names`` call in Explore is asked for."""
    sizes: list[int] = []
    real = explore_query.line_names

    def spy(session: Session, lines: Iterable[LineRef], **kwargs: Any) -> dict[LineRef, LineName]:
        refs = list(lines)
        sizes.append(len(refs))
        return real(session, refs, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(explore_query, "line_names", spy)
        yield sizes


@contextmanager
def _counted(session: Session) -> Iterator[list[str]]:
    seen: list[str] = []

    def tick(_conn: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        seen.append(statement)

    bind = session.get_bind()
    event.listen(bind, "before_cursor_execute", tick)
    try:
        yield seen
    finally:
        event.remove(bind, "before_cursor_execute", tick)


def _work(
    sf: sessionmaker[Session], names: dict[uuid.UUID, str], monkeypatch: pytest.MonkeyPatch
) -> tuple[str, int, int]:
    """Bea's first page under a cap of 2: the result, the refs named, and the
    queries run."""
    with sf() as session, _named(monkeypatch) as sizes, _counted(session) as seen:
        shown = _search(session, names, "Bea", 2, 0)
    return shown, sum(sizes), len(seen)


def test_the_scan_stops_once_the_cap_is_settled(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three of Bea's lines settle a cap of 2 ("2 or more"). Older split lines
    behind them, hits and misses, are neither named nor queried for."""
    monkeypatch.setattr(explore_query, "PHRASE_SCAN_CAP", 2)
    monkeypatch.setattr(explore_query, "PHRASE_SCAN_MIN_BATCH", 1)
    names = _seed(session_factory, ["split_hit", "split_miss", "bea", "split_hit"], start=100)
    shown, named, queries = _work(session_factory, names, monkeypatch)
    names |= _seed(session_factory, ["split_hit", "split_miss"] * 4, start=0)
    assert _work(session_factory, names, monkeypatch) == (shown, named, queries)
    assert shown == (
        "2 True phrase | split_hit103:the alpha golf[the]india bea102:over[the]"
    )


def test_a_line_edited_between_batches_does_not_drop_a_later_one(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review L1: the scan reads its batches by position in the result order,
    not by row offset. While the first batch is being verified, a line it
    already read stops matching (an edit in another tab). The split line
    behind the batch must still be read, so the page matches what the same
    search shows afterwards."""
    monkeypatch.setattr(explore_query, "PHRASE_SCAN_CAP", 2)
    monkeypatch.setattr(explore_query, "PHRASE_SCAN_MIN_BATCH", 1)
    # Newest first: bea103, bea102, split_miss101 (Bea's piece has no "the"),
    # then split_hit100, which only a second batch reads.
    names = _seed(session_factory, ["split_hit", "split_miss", "bea", "bea"], start=100)
    edited = next(seg for seg, name in names.items() if name == "bea103")
    real = explore_query._verified_hits
    edits: list[uuid.UUID] = []

    def edit_then_verify(session: Session, *args: Any) -> Any:
        if not edits:
            with session_factory() as other:
                line = other.get(TranscriptSegment, edited)
                assert line is not None
                line.raw_text = " over them"
                line.words = None
                other.commit()
            edits.append(edited)
        return real(session, *args)

    with monkeypatch.context() as patch:
        patch.setattr(explore_query, "_verified_hits", edit_then_verify)
        with session_factory() as session:
            during = _search(session, names, "Bea", 50, 0)
    assert edits == [edited]
    with session_factory() as session:
        after = _search(session, names, "Bea", 50, 0)
    assert during == after == (
        "2 False phrase | bea102:over[the] split_hit100:the alpha golf[the]india"
    )
