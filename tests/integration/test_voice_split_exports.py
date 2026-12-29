"""Every export gives each word range to its own voice, on every surface (#872).

Alex speaks 0-1 s and Sam 1-3 s. Segment 0 (0-2 s, " Good morning, thanks")
crosses the change; segment 1 (" for joining.") is Sam's alone. With a
whole-segment ruling on segment 0 nothing is divided, and every export keeps
the bytes it had before #872 (the subtitle files aside, which now drop the
stray leading space, wrap long captions and name the speaker inline at the
start of each turn).
"""

import json
import uuid
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_editor_api import CREDS
from tests.integration.test_editor_api import _app as _editor_app
from tests.integration.test_editor_export_turns import _editor_segments, _seed
from tests.integration.test_translation_view_export import _build_client
from tests.integration.test_word_mark_surfaces import mark
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.splits import record_split
from voxint.adjudication.transcript import TranscriptText
from voxint.adjudication.turns import export_lines
from voxint.cli import main
from voxint.db.models import (
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    SegmentReviewState,
    Speaker,
    TranscriptSegment,
    WordMarkAction,
)

API_KEY = "synthetic-api-key"

# (format, style) -> body when segment 0 is divided between Alex and Sam.
DIVIDED: dict[tuple[str, str | None], str] = {
    ("txt", None): (
        "[     0.00      0.90] Alex: Good morning,\n"
        "[     1.20      2.00] Sam: thanks\n"
        "[     2.00      3.00] Sam:  for joining.\n"
    ),
    ("txt", "clock"): (
        "[0:00] Alex: Good morning,\n[0:01] Sam: thanks\n[0:02] Sam: for joining.\n"
    ),
    ("txt", "turns"): "[00:00:00] Alex: Good morning,\n\n[00:00:01] Sam: thanks for joining.\n",
    ("md", "blocks"): (
        "## Alex\n\n> [00:00:00.000\u201300:00:00.900] Good morning,\n"
        "\n"
        "## Sam\n\n> [00:00:01.200\u201300:00:03.000] thanks for joining.\n"
    ),
    ("srt", None): (
        "1\n00:00:00,000 --> 00:00:00,900\nAlex: Good morning,\n"
        "\n"
        "2\n00:00:01,200 --> 00:00:02,000\nSam: thanks\n"
        "\n"
        "3\n00:00:02,000 --> 00:00:03,000\nfor joining.\n"
    ),
    ("vtt", None): (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:00.900\nAlex: Good morning,\n"
        "\n"
        "00:00:01.200 --> 00:00:02.000\nSam: thanks\n"
        "\n"
        "00:00:02.000 --> 00:00:03.000\nfor joining.\n"
    ),
    ("json", None): json.dumps([
        {"start_seconds": 0.0, "end_seconds": 2.0, "speaker": "Alex",
         "text": " Good morning, thanks",
         "voices": [
             {"start_seconds": 0.0, "end_seconds": 0.9, "speaker": "Alex",
              "text": "Good morning,"},
             {"start_seconds": 1.2, "end_seconds": 2.0, "speaker": "Sam", "text": "thanks"},
         ]},
        {"start_seconds": 2.0, "end_seconds": 3.0, "speaker": "Sam", "text": " for joining."},
    ], indent=2) + "\n",
}

# The same exports with segment 0 ruled to Alex as a whole: the bytes every
# format printed before #872, apart from the subtitle files' leading space and
# inline speaker names.
WHOLE: dict[tuple[str, str | None], str] = {
    ("txt", None): (
        "[     0.00      2.00] Alex:  Good morning, thanks\n"
        "[     2.00      3.00] Sam:  for joining.\n"
    ),
    ("txt", "clock"): "[0:00] Alex: Good morning, thanks\n[0:02] Sam: for joining.\n",
    ("txt", "turns"): "[00:00:00] Alex: Good morning, thanks\n\n[00:00:02] Sam: for joining.\n",
    ("md", "blocks"): (
        "## Alex\n\n> [00:00:00.000\u201300:00:02.000] Good morning, thanks\n"
        "\n"
        "## Sam\n\n> [00:00:02.000\u201300:00:03.000] for joining.\n"
    ),
    ("srt", None): (
        "1\n00:00:00,000 --> 00:00:02,000\nAlex: Good morning, thanks\n"
        "\n"
        "2\n00:00:02,000 --> 00:00:03,000\nSam: for joining.\n"
    ),
    ("vtt", None): (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:02.000\nAlex: Good morning, thanks\n"
        "\n"
        "00:00:02.000 --> 00:00:03.000\nSam: for joining.\n"
    ),
    ("json", None): json.dumps([
        {"start_seconds": 0.0, "end_seconds": 2.0, "speaker": "Alex",
         "text": " Good morning, thanks"},
        {"start_seconds": 2.0, "end_seconds": 3.0, "speaker": "Sam", "text": " for joining."},
    ], indent=2) + "\n",
}


def _bodies(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    run_id: uuid.UUID, fmt: str, style: str | None,
) -> list[bytes]:
    """The same export from the console, the public API and the CLI."""
    client = _build_client(session_factory, voxint_api_key=API_KEY)
    monkeypatch.setattr("voxint.cli._engine_or_report", lambda: (
        create_engine(session_factory.kw["bind"].url), 0,
    ))
    params = {"style": style} if style else {}
    console = client.get(f"/review/{run_id}/export.{fmt}", params=params)
    public = client.get(
        f"/api/v1/runs/{run_id}/transcript", params={"format": fmt, **params},
        auth=None, headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert console.status_code == public.status_code == 200
    path = tmp_path / f"out.{fmt}"
    args = ["export", str(run_id), "--format", fmt, "-o", str(path)]
    if style:
        args += ["--style", style]
    assert main(args) == 0
    return [console.content, public.content, path.read_bytes()]


@pytest.mark.parametrize(("fmt", "style"), list(DIVIDED))
def test_every_format_gives_each_word_range_its_voice(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    fmt: str, style: str | None,
) -> None:
    _, run_id = _seed(session_factory, rule_first=False)
    expected = DIVIDED[fmt, style].encode()
    assert _bodies(session_factory, monkeypatch, tmp_path, run_id, fmt, style) == [expected] * 3


@pytest.mark.parametrize(("fmt", "style"), list(WHOLE))
def test_an_undivided_line_keeps_its_bytes(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    fmt: str, style: str | None,
) -> None:
    _, run_id = _seed(session_factory, rule_first=True)
    expected = WHOLE[fmt, style].encode()
    assert _bodies(session_factory, monkeypatch, tmp_path, run_id, fmt, style) == [expected] * 3


@pytest.mark.parametrize("rule_first", [False, True])
def test_the_run_envelope_carries_the_same_segments(
    session_factory: sessionmaker[Session], rule_first: bool,
) -> None:
    _, run_id = _seed(session_factory, rule_first=rule_first)
    client = _build_client(session_factory)
    resp = client.get(f"/runs/{run_id}/export.json")
    assert resp.status_code == 200
    segments = (DIVIDED if not rule_first else WHOLE)["json", None]
    assert resp.json()["segments"] == json.loads(segments)
    assert resp.json()["schema_version"] == 2


LONG_TEXT = (
    "So the first thing we did when we got to the site was walk the whole perimeter."
    " Nobody had told us the fence was down on the north side."
)
LONG_WORDS = LONG_TEXT.split(" ")


def _seed_long(session_factory: sessionmaker[Session]) -> tuple[uuid.UUID, uuid.UUID]:
    """One 11.6 s segment, one word every 0.4 s, Alex's turn throughout,
    ruled to Alex as a whole segment."""
    with session_factory() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        alex = Speaker(display_name="Alex")
        session.add(alex)
        session.flush()
        session.add(DiarizationTurn(pipeline_run_id=run.id, turn_index=0, start_seconds=0.0,
                                    end_seconds=13.0, label="SPEAKER_00",
                                    skip_reason="too_short"))
        words = [{"word": f" {w}", "start": round(1 + 0.4 * i, 2),
                  "end": round(1.35 + 0.4 * i, 2)} for i, w in enumerate(LONG_WORDS)]
        segment = TranscriptSegment(
            pipeline_run_id=run.id, segment_index=0, start_seconds=1.0, end_seconds=12.6,
            diarization_label="SPEAKER_00", raw_text="".join(w["word"] for w in words),
            words=words,
        )
        session.add(segment)
        session.flush()
        record_decision(session, pipeline_run_id=run.id, diarization_label="SPEAKER_00",
                        transcript_segment_id=segment.id, decision=Decision.ASSIGN,
                        speaker_id=alex.id, operator="test", idempotency_key=str(uuid.uuid4()))
        session.commit()
        return run.id, segment.id


LONG_SRT = (
    # "Alex: " takes 6 of the first caption's characters, so the first
    # sentence no longer fits it and "perimeter." opens the second caption.
    "1\n00:00:01,000 --> 00:00:07,400\n"
    "Alex: So the first thing we did when\nwe got to the site was walk the whole\n"
    "\n"
    "2\n00:00:07,400 --> 00:00:12,600\n"
    "perimeter. Nobody had told us the\nfence was down on the north side.\n"
)


def test_a_long_ruled_line_is_cut_into_captions(session_factory: sessionmaker[Session]) -> None:
    # A whole-segment ruling keeps the line under one speaker, and its words
    # still carry their timings, so the captions are cut at them.
    run_id, _ = _seed_long(session_factory)
    client = _build_client(session_factory)
    assert client.get(f"/review/{run_id}/export.srt").text == LONG_SRT
    # Everything else keeps the line whole.
    assert client.get(f"/review/{run_id}/export.txt").text.count("\n") == 1


def test_reworded_text_is_cut_by_characters(session_factory: sessionmaker[Session]) -> None:
    run_id, segment_id = _seed_long(session_factory)
    reworded = "We walked the whole perimeter first, and nobody had warned us that the" \
        " north fence was down."
    with session_factory() as session:
        session.add(SegmentReviewState(transcript_segment_id=segment_id, pipeline_run_id=run_id,
                                       corrected_text=reworded, corrected_at=datetime.now(UTC)))
        session.commit()
    client = _build_client(session_factory)
    # No word lines up with the timings (#901): the text is cut at word
    # boundaries into captions that fit, the line's time shared by characters.
    assert client.get(f"/review/{run_id}/export.srt").text == (
        "1\n00:00:01,000 --> 00:00:06,991\n"
        "Alex: We walked the whole\nperimeter first, and nobody\n"
        "\n"
        "2\n00:00:06,991 --> 00:00:12,600\n"
        "had warned us that the\nnorth fence was down.\n"
    )
    # The original (raw) text still lines up and is cut as before.
    assert client.get(f"/review/{run_id}/export.srt", params={"text": "raw"}).text == LONG_SRT


def _clock(stamp: str) -> float:
    hours, minutes, seconds = stamp.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _cues(body: str) -> list[tuple[float, float, list[str]]]:
    """(start, end, rows) per cue of an SRT or WebVTT body."""
    cues = []
    for block in body.strip().split("\n\n"):
        rows = block.split("\n")
        timing = next(i for i, row in enumerate(rows) if " --> " in row)
        start, end = rows[timing].split(" --> ")
        cues.append((_clock(start), _clock(end), rows[timing + 1:]))
    return cues


def test_one_edited_word_keeps_the_subtitle_limits(
    session_factory: sessionmaker[Session],
) -> None:
    # #901 item 4, the audit: changing one word on a long timed line dropped
    # its word timings (the edit no longer maps onto them), and the .srt then
    # printed one 11.6 s caption over four rows. The editor box opens on the
    # pipeline text with Whisper's leading space; the save trims it.
    from voxint.adjudication.review_state import set_correction

    run_id, segment_id = _seed_long(session_factory)
    edited = " " + LONG_TEXT.replace("north", "northern")
    with session_factory() as session:
        segment = session.get(TranscriptSegment, segment_id)
        assert segment is not None
        set_correction(session, segment=segment, text=edited)
        session.commit()
        stored = session.get(SegmentReviewState, segment_id)
        assert stored is not None and stored.corrected_text == edited.strip()
    client = _build_client(session_factory)
    for fmt in ("srt", "vtt"):
        cues = _cues(client.get(f"/review/{run_id}/export.{fmt}").text.removeprefix("WEBVTT"))
        assert len(cues) > 1, fmt
        assert cues[0][0] == 1.0 and cues[-1][1] == 12.6  # the cues cover the line
        for start, end, rows in cues:
            assert len(rows) <= 2 and all(len(row) <= 42 for row in rows), (fmt, rows)
            assert 0 < end - start <= 7.0, (fmt, start, end)
        for before, after in pairwise(cues):
            assert before[1] == after[0]  # monotonic, no gap, no overlap
        words = " ".join(row for _, _, rows in cues for row in rows).split(" ")
        assert words == ["Alex:", *edited.split()]
    assert client.get(f"/review/{run_id}/export.json").json()[0]["text"] == (
        edited.strip()
    )


def test_export_lines_carry_word_evidence(session_factory: sessionmaker[Session]) -> None:
    run_id, segment_id = _seed_long(session_factory)
    with session_factory() as session:
        segment = session.get(TranscriptSegment, segment_id)
        assert segment is not None
        record_split(session, parent=segment, word_index=17, operator="test")
        session.commit()
        lines = export_lines(session, run_id, text=TranscriptText.CORRECTED)
    # Each split child carries exactly its own range of the parent's words.
    assert [len(line.words) for line in lines] == [17, len(LONG_WORDS) - 17]
    assert lines[1].words[0].text == " Nobody" and lines[1].words[0].start_seconds == 7.8
    assert all(not line.voice_parts for line in lines)


def _seed_aba(session_factory: sessionmaker[Session], *, assign: bool) -> uuid.UUID:
    """Review L7: one segment that changes speaker twice (Alex, Sam, Alex),
    then a short Alex line; with ``assign=False`` both voices stay unnamed."""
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
        for i, (start, end, who) in enumerate([(0.0, 1.0, 0), (1.0, 2.0, 1), (2.0, 4.0, 0)]):
            session.add(DiarizationTurn(pipeline_run_id=run.id, turn_index=i,
                                        start_seconds=start, end_seconds=end,
                                        label=f"SPEAKER_{who:02}", skip_reason="too_short"))
        if assign:
            for who in (0, 1):
                record_decision(session, pipeline_run_id=run.id,
                                diarization_label=f"SPEAKER_{who:02}", decision=Decision.ASSIGN,
                                speaker_id=speakers[who].id, operator="test",
                                idempotency_key=str(uuid.uuid4()))
        words = [(" One", 0.0, 0.4), (" two,", 0.4, 0.9), (" three", 1.1, 1.5),
                 (" four.", 1.5, 1.9), (" Five", 2.1, 2.5), (" six", 2.5, 3.0)]
        session.add(TranscriptSegment(
            pipeline_run_id=run.id, segment_index=0, start_seconds=0, end_seconds=3.5,
            diarization_label="SPEAKER_00", raw_text="".join(w for w, *_ in words),
            words=[{"word": w, "start": a, "end": b} for w, a, b in words]))
        session.add(TranscriptSegment(
            pipeline_run_id=run.id, segment_index=1, start_seconds=3.5, end_seconds=4,
            diarization_label="SPEAKER_00", raw_text=" seven",
            words=[{"word": " seven", "start": 3.5, "end": 3.9}]))
        session.commit()
        return run.id


@pytest.mark.parametrize("assign", [True, False])
def test_two_speaker_changes_in_one_line(
    session_factory: sessionmaker[Session], assign: bool,
) -> None:
    run_id = _seed_aba(session_factory, assign=assign)
    with session_factory() as session:
        lines = export_lines(session, run_id, text=TranscriptText.CORRECTED)
    first = lines[0]
    a, b = first.voice_parts[0].speaker, first.voice_parts[1].speaker
    assert a != b and [p.speaker for p in first.voice_parts] == [a, b, a]
    if assign:
        assert (a, b) == ("Alex", "Sam")
    assert [(p.start_seconds, p.end_seconds, p.text) for p in first.voice_parts] == [
        (0.0, 0.9, "One two,"), (1.1, 1.9, "three four."), (2.1, 3.5, "Five six"),
    ]
    # The parts' words, in order, are exactly the line's words.
    assert [w for p in first.voice_parts for w in p.words] == list(first.words)
    client = _build_client(session_factory)
    assert client.get(f"/review/{run_id}/export.txt").text == (
        f"[     0.00      0.90] {a}: One two,\n"
        f"[     1.10      1.90] {b}: three four.\n"
        f"[     2.10      3.50] {a}: Five six\n"
        f"[     3.50      4.00] {a}:  seven\n"
    )
    # The name opens each turn; "seven" continues the last one.
    assert client.get(f"/review/{run_id}/export.srt").text == (
        f"1\n00:00:00,000 --> 00:00:00,900\n{a}: One two,\n"
        "\n"
        f"2\n00:00:01,100 --> 00:00:01,900\n{b}: three four.\n"
        "\n"
        f"3\n00:00:02,100 --> 00:00:03,500\n{a}: Five six\n"
        "\n"
        "4\n00:00:03,500 --> 00:00:04,000\nseven\n"
    )
    voices = client.get(f"/review/{run_id}/export.json").json()[0]["voices"]
    assert [v["speaker"] for v in voices] == [a, b, a]


# ---- #872 items 1 and 5 together: marks=apply on a divided line ----------


def _mark_omit(session_factory: sessionmaker[Session], run_id: uuid.UUID, index: int) -> None:
    with session_factory() as session:
        segment = session.scalars(select(TranscriptSegment).where(
            TranscriptSegment.pipeline_run_id == run_id, TranscriptSegment.segment_index == 0,
        )).one()
        mark(session, run_id, segment.id, index, WordMarkAction.OMIT)


def _get(session_factory: sessionmaker[Session], run_id: uuid.UUID, fmt: str,
         **params: str) -> str:
    response = _build_client(session_factory).get(
        f"/review/{run_id}/export.{fmt}", params={"marks": "apply", **params},
    )
    assert response.status_code == 200, response.text
    return response.text


def test_marks_drop_words_from_a_divided_line_and_retime_its_parts(
    session_factory: sessionmaker[Session],
) -> None:
    # Alex: "One two," (0-0.9), Sam: "three four." (1.1-1.9), Alex: "Five six".
    # Omit "three" (word 2): Sam's part keeps "four." and starts at its time.
    run_id = _seed_aba(session_factory, assign=True)
    _mark_omit(session_factory, run_id, 2)
    assert _get(session_factory, run_id, "txt") == (
        "[     0.00      0.90] Alex: One two,\n"
        "[     1.50      1.90] Sam: four.\n"
        "[     2.10      3.50] Alex: Five six\n"
        "[     3.50      4.00] Alex:  seven\n"
    )
    assert _get(session_factory, run_id, "srt") == (
        "1\n00:00:00,000 --> 00:00:00,900\nAlex: One two,\n"
        "\n"
        "2\n00:00:01,500 --> 00:00:01,900\nSam: four.\n"
        "\n"
        "3\n00:00:02,100 --> 00:00:03,500\nAlex: Five six\n"
        "\n"
        "4\n00:00:03,500 --> 00:00:04,000\nseven\n"
    )
    segment = json.loads(_get(session_factory, run_id, "json"))[0]
    # The voices agree with the filtered text, word for word.
    assert segment["text"] == " One two, four. Five six"
    assert [(v["speaker"], v["text"], v["start_seconds"], v["end_seconds"])
            for v in segment["voices"]] == [
        ("Alex", "One two,", 0.0, 0.9), ("Sam", "four.", 1.5, 1.9), ("Alex", "Five six", 2.1, 3.5),
    ]
    assert " ".join(v["text"] for v in segment["voices"]) == segment["text"].strip()


def test_a_voice_part_left_empty_drops_and_its_neighbours_join(
    session_factory: sessionmaker[Session],
) -> None:
    # Omit all of Sam's words: Sam's part goes, and Alex's two parts, now
    # next to each other, form one share of the line.
    run_id = _seed_aba(session_factory, assign=True)
    _mark_omit(session_factory, run_id, 2)
    _mark_omit(session_factory, run_id, 3)
    assert _get(session_factory, run_id, "txt") == (
        "[     0.00      3.50] Alex:  One two. Five six\n"
        "[     3.50      4.00] Alex:  seven\n"
    )
    segment = json.loads(_get(session_factory, run_id, "json"))[0]
    assert "voices" not in segment
    # The omit rules move "four."'s full stop onto "two," (as the turn exports do).
    assert segment["text"] == " One two. Five six"
    assert "Sam" not in _get(session_factory, run_id, "srt")


def test_a_divided_line_left_with_one_voice_names_that_voice(
    session_factory: sessionmaker[Session],
) -> None:
    # Omit Alex's first share: what is left of the line is Sam's, then Alex's.
    run_id = _seed_aba(session_factory, assign=True)
    _mark_omit(session_factory, run_id, 0)
    _mark_omit(session_factory, run_id, 1)
    _mark_omit(session_factory, run_id, 4)
    _mark_omit(session_factory, run_id, 5)
    # Only Sam's words remain in segment 0, so the line is Sam's, timed by them.
    assert _get(session_factory, run_id, "txt") == (
        "[     1.10      1.90] Sam: Three four.\n"
        "[     3.50      4.00] Alex:  seven\n"
    )
    segment = json.loads(_get(session_factory, run_id, "json"))[0]
    assert segment["voices"] == [
        {"start_seconds": 1.1, "end_seconds": 1.9, "speaker": "Sam", "text": "Three four."},
    ]


def test_captions_of_a_long_marked_line_use_only_the_kept_words(
    session_factory: sessionmaker[Session],
) -> None:
    run_id, _ = _seed_long(session_factory)
    # Omit "first" (word 2) and "Nobody" (word 17).
    _mark_omit(session_factory, run_id, 2)
    _mark_omit(session_factory, run_id, 17)
    srt = _get(session_factory, run_id, "srt")
    assert "first" not in srt and "Nobody" not in srt
    # With "first" gone the first sentence fits one caption, which ends at
    # "perimeter."'s recorded end: the next kept word, "Had" (re-capitalised by
    # the omit rules), starts at 8.2 s, more than 7 s after the line start.
    assert srt == (
        "1\n00:00:01,000 --> 00:00:07,750\n"
        "Alex: So the thing we did when we got to\nthe site was walk the whole perimeter.\n"
        "\n"
        "2\n00:00:08,200 --> 00:00:12,600\n"
        "Had told us the fence was\ndown on the north side.\n"
    )


def test_default_exports_ignore_the_marks(session_factory: sessionmaker[Session]) -> None:
    # Without marks=apply a marked divided line exports exactly as unmarked.
    run_id = _seed_aba(session_factory, assign=True)
    client = _build_client(session_factory)
    before = {fmt: client.get(f"/review/{run_id}/export.{fmt}").text
              for fmt in ("txt", "srt", "vtt", "json", "md")}
    _mark_omit(session_factory, run_id, 2)
    after = {fmt: client.get(f"/review/{run_id}/export.{fmt}").text
             for fmt in ("txt", "srt", "vtt", "json", "md")}
    assert after == before


# ---- The editor's split note follows its own downloads (marks=apply) ------

ABA = [
    {"speaker": "Alex", "text": "One two,", "start": 0.0},
    {"speaker": "Sam", "text": "three four.", "start": 1.1},
    {"speaker": "Alex", "text": "Five six", "start": 2.1},
]


def _editor_notes(
    session_factory: sessionmaker[Session], run_id: uuid.UUID,
) -> tuple[list[Any], Any, str]:
    """The editor page's per-line note turns, and the word-marks payload's."""
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        media_id = run.media_item_id
        segment_id = session.scalars(select(TranscriptSegment.id).where(
            TranscriptSegment.pipeline_run_id == run_id, TranscriptSegment.segment_index == 0,
        )).one()
    client = _editor_app(session_factory)
    page = [s["exportTurns"] for s in _editor_segments(client, media_id)]
    response = client.get(f"/review/{run_id}/word-marks", auth=CREDS)
    assert response.status_code == 200, response.text
    payload = response.json()
    turns = payload["exportTurns"]
    assert set(turns) <= {str(segment_id)}
    return page, turns.get(str(segment_id)), payload["version"]


def test_the_editor_note_matches_the_unmarked_split_without_marks(
    session_factory: sessionmaker[Session],
) -> None:
    run_id = _seed_aba(session_factory, assign=True)
    page, marked, _ = _editor_notes(session_factory, run_id)
    assert page == [ABA, None]
    assert marked == ABA


def test_the_editor_note_follows_a_part_the_marks_shorten(
    session_factory: sessionmaker[Session],
) -> None:
    # Omit "three": the downloads start Sam's part at "four." (1.5 s).
    run_id = _seed_aba(session_factory, assign=True)
    _mark_omit(session_factory, run_id, 2)
    page, marked, _ = _editor_notes(session_factory, run_id)
    expected = [ABA[0], {"speaker": "Sam", "text": "four.", "start": 1.5}, ABA[2]]
    assert page == [expected, None]
    assert marked == expected


def test_the_editor_note_goes_when_the_marks_leave_one_voice(
    session_factory: sessionmaker[Session],
) -> None:
    # Browser lane bug: with all of Sam's words omitted the editor's downloads
    # print the line whole under Alex, so neither note may claim a split.
    run_id = _seed_aba(session_factory, assign=True)
    _mark_omit(session_factory, run_id, 2)
    _mark_omit(session_factory, run_id, 3)
    page, marked, _ = _editor_notes(session_factory, run_id)
    assert page == [None, None]
    assert marked is None
    assert "voices" not in json.loads(_get(session_factory, run_id, "json"))[0]


def test_a_ruling_alone_moves_the_word_marks_version(
    session_factory: sessionmaker[Session],
) -> None:
    # The island skips a payload whose version it has seen, so a change to the
    # split note with no mark or text change must still move the version.
    run_id = _seed_aba(session_factory, assign=True)
    _, before, version = _editor_notes(session_factory, run_id)
    assert before == ABA
    with session_factory() as session:
        segment = session.scalars(select(TranscriptSegment).where(
            TranscriptSegment.pipeline_run_id == run_id, TranscriptSegment.segment_index == 0,
        )).one()
        alex = session.scalars(select(Speaker).where(Speaker.display_name == "Alex")).first()
        assert alex is not None
        record_decision(session, pipeline_run_id=run_id, diarization_label="SPEAKER_00",
                        transcript_segment_id=segment.id, decision=Decision.ASSIGN,
                        speaker_id=alex.id, operator="test", idempotency_key=str(uuid.uuid4()))
        session.commit()
    _, after, moved = _editor_notes(session_factory, run_id)
    assert after is None
    assert moved != version
