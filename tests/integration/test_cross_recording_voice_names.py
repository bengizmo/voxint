"""Explore hits and saved quotes name a voice the way its recording does (#880).

Auto-enrollment numbers its placeholders across every recording, so this
recording's ``SPEAKER_01`` ("Voice 2" in the recording) can be saved as
"Voice 1" in the speakers list. The recording calls it "Voice 2" (#890); a
search hit, a saved quote and both CSV files must too, with the speakers-list
name as secondary text. Once a person names the voice, the name shows and the
secondary text goes. A saved quote's stored ``speaker_name`` is the save-time
snapshot; the board and its CSV re-derive the name, so a rename shows.
"""

import csv
import html
import io
import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_shared_naming import name
from tests.integration.test_speaker_enrollment import GATES
from tests.integration.test_speakers_name_cli import cli_db, rule  # noqa: F401
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.naming import plan_naming
from voxint.adjudication.placeholder_title import saved_elsewhere
from voxint.adjudication.resolver import label_states, label_states_for_runs, segment_states
from voxint.adjudication.transcript import TranscriptText, attributed_transcript
from voxint.adjudication.voice_names import (
    NAMED_RESOLUTIONS,
    LineName,
    LineRef,
    line_names,
    run_voice_names,
)
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_QUOTE_SAVE, mint_csrf_token
from voxint.api.explore_query import (
    KWICFilters,
    KWICRow,
    _name_voices,
    kwic_offset,
    kwic_search,
)
from voxint.config import Settings
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    DiarizationTurn,
    MediaFolder,
    MediaItem,
    PipelineRun,
    Project,
    RunStatus,
    SavedQuote,
    SegmentReviewState,
    SegmentSplitBoundary,
    Speaker,
    SpeakerAssignment,
    TranscriptSegment,
)

pytestmark = pytest.mark.usefixtures("cli_db")

CREDS = ("reviewer", "s3cret")
LABELS = ("SPEAKER_00", "SPEAKER_01", "SPEAKER_02")


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        console_projects_enabled=True,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _run(s: Session, project: Project | None = None, lines_per_label: int = 1) -> uuid.UUID:
    """A completed run whose every line mentions the waterfront. SPEAKER_00 is
    the person "Ada Roster"; SPEAKER_02 stays unnamed."""
    folder = None
    if project is not None:
        folder = MediaFolder(path=f"folder-{uuid.uuid4()}", project_id=project.id)
        s.add(folder)
        s.flush()
    media = MediaItem(
        source_path=f"incoming/talk-{uuid.uuid4().hex[:8]}.wav",
        media_folder_id=folder.id if folder else None,
    )
    s.add(media)
    s.flush()
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    s.add(run)
    s.flush()
    index = 0
    for label in LABELS:
        for _ in range(lines_per_label):
            s.add(
                TranscriptSegment(
                    pipeline_run_id=run.id,
                    segment_index=index,
                    start_seconds=float(index),
                    end_seconds=index + 1.0,
                    raw_text=f"the waterfront plan {label.lower()}",
                    diarization_label=label,
                )
            )
            index += 1
    for turn, label in enumerate(LABELS):
        s.add(
            DiarizationTurn(
                pipeline_run_id=run.id,
                turn_index=turn,
                start_seconds=float(turn),
                end_seconds=turn + 1.0,
                label=label,
                skip_reason="too_short",
            )
        )
    s.flush()
    ada = s.query(Speaker).filter_by(display_name="Ada Roster").one_or_none()
    if ada is None:
        ada = Speaker(display_name="Ada Roster")
        s.add(ada)
        s.flush()
    rule(s, run.id, ada, Decision.ASSIGN)
    return run.id


def _auto_saved(s: Session, run: uuid.UUID, stored: str = "Voice 1") -> Speaker:
    """Auto-enrollment saved SPEAKER_01 ("Voice 2" here) as ``stored``."""
    saved = Speaker(display_name=stored)
    s.add(saved)
    s.flush()
    rule(s, run, saved, Decision.AUTO_ENROLL, label="SPEAKER_01")
    s.commit()
    return saved


def _rename_saved(s: Session, run: uuid.UUID, new_name: str) -> None:
    plan = plan_naming(s, run, "SPEAKER_01", new_name, existing="refuse")
    name(s, run, new_name, label="SPEAKER_01", expected=plan.fingerprint)
    s.commit()


def _recording(s: Session, run: uuid.UUID) -> str:
    """The run's recording as the console names it (no title: the file name)."""
    return s.get_one(PipelineRun, run).media_item.source_path.rsplit("/", 1)[-1]


def _segment(s: Session, run: uuid.UUID, label: str) -> TranscriptSegment:
    return (
        s.query(TranscriptSegment)
        .filter_by(pipeline_run_id=run, diarization_label=label)
        .order_by(TranscriptSegment.segment_index)
        .first()
    )  # type: ignore[return-value]


def _hits(s: Session) -> dict[str, tuple[str | None, str | None]]:
    """Explore hit text tail (the label) -> (shown name, where it was saved
    when that is another recording)."""
    rows = kwic_search(s, KWICFilters(query="waterfront"), limit=200).rows
    return {
        f"{row.right_context.split()[-1]}": (row.speaker_name, row.speaker_saved_from)
        for row in rows
    }


# ---- Explore search ------------------------------------------------------------


def test_an_explore_hit_names_an_auto_saved_voice_as_its_recording_does(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _run(s)
        _auto_saved(s, run)
        assert _hits(s) == {
            "speaker_00": ("Ada Roster", None),
            # Saved from this recording: nowhere else to point to, and its
            # stored "Voice 1" is never shown (#935).
            "speaker_01": ("Voice 2", None),
            # An unnamed label reads as the recording calls it, not blank.
            "speaker_02": ("Voice 3", None),
        }


def test_an_explore_hit_shows_the_name_once_the_saved_voice_is_named(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _run(s)
        saved = _auto_saved(s, run)
        _rename_saved(s, run, "Priya Shah")
        s.refresh(saved)
        assert saved.display_name == "Priya Shah"
        assert _hits(s)["speaker_01"] == ("Priya Shah", None)


def test_a_line_override_to_the_saved_voice_uses_the_recordings_number(
    session_factory: sessionmaker[Session],
) -> None:
    """A per-line ruling that names the auto-saved voice reads as the
    recording's "Voice 2" too, never as its stored name."""
    with session_factory() as s:
        run = _run(s)
        saved = _auto_saved(s, run)
        line = _segment(s, run, "SPEAKER_02")
        record_decision(
            s,
            pipeline_run_id=run,
            diarization_label="SPEAKER_02",
            decision=Decision.ASSIGN,
            operator="seed",
            idempotency_key=str(uuid.uuid4()),
            speaker_id=saved.id,
            transcript_segment_id=line.id,
        )
        s.commit()
        assert _hits(s)["speaker_02"] == ("Voice 2", None)


def test_each_recording_names_its_own_hits(session_factory: sessionmaker[Session]) -> None:
    """The same stored placeholder can read differently in two recordings:
    each hit takes its own recording's number, and a hit in a recording it
    was not saved from says where it was (#935)."""
    with session_factory() as s:
        run_a = _run(s)
        saved = _auto_saved(s, run_a, stored="Voice 1")
        run_b = _run(s)
        rule(s, run_b, saved, Decision.ASSIGN, label="SPEAKER_02")
        s.commit()
        rows = kwic_search(s, KWICFilters(query="waterfront"), limit=200).rows
        shown = {
            (row.run_id, row.right_context.split()[-1]): (row.speaker_name, row.speaker_saved_from)
            for row in rows
        }
        source = _recording(s, run_a)
        assert shown[(run_a, "speaker_01")] == ("Voice 2", None)
        assert shown[(run_b, "speaker_02")] == ("Voice 3", f"Voice 2 in {source}")
        assert shown[(run_b, "speaker_01")] == ("Voice 2", None)


def _queries(s: Session, pairs: list[LineRef]) -> int:
    seen = 0

    def tick(*_args: Any, **_kwargs: Any) -> None:
        nonlocal seen
        seen += 1

    bind = s.get_bind()
    event.listen(bind, "before_cursor_execute", tick)
    try:
        assert len(line_names(s, pairs, locate=kwic_offset)) == len(pairs)
    finally:
        event.remove(bind, "before_cursor_execute", tick)
    return seen


def _lines(s: Session, runs: list[uuid.UUID]) -> list[LineRef]:
    return [
        LineRef(seg.pipeline_run_id, seg.id)
        for seg in s.query(TranscriptSegment).filter(TranscriptSegment.pipeline_run_id.in_(runs))
    ]


def _busy_run(s: Session, lines_per_label: int = 1) -> uuid.UUID:
    """A run with every naming input present: an auto-saved voice two labels
    share (so the auto-enroll ledger lookup runs), and a per-line override."""
    run = _run(s, lines_per_label=lines_per_label)
    saved = _auto_saved(s, run, stored=f"Voice {uuid.uuid4().int % 10**12 + 100}")
    rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_02")
    record_decision(
        s,
        pipeline_run_id=run,
        diarization_label="SPEAKER_00",
        decision=Decision.ASSIGN,
        operator="seed",
        idempotency_key=str(uuid.uuid4()),
        speaker_id=saved.id,
        transcript_segment_id=_segment(s, run, "SPEAKER_00").id,
    )
    s.commit()
    return run


def test_naming_costs_the_same_queries_for_1_and_10_recordings(
    session_factory: sessionmaker[Session],
) -> None:
    """Every naming input loads once for all a page's recordings, so neither
    the number of recordings nor the number of hits changes the query count."""
    with session_factory() as s:
        one = [_busy_run(s)]
        ten = [_busy_run(s) for _ in range(10)]
        ten_long = [_busy_run(s, lines_per_label=3) for _ in range(10)]
        assert len(_lines(s, ten_long)) == 3 * len(_lines(s, ten))
        counts = {
            "1 recording": _queries(s, _lines(s, one)),
            "10 recordings": _queries(s, _lines(s, ten)),
            "10 recordings, 3x hits": _queries(s, _lines(s, ten_long)),
        }
        assert len(set(counts.values())) == 1, counts


def _reference_names(s: Session, pairs: list[LineRef]) -> dict[LineRef, LineName]:
    """The per-recording path line_names shipped with first (aeb2c7f1):
    label_states, segment_states and run_voice_names, one run at a time."""
    out: dict[LineRef, LineName] = {}
    for ref in pairs:
        run_id, segment_id = ref.run_id, ref.segment_id
        seg = s.get(TranscriptSegment, segment_id)
        assert seg is not None
        states = {st.label: st for st in label_states(s, run_id)}
        overrides = segment_states(s, run_id)
        names = run_voice_names(s, run_id, states=states, overrides=overrides)
        elsewhere = saved_elsewhere(
            s, s.get_one(PipelineRun, run_id).media_item_id, names.placeholder_labels
        )
        override = overrides.get(segment_id)
        if override is not None:
            out[ref] = LineName(
                names.override(override, seg),
                elsewhere.get(override.speaker_id)
                if names.override_saved_as(override)
                else None,
                override.speaker_name,
                override.speaker_id,
            )
        else:
            state = states.get(seg.diarization_label or "")
            named = state is not None and state.resolution in NAMED_RESOLUTIONS
            unnamed = names.unnamed_saved(state)
            out[ref] = LineName(
                names.label(state, seg.diarization_label),
                elsewhere.get(unnamed) if unnamed is not None else None,
                state.speaker_name if named and state is not None else None,
                state.speaker_id if named and state is not None else None,
            )
    return out


def test_the_batched_path_matches_the_per_recording_path(
    session_factory: sessionmaker[Session],
) -> None:
    """Many naming cases in one page: each line's name, and each run's label
    states, equal what the per-recording readers give."""
    with session_factory() as s:
        runs = []
        # An auto-saved voice two labels share, and a line override to it.
        runs.append(_busy_run(s))
        # A person whose name reads like this recording's unnamed "Voice 3".
        run = _run(s)
        person = Speaker(display_name="Voice 3")
        s.add(person)
        s.flush()
        rule(s, run, person, Decision.ASSIGN, label="SPEAKER_01")
        runs.append(run)
        # A revoked auto-save, then the voice given to two labels by hand.
        run = _run(s)
        saved = _auto_saved(s, run, stored="Voice 40")
        enrolled = (
            s.query(AdjudicationDecision)
            .filter_by(pipeline_run_id=run, decision=Decision.AUTO_ENROLL.value)
            .one()
        )
        record_decision(
            s, pipeline_run_id=run, diarization_label="SPEAKER_01",
            decision=Decision.REVOKE, operator="seed", idempotency_key=str(uuid.uuid4()),
            voids_decision_id=enrolled.id,
        )
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_02")
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_01")
        runs.append(run)
        # An excluded label and an unknown one, and a renamed saved voice.
        run = _run(s)
        _auto_saved(s, run, stored="Voice 41")
        _rename_saved(s, run, "Priya Shah")
        for label, decision in (("SPEAKER_00", Decision.EXCLUDE), ("SPEAKER_02", Decision.UNKNOWN)):
            record_decision(
                s, pipeline_run_id=run, diarization_label=label, decision=decision,
                operator="seed", idempotency_key=str(uuid.uuid4()),
            )
        runs.append(run)
        # A merged-away speaker still names its lines by its merge target.
        run = _run(s)
        old, target = Speaker(display_name="Bo"), Speaker(display_name="Bo Target")
        s.add_all([old, target])
        s.flush()
        rule(s, run, old, Decision.ASSIGN, label="SPEAKER_02")
        old.merged_into_id = target.id
        old.merged_at = datetime.now(tz=UTC)
        runs.append(run)
        s.commit()

        pairs = _lines(s, runs)
        batched = line_names(s, pairs)
        assert batched == _reference_names(s, pairs)
        shown = {name.name for name in batched.values()}
        assert {"Voice 3 (saved voice)", "Priya Shah", "Bo Target"} <= shown
        by_run = label_states_for_runs(s, runs)
        assert all(by_run[r] == label_states(s, r) for r in runs)


# ---- Explore page and CSV -------------------------------------------------------


def _explore_props(client: TestClient) -> dict[str, Any]:
    body = client.get("/explore", params={"q": "waterfront"}).text
    match = re.search(r"data-island=\"explore\" data-props='([^']+)'", body)
    assert match
    return json.loads(html.unescape(match.group(1)))  # type: ignore[no-any-return]


def test_the_explore_page_and_csv_carry_the_recordings_name(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    with session_factory() as s:
        run = _run(s)
        saved = _auto_saved(s, run)
        other = _run(s)
        rule(s, other, saved, Decision.ASSIGN, label="SPEAKER_02")
        s.commit()
        source = _recording(s, run)
    found = _explore_props(client)["rows"]
    rows = {r["right_context"].split()[-1]: r for r in found if r["run_id"] == str(run)}
    assert rows["speaker_01"]["speaker_name"] == "Voice 2"
    # Saved from this recording: nothing to add (#935).
    assert rows["speaker_01"]["speaker_saved_from"] is None
    assert rows["speaker_00"]["speaker_saved_from"] is None
    there = {r["right_context"].split()[-1]: r for r in found if r["run_id"] == str(other)}
    assert there["speaker_02"]["speaker_name"] == "Voice 3"
    assert there["speaker_02"]["speaker_saved_from"] == f"Voice 2 in {source}"

    body = client.get("/explore", params={"q": "waterfront"}).text
    assert f'title="Same voice as Voice 2 in {source}"' in body
    assert "speakers list as" not in body

    exported = client.get("/explore/csv", params={"q": "waterfront"}).text
    reader = csv.DictReader(io.StringIO(exported))
    # speaker_name holds the screen's name; the new last column the
    # speakers-list name, empty for a line with no speaker.
    assert reader.fieldnames == [
        "left_context", "hit", "right_context", "speaker_name", "run_id",
        "media_title", "start_seconds", "confidence", "suspect", "speaker_list_name",
    ]
    by_tail = {
        row["right_context"].split()[-1]: (row["speaker_name"], row["speaker_list_name"])
        for row in reader
        if row["run_id"] == str(run)
    }
    assert by_tail == {
        "speaker_00": ("Ada Roster", "Ada Roster"),
        "speaker_01": ("Voice 2", "Voice 1"),
        "speaker_02": ("Voice 3", ""),
    }


def test_the_csvs_tell_apart_voices_two_recordings_both_call_voice_2(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    """Two different auto-saved voices both read "Voice 2" in their own
    recordings; speaker_list_name keeps them apart in both CSV files."""
    with session_factory() as s:
        project = Project(name=f"Project {uuid.uuid4()}")
        s.add(project)
        s.flush()
        run_a, run_b = _run(s, project), _run(s, project)
        _auto_saved(s, run_a, stored="Voice 1")
        _auto_saved(s, run_b, stored="Voice 7")
        segments = {run: _segment(s, run, "SPEAKER_01").id for run in (run_a, run_b)}
        project_id = project.id
    exported = client.get("/explore/csv", params={"q": "waterfront"}).text
    rows = [
        (row["run_id"], row["speaker_name"], row["speaker_list_name"])
        for row in csv.DictReader(io.StringIO(exported))
        if row["right_context"].endswith("speaker_01")
    ]
    assert sorted(rows) == sorted(
        [(str(run_a), "Voice 2", "Voice 1"), (str(run_b), "Voice 2", "Voice 7")]
    )
    for run, segment in segments.items():
        _save(client, run, segment, "Voice 2")
    quoted = {(r["speaker_name"], r["speaker_list_name"]) for r in _quote_csv(client, project_id)}
    assert quoted == {("Voice 2", "Voice 1"), ("Voice 2", "Voice 7")}


# ---- saved quotes ---------------------------------------------------------------


def _save(client: TestClient, run: uuid.UUID, segment: uuid.UUID, speaker: str) -> None:
    form = {
        "segment_id": str(segment),
        "run_id": str(run),
        "search_query": "waterfront",
        "left_context": "the",
        "hit": "waterfront",
        "right_context": "plan",
        "media_title": "Council meeting",
        "start_seconds": 1.0,
        "speaker_name": speaker,
        "csrf_token": mint_csrf_token(client.app.state.csrf_secret, CSRF_QUOTE_SAVE),
    }
    assert client.post("/quotes", data=form).status_code == 201


def _board(client: TestClient, project_id: uuid.UUID) -> list[dict[str, Any]]:
    body = client.get(f"/projects/{project_id}").text
    match = re.search(r"data-island=\"quote-board\"\s+data-props='([^']+)'", body)
    assert match
    return json.loads(html.unescape(match.group(1)))["quotes"]  # type: ignore[no-any-return]


def _quote_csv(client: TestClient, project_id: uuid.UUID) -> list[dict[str, str]]:
    resp = client.get(f"/projects/{project_id}/quotes/csv")
    assert resp.status_code == 200
    return list(csv.DictReader(io.StringIO(resp.text)))


def test_a_saved_quote_names_the_voice_as_its_recording_does_now(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    with session_factory() as s:
        project = Project(name=f"Project {uuid.uuid4()}")
        s.add(project)
        s.flush()
        run = _run(s, project)
        _auto_saved(s, run)
        segment = _segment(s, run, "SPEAKER_01").id
        project_id = project.id
    # Saved by an older page that sent the speakers-list name: the stored
    # snapshot is not what the board shows.
    _save(client, run, segment, "Voice 1")

    (quote,) = _board(client, project_id)
    # Saved from this recording: nothing to add, never the stored name (#935).
    assert (quote["speaker_name"], quote["speaker_saved_from"]) == ("Voice 2", None)
    (row,) = _quote_csv(client, project_id)
    assert row["speaker_name"] == "Voice 2"
    assert list(row) == [
        "search_query", "left_context", "hit", "right_context", "speaker_name",
        "media_title", "start_seconds", "note", "saved_at", "speaker_list_name",
    ]
    assert row["speaker_list_name"] == "Voice 1"

    # A rename after saving shows on the board and in the CSV.
    with session_factory() as s:
        _rename_saved(s, run, "Priya Shah")
    (quote,) = _board(client, project_id)
    assert (quote["speaker_name"], quote["speaker_saved_from"]) == ("Priya Shah", None)
    (row,) = _quote_csv(client, project_id)
    assert (row["speaker_name"], row["speaker_list_name"]) == ("Priya Shah", "Priya Shah")


# ---- split lines ----------------------------------------------------------------

SPLIT_WORDS = (" the", " waterfront", " plan", " for", " the", " harbour")


def _split_run(s: Session, project: Project | None = None) -> tuple[uuid.UUID, uuid.UUID]:
    """A run whose one line is split before word 3: "the waterfront plan" |
    "for the harbour". SPEAKER_00 is Ada Roster."""
    run = _run(s, project)
    line = TranscriptSegment(
        pipeline_run_id=run,
        segment_index=99,
        start_seconds=10.0,
        end_seconds=16.0,
        raw_text="".join(SPLIT_WORDS),
        diarization_label="SPEAKER_00",
        words=[
            {"word": w, "start": 10.0 + i, "end": 10.5 + i} for i, w in enumerate(SPLIT_WORDS)
        ],
    )
    s.add(line)
    s.flush()
    s.add(
        SegmentSplitBoundary(
            pipeline_run_id=run, parent_segment_id=line.id, word_index=3, operator="seed"
        )
    )
    s.flush()
    return run, line.id


def _assign(
    s: Session,
    run: uuid.UUID,
    segment: uuid.UUID,
    speaker: Speaker,
    words: tuple[int, int] | None = None,
) -> None:
    record_decision(
        s,
        pipeline_run_id=run,
        diarization_label="SPEAKER_00",
        decision=Decision.ASSIGN,
        operator="seed",
        idempotency_key=str(uuid.uuid4()),
        speaker_id=speaker.id,
        transcript_segment_id=segment,
        start_word_index=words[0] if words else None,
        end_word_index=words[1] if words else None,
    )


def _hit_name(s: Session, query: str, segment: uuid.UUID) -> str | None:
    (row,) = [r for r in kwic_search(s, KWICFilters(query=query)).rows if r.segment_id == segment]
    return row.speaker_name


def _transcript_name(s: Session, run: uuid.UUID, segment: uuid.UUID, word: str) -> str:
    (line,) = [
        line
        for line in attributed_transcript(s, run, text=TranscriptText.CORRECTED)
        if line.segment_id == segment and word in line.text.split()
    ]
    return line.speaker


def test_a_hit_in_a_split_piece_takes_that_pieces_speaker(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, line = _split_run(s)
        priya = Speaker(display_name="Priya Shah")
        s.add(priya)
        s.flush()
        _assign(s, run, line, priya, (3, 6))
        s.commit()
        assert _hit_name(s, "harbour", line) == "Priya Shah"
        assert _hit_name(s, "harbour", line) == _transcript_name(s, run, line, "harbour")
        assert _hit_name(s, "plan", line) == "Ada Roster"
        assert _hit_name(s, "plan", line) == _transcript_name(s, run, line, "plan")


def test_a_hidden_whole_line_override_is_never_shown(
    session_factory: sessionmaker[Session],
) -> None:
    """Both pieces carry their own ruling, so the transcript never shows the
    whole-line override; neither does a hit."""
    with session_factory() as s:
        run, line = _split_run(s)
        bo, priya = Speaker(display_name="Bo Hidden"), Speaker(display_name="Priya Shah")
        ada = s.query(Speaker).filter_by(display_name="Ada Roster").one()
        s.add_all([bo, priya])
        s.flush()
        _assign(s, run, line, bo)
        _assign(s, run, line, ada, (0, 3))
        _assign(s, run, line, priya, (3, 6))
        s.commit()
        assert _hit_name(s, "plan", line) == "Ada Roster" == _transcript_name(s, run, line, "plan")
        assert _hit_name(s, "harbour", line) == "Priya Shah"


def test_a_hit_that_cannot_be_placed_names_every_piece(
    session_factory: sessionmaker[Session],
) -> None:
    """Text corrected after the split no longer maps to the pieces' words:
    the hit names each piece's voice rather than guessing one."""
    with session_factory() as s:
        run, line = _split_run(s)
        priya = Speaker(display_name="Priya Shah")
        s.add(priya)
        s.flush()
        _assign(s, run, line, priya, (3, 6))
        s.add(
            SegmentReviewState(
                transcript_segment_id=line,
                pipeline_run_id=run,
                corrected_text="the waterfront plan for our harbour",
                corrected_at=datetime.now(tz=UTC),
            )
        )
        s.commit()
        (row,) = [
            r for r in kwic_search(s, KWICFilters(query="harbour")).rows if r.segment_id == line
        ]
        assert (row.speaker_name, row.speaker_list_name) == (
            "Ada Roster / Priya Shah",
            "Ada Roster / Priya Shah",
        )


def test_a_quote_on_a_split_line_takes_its_pieces_speaker(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    with session_factory() as s:
        project = Project(name=f"Project {uuid.uuid4()}")
        s.add(project)
        s.flush()
        run, line = _split_run(s, project)
        priya = Speaker(display_name="Priya Shah")
        s.add(priya)
        s.flush()
        _assign(s, run, line, priya, (0, 3))
        s.commit()
        row = next(
            r for r in kwic_search(s, KWICFilters(query="plan")).rows if r.segment_id == line
        )
        project_id = project.id
    form = {
        "segment_id": str(line),
        "run_id": str(run),
        "search_query": "plan",
        "left_context": row.left_context,
        "hit": row.hit,
        "right_context": row.right_context,
        "media_title": "Council meeting",
        "start_seconds": 13.0,
        "csrf_token": mint_csrf_token(client.app.state.csrf_secret, CSRF_QUOTE_SAVE),
    }
    saved = client.post("/quotes", data=form)
    assert saved.status_code == 201, saved.text
    (quote,) = _board(client, project_id)
    assert quote["speaker_name"] == "Priya Shah"
    (exported,) = _quote_csv(client, project_id)
    assert (exported["speaker_name"], exported["speaker_list_name"]) == (
        "Priya Shah",
        "Priya Shah",
    )


# ---- Explore speaker id and filter ------------------------------------------------


def _filtered(s: Session, query: str, speaker: Speaker) -> list[KWICRow]:
    return kwic_search(s, KWICFilters(query=query, speaker_id=speaker.id), limit=200).rows


def test_the_speaker_filter_and_id_follow_the_resolved_voice(
    session_factory: sessionmaker[Session],
) -> None:
    """A revoked later ruling, a grounded voice match and a merge: each hit's
    id and the speaker filter agree with the name the hit shows."""
    with session_factory() as s:
        run = _run(s)
        ada = s.query(Speaker).filter_by(display_name="Ada Roster").one()
        bo, cleo = Speaker(display_name="Bo Later"), Speaker(display_name="Cleo Match")
        old, target = Speaker(display_name="Dee Old"), Speaker(display_name="Dee Target")
        s.add_all([bo, cleo, old, target])
        s.flush()
        # SPEAKER_00: Ada, then Bo, and the Bo ruling undone.
        later = record_decision(
            s, pipeline_run_id=run, diarization_label="SPEAKER_00", decision=Decision.ASSIGN,
            operator="seed", idempotency_key=str(uuid.uuid4()), speaker_id=bo.id,
        )
        record_decision(
            s, pipeline_run_id=run, diarization_label="SPEAKER_00", decision=Decision.REVOKE,
            operator="seed", idempotency_key=str(uuid.uuid4()), voids_decision_id=later.id,
        )
        # SPEAKER_01: ruled to a speaker since merged into Dee Target.
        rule(s, run, old, Decision.ASSIGN, label="SPEAKER_01")
        old.merged_into_id = target.id
        old.merged_at = datetime.now(tz=UTC)
        # SPEAKER_02: no ruling, a grounded voice match to Cleo.
        s.add(
            SpeakerAssignment(
                pipeline_run_id=run, diarization_label="SPEAKER_02", speaker_id=cleo.id,
                method="cosine", confidence=0.9, grounded=True,
            )
        )
        s.commit()

        found = kwic_search(s, KWICFilters("waterfront")).rows
        rows = {r.right_context.split()[-1]: r for r in found}
        assert {tail: (r.speaker_name, r.speaker_id) for tail, r in rows.items()} == {
            "speaker_00": ("Ada Roster", ada.id),
            "speaker_01": ("Dee Target", target.id),
            "speaker_02": ("Cleo Match", cleo.id),
        }
        for speaker, tail in ((ada, "speaker_00"), (target, "speaker_01"), (old, "speaker_01"),
                              (cleo, "speaker_02")):
            hits = _filtered(s, "waterfront", speaker)
            assert [r.right_context.split()[-1] for r in hits] == [tail], speaker.display_name
        assert _filtered(s, "waterfront", bo) == []


def test_the_speaker_filter_keeps_only_hits_in_that_speakers_piece(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, line = _split_run(s)
        priya = Speaker(display_name="Priya Shah")
        s.add(priya)
        s.flush()
        _assign(s, run, line, priya, (3, 6))
        s.commit()
        (hit,) = _filtered(s, "harbour", priya)
        assert (hit.segment_id, hit.speaker_name, hit.speaker_id) == (line, "Priya Shah", priya.id)
        assert [r.segment_id for r in _filtered(s, "plan", priya)] == []


def test_a_voice_saved_from_this_recording_reads_with_no_note(
    session_factory: sessionmaker[Session],
) -> None:
    """A placeholder saved from this recording's own Voice 2 reads "Voice 2"
    with no note, on its label's lines and on a line an override gives it:
    there is no other recording to point to (#935)."""
    with session_factory() as s:
        run = _run(s)
        saved = _auto_saved(s, run, stored="Voice 2")
        record_decision(
            s,
            pipeline_run_id=run,
            diarization_label="SPEAKER_02",
            decision=Decision.ASSIGN,
            operator="seed",
            idempotency_key=str(uuid.uuid4()),
            speaker_id=saved.id,
            transcript_segment_id=_segment(s, run, "SPEAKER_02").id,
        )
        s.commit()
        hits = _hits(s)
        assert hits["speaker_01"] == ("Voice 2", None)
        assert hits["speaker_02"] == ("Voice 2", None)


# ---- edge cases ------------------------------------------------------------------


def _ghost_quote(project_id: uuid.UUID, run: uuid.UUID) -> SavedQuote:
    """A quote whose line no longer exists, as a concurrent restart from
    transcription leaves one between the list query and the naming one."""
    return SavedQuote(
        id=uuid.uuid4(), project_id=project_id, segment_id=uuid.uuid4(), run_id=run,
        search_query="waterfront", left_context="the", hit="waterfront",
        right_context="plan", speaker_name=None, media_title="Gone", start_seconds=0.0,
        note=None, operator="seed",
    )


def test_a_line_deleted_mid_request_is_left_out_not_a_500(
    session_factory: sessionmaker[Session], client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    with session_factory() as s:
        project = Project(name=f"Project {uuid.uuid4()}")
        s.add(project)
        s.flush()
        run = _run(s, project)
        segment = _segment(s, run, "SPEAKER_00").id
        project_id = project.id
        s.commit()
        ghost_row = KWICRow(
            left_context="the", hit="waterfront", right_context="plan", speaker_name=None,
            speaker_id=None, run_id=run, media_title="Gone", segment_id=uuid.uuid4(),
            start_seconds=0.0, confidence=None, suspect=False,
        )
        assert _name_voices(s, [ghost_row]) == []
    _save(client, run, segment, "Ada Roster")

    import voxint.api.routers.projects as projects_router
    import voxint.api.saved_quotes as saved_quotes

    real_list = saved_quotes.list_quotes

    def with_ghost(session: Session, pid: uuid.UUID, **kwargs: Any) -> Any:
        quotes, total = real_list(session, pid, **kwargs)
        return [*quotes, _ghost_quote(pid, run)], total + 1

    monkeypatch.setattr(saved_quotes, "list_quotes", with_ghost)
    monkeypatch.setattr(projects_router, "list_quotes", with_ghost)
    assert [q["speaker_name"] for q in _board(client, project_id)] == ["Ada Roster"]
    assert [r["speaker_name"] for r in _quote_csv(client, project_id)] == ["Ada Roster"]


def test_excluded_unknown_and_unlabelled_lines_read_as_the_transcript_does(
    session_factory: sessionmaker[Session],
) -> None:
    """The chip and the CSV print exactly the transcript's speaker text for
    lines with no speaker, with an empty speaker_list_name."""
    with session_factory() as s:
        run = _run(s)
        for label, decision in (("SPEAKER_01", Decision.EXCLUDE), ("SPEAKER_02", Decision.UNKNOWN)):
            record_decision(
                s, pipeline_run_id=run, diarization_label=label, decision=decision,
                operator="seed", idempotency_key=str(uuid.uuid4()),
            )
        s.add(
            TranscriptSegment(
                pipeline_run_id=run, segment_index=50, start_seconds=50.0, end_seconds=51.0,
                raw_text="the waterfront plan nolabel", diarization_label=None,
            )
        )
        s.commit()
        transcript = {
            line.text.split()[-1]: line.speaker
            for line in attributed_transcript(s, run, text=TranscriptText.CORRECTED)
        }
        rows = kwic_search(s, KWICFilters(query="waterfront"), limit=200).rows
        shown = {r.right_context.split()[-1]: (r.speaker_name, r.speaker_list_name) for r in rows}
        assert shown == {
            "speaker_00": ("Ada Roster", "Ada Roster"),
            "speaker_01": ("Voice 2 (not a person)", None),
            "speaker_02": ("Voice 3 (can't tell)", None),
            "nolabel": ("(no speaker)", None),
        }
        assert {tail: name for tail, (name, _) in shown.items()} == transcript


def test_runs_with_no_turns_or_a_label_without_turns(
    session_factory: sessionmaker[Session],
) -> None:
    """A run with no diarization turns has no label states, and a line whose
    label has no turn has none either: both read their "Voice N"."""
    with session_factory() as s:
        bare = _run(s)
        s.query(DiarizationTurn).filter_by(pipeline_run_id=bare).delete()
        mixed = _run(s)
        s.add(
            TranscriptSegment(
                pipeline_run_id=mixed, segment_index=60, start_seconds=60.0, end_seconds=61.0,
                raw_text="the waterfront plan speaker_05", diarization_label="SPEAKER_05",
            )
        )
        s.commit()
        refs = _lines(s, [bare, mixed])
        names = line_names(s, refs)
        assert names == _reference_names(s, refs)
        by_run = {
            (ref.run_id, label): names[ref].name
            for ref in refs
            for label in [s.get(TranscriptSegment, ref.segment_id).diarization_label]  # type: ignore[union-attr]
        }
        assert by_run[(bare, "SPEAKER_00")] == "Voice 1"
        assert by_run[(mixed, "SPEAKER_00")] == "Ada Roster"
        assert by_run[(mixed, "SPEAKER_05")] == "Voice 6"


def test_one_placeholder_reads_each_recordings_own_recorded_label(
    session_factory: sessionmaker[Session],
) -> None:
    """Auto-enrollment recorded the same placeholder on SPEAKER_01 in one run
    and on SPEAKER_02 in another; a second label gives it the voice in each,
    so each run's own ledger picks its number."""
    with session_factory() as s:
        run_a, run_b = _run(s), _run(s)
        saved = _auto_saved(s, run_a, stored="Voice 1")
        rule(s, run_a, saved, Decision.ASSIGN, label="SPEAKER_02")
        rule(s, run_b, saved, Decision.AUTO_ENROLL, label="SPEAKER_02", evidence="linked")
        rule(s, run_b, saved, Decision.ASSIGN, label="SPEAKER_01")
        s.commit()
        refs = _lines(s, [run_a, run_b])
        names = line_names(s, refs)
        assert names == _reference_names(s, refs)
        shown = {
            (ref.run_id, names[ref].name, names[ref].saved_from)
            for ref in refs
            if names[ref].speaker_id == saved.id
        }
        # Only the recording it was not saved from says where it was (#935).
        assert shown == {
            (run_a, "Voice 2", None),
            (run_b, "Voice 3", f"Voice 2 in {_recording(s, run_a)}"),
        }


def test_line_names_skips_a_line_of_another_run_and_takes_no_lines(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run_a, run_b = _run(s), _run(s)
        s.commit()
        stray = LineRef(run_b, _segment(s, run_a, "SPEAKER_00").id)
        assert line_names(s, [stray]) == {}
        assert line_names(s, []) == {}


def test_the_batched_label_states_match_with_gates(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        runs = [_busy_run(s), _run(s)]
        s.add(
            SpeakerAssignment(
                pipeline_run_id=runs[1], diarization_label="SPEAKER_02",
                speaker_id=s.query(Speaker).filter_by(display_name="Ada Roster").one().id,
                method="cosine", confidence=0.9, grounded=True,
            )
        )
        s.commit()
        batched = label_states_for_runs(s, runs, GATES)
        assert all(batched[r] == label_states(s, r, GATES) for r in runs)


def test_ruling_lookups_join_only_under_a_speaker_filter() -> None:
    """An unfiltered search names its page in Python; its SQL reads no
    per-line ruling (#880 review: those laterals ran on every hit)."""
    from voxint.api.explore_query import _scoped_rows

    plain = str(_scoped_rows(KWICFilters(query="plan")))
    assert "segment_decision" not in plain and "label_decision" not in plain
    filtered = str(
        _scoped_rows(KWICFilters(query="plan", speaker_id=uuid.uuid4()), aliases=frozenset())
    )
    assert "segment_decision" in filtered and "label_decision" in filtered


def test_the_filter_finds_an_unlabelled_line_only_through_its_own_ruling(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _run(s)
        bo = Speaker(display_name="Bo Line")
        s.add(bo)
        s.flush()
        lines = []
        for index in (70, 71):
            line = TranscriptSegment(
                pipeline_run_id=run, segment_index=index, start_seconds=float(index),
                end_seconds=index + 1.0, raw_text=f"the waterfront plan nolabel{index}",
                diarization_label=None,
            )
            s.add(line)
            lines.append(line)
        s.flush()
        record_decision(
            s, pipeline_run_id=run, diarization_label="", decision=Decision.ASSIGN,
            operator="seed", idempotency_key=str(uuid.uuid4()), speaker_id=bo.id,
            transcript_segment_id=lines[0].id,
        )
        s.commit()
        hits = _filtered(s, "waterfront", bo)
        assert [(h.segment_id, h.speaker_name) for h in hits] == [(lines[0].id, "Bo Line")]


def test_a_phrase_across_a_split_names_both_pieces(
    session_factory: sessionmaker[Session],
) -> None:
    """ "plan for" ends Ada's piece and starts Priya's: the hit names both,
    and either speaker's filter keeps it."""
    with session_factory() as s:
        run, line = _split_run(s)
        priya = Speaker(display_name="Priya Shah")
        s.add(priya)
        s.flush()
        _assign(s, run, line, priya, (3, 6))
        s.commit()
        ada = s.query(Speaker).filter_by(display_name="Ada Roster").one()
        assert _hit_name(s, '"plan for"', line) == "Ada Roster / Priya Shah"
        for speaker in (ada, priya):
            hits = [h for h in _filtered(s, '"plan for"', speaker) if h.segment_id == line]
            assert len(hits) == 1, speaker.display_name
        # A phrase inside one piece still reads as that piece alone.
        assert _hit_name(s, '"for the harbour"', line) == "Priya Shah"
