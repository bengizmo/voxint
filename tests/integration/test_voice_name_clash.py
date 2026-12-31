"""Two voices in one recording that would read the same (#846), against Postgres.

An unnamed label shows "Voice N" from its own label number, while a roster
speaker a person named keeps that name, so one recording can show "Voice 2"
twice. (An unnamed auto-saved placeholder shows the recording's own label
number instead, #880, ``test_autosaved_voice_label.py``, so it only clashes
where a per-line override alone names it.) The shared rule
(``voxint.adjudication.voice_names``) adds "(saved voice)" to the roster
side, and every reader shows it: ``list_voices``, the transcript, every export
format, the run assets, the editor's island props and the label JSON. Without
a clash nothing changes, which the characterization test at the bottom pins
byte for byte.
"""

import dataclasses
import hashlib
import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_review_api import _CSRF_KEY
from tests.integration.test_shared_naming import _seed_completed_run, placeholder_in
from tests.integration.test_speakers_name_cli import cli_db, rule, snapshot  # noqa: F401
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.naming import list_voices
from voxint.adjudication.splits import record_split
from voxint.adjudication.transcript import TranscriptText, attributed_transcript
from voxint.adjudication.turns import attributed_turns
from voxint.adjudication.voice_names import SAVED_VOICE_QUALIFIER, run_voice_names
from voxint.api.app import create_app
from voxint.api.speaker_timeline import build_speaker_timeline
from voxint.cli import main
from voxint.config import Settings
from voxint.db.models import (
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    TranscriptSegment,
)
from voxint.enrichment.run_assets import load_source, source_content_hash
from voxint.export import TranscriptFormat
from voxint.export.service import MarkdownStyle, TxtProfile, render_run_transcript

pytestmark = pytest.mark.usefixtures("cli_db")

CREDS = ("reviewer", "s3cret")
API_KEY = "synthetic-api-key"
SAVED = f"Voice 2 ({SAVED_VOICE_QUALIFIER})"

# Every transcript export layout: each format's default, plus the named md and
# txt layouts. RTTM is left out: it prints raw diarization labels, no names.
LAYOUTS: list[tuple[TranscriptFormat, MarkdownStyle | TxtProfile | None]] = [
    (TranscriptFormat.TXT, None),
    (TranscriptFormat.TXT, MarkdownStyle.TURNS),
    (TranscriptFormat.TXT, TxtProfile.READING),
    (TranscriptFormat.TXT, TxtProfile.CLOCK),
    (TranscriptFormat.MARKDOWN, None),
    (TranscriptFormat.MARKDOWN, MarkdownStyle.BLOCKS),
    (TranscriptFormat.SRT, None),
    (TranscriptFormat.VTT, None),
    (TranscriptFormat.JSON, None),
]


def _exports(s: Session, run: uuid.UUID) -> dict[str, str]:
    return {
        f"{fmt.value}:{style.value if style else ''}": render_run_transcript(
            s, run, fmt, text=TranscriptText.CORRECTED, style=style
        )
        for fmt, style in LAYOUTS
    }


def _speakers(s: Session, run: uuid.UUID) -> dict[str | None, str]:
    lines = attributed_transcript(s, run, text=TranscriptText.CORRECTED)
    return {line.diarization_label: line.speaker for line in lines}


def _voices(s: Session, run: uuid.UUID) -> dict[str, str]:
    return {v.label: v.name for v in list_voices(s, run)}


def _clash(s: Session) -> uuid.UUID:
    """SPEAKER_00 is a saved speaker a person called "Voice 2", and the
    recording's own unnamed SPEAKER_01 humanizes to "Voice 2" too.

    Since #880 an unnamed auto-saved placeholder shows its own label's
    "Voice N" in a recording, so only a name somebody chose can meet an
    unnamed voice's number (``test_autosaved_voice_label.py``).
    """
    run = _seed_completed_run(s)
    _saved_voice_2(s, run)
    return run


# ---- the clash, everywhere ---------------------------------------------------


def test_the_saved_voice_reads_differently_in_every_reader(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _clash(s)
        assert _voices(s, run) == {"SPEAKER_00": SAVED, "SPEAKER_01": "Voice 2"}
        assert _speakers(s, run) == {"SPEAKER_00": SAVED, "SPEAKER_01": "Voice 2"}
        exports = _exports(s, run)
        for layout, body in exports.items():
            assert SAVED in body, layout
            # The unnamed voice still prints its plain "Voice 2" on its own line.
            assert re.search(r"Voice 2(?! \()", body), layout
        assert exports["txt:"] == (
            f"[     0.00      1.00] {SAVED}: hello\n[     1.00      2.00] Voice 2: hi\n"
        )
        segments = json.loads(exports["json:"])
        assert [seg["speaker"] for seg in segments] == [SAVED, "Voice 2"]
        turns = attributed_turns(s, run, text=TranscriptText.CORRECTED)
        assert [t.speaker for t in turns] == [SAVED, "Voice 2"]
        source = load_source(s, run)
        assert [seg.speaker for seg in source.segments] == [SAVED, "Voice 2"]
        timeline = build_speaker_timeline(s, run)
        assert timeline is not None
        assert {lane["label"]: lane["display_name"] for lane in timeline["lanes"]} == {
            "SPEAKER_00": SAVED,
            "SPEAKER_01": "Voice 2",
        }


def test_the_cli_lists_the_qualified_name(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run = _clash(s)
    assert main(["speakers", "name", str(run), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [(r["label"], r["name"]) for r in rows] == [
        ("SPEAKER_00", SAVED),
        ("SPEAKER_01", "Voice 2"),
    ]


def test_typing_the_qualified_name_selects_the_saved_voice(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI matches what it prints: "Voice 2 (saved voice)" is SPEAKER_00,
    in any letter case."""
    with session_factory() as s:
        run = _clash(s)
        s.add(Speaker(display_name="Priya"))
        s.commit()
    assert main(["speakers", "name", str(run), "voice 2 (SAVED VOICE)", "Priya"]) == 0
    assert "SPEAKER_00" in capsys.readouterr().out
    with session_factory() as s:
        assert _voices(s, run) == {"SPEAKER_00": "Priya", "SPEAKER_01": "Voice 2"}


def test_typing_the_plain_name_in_a_clash_is_refused(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    """Both voices read "Voice 2" before the qualifier, so plain "Voice 2"
    still names neither (#868). The refusal shows both as listed and says how
    to pick one."""
    with session_factory() as s:
        run = _clash(s)
        s.add(Speaker(display_name="Sam"))
        s.commit()
        before = snapshot(s)
    for typed in ("Voice 2", "voice 2"):
        assert main(["speakers", "name", str(run), typed, "Sam"]) == 2
        out = capsys.readouterr().out
        assert "ambiguous" in out
        assert f'SPEAKER_00 "{SAVED}"' in out and 'SPEAKER_01 "Voice 2"' in out
        assert f'type its label, or its name exactly as listed, such as "{SAVED}"' in out
    with session_factory() as s:
        assert snapshot(s) == before


def test_an_unknown_voice_lists_the_shown_names(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run = _clash(s)
    assert main(["speakers", "name", str(run), "Nobody", "Sam"]) == 2
    assert f'SPEAKER_00 "{SAVED}", SPEAKER_01 "Voice 2"' in capsys.readouterr().out


@pytest.mark.parametrize("typed", ["Priya (saved voice)", "Voice 7 (saved voice)"])
def test_qualified_text_that_names_no_voice_is_refused(
    session_factory: sessionmaker[Session],
    capsys: pytest.CaptureFixture[str],
    typed: str,
) -> None:
    with session_factory() as s:
        run = _clash(s)
        before = snapshot(s)
    assert main(["speakers", "name", str(run), "SPEAKER_01", typed, "--everywhere"]) == 2
    assert "which Voxint adds on screen to tell two voices" in capsys.readouterr().out
    with session_factory() as s:
        assert snapshot(s) == before


@pytest.mark.parametrize("typed", [SAVED, "voice 2 (Saved Voice)"])
def test_the_unnamed_voice_joins_the_saved_one_by_its_shown_name(
    session_factory: sessionmaker[Session], typed: str
) -> None:
    """Typed as listed, the qualified name means the saved voice, so the
    unnamed "Voice 2" joins it; the qualifier is never stored."""
    with session_factory() as s:
        run = _clash(s)
    assert main(["speakers", "name", str(run), "SPEAKER_01", typed]) == 0
    with session_factory() as s:
        assert _voices(s, run) == {"SPEAKER_00": "Voice 2", "SPEAKER_01": "Voice 2"}
        assert s.scalar(select(func.count()).select_from(Speaker)) == 1
        assert not s.scalars(select(Speaker.display_name).where(
            Speaker.display_name.ilike("%(saved voice)%"))).all()


def test_the_saved_voice_keeps_its_name_when_typed_as_shown(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _clash(s)
        before = snapshot(s)
    assert main(["speakers", "name", str(run), "SPEAKER_00", SAVED]) == 0
    with session_factory() as s:
        assert snapshot(s) == before


@pytest.mark.parametrize("typed", [SAVED, "voice 2 (saved voice)", "VOICE 2 (SAVED VOICE)"])
def test_a_qualified_name_two_saved_voices_share_is_refused(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str], typed: str
) -> None:
    """Saved "Voice 2", unnamed "Voice 2" and a person "voice 2": both roster
    voices are marked, so the qualified name, in any case, says which to join
    only by letter case. Refused, naming both, with nothing written."""
    with session_factory() as s:
        run = _three_voice_run(s)
        _saved_voice_2(s, run)
        person = Speaker(display_name="voice 2")
        s.add(person)
        s.flush()
        rule(s, run, person, Decision.ASSIGN, label="SPEAKER_02")
        s.commit()
        assert _voices(s, run) == {
            "SPEAKER_00": SAVED,
            "SPEAKER_01": "Voice 2",
            "SPEAKER_02": "voice 2 (saved voice)",
        }
        before = snapshot(s)
    assert main(["speakers", "name", str(run), "SPEAKER_01", typed]) == 2
    out = capsys.readouterr().out
    assert "SPEAKER_00, SPEAKER_02" in out and "more than one saved voice" in out
    with session_factory() as s:
        assert snapshot(s) == before


def test_typing_a_voices_own_qualified_name_changes_nothing(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    """The same three voices: naming SPEAKER_00 the qualified name it is listed
    under means itself, so it is a no-op, not the "which to join" refusal
    (#846 review)."""
    with session_factory() as s:
        run = _three_voice_run(s)
        _saved_voice_2(s, run)
        person = Speaker(display_name="voice 2")
        s.add(person)
        s.flush()
        rule(s, run, person, Decision.ASSIGN, label="SPEAKER_02")
        s.commit()
        before = snapshot(s)
    assert main(["speakers", "name", str(run), "SPEAKER_00", SAVED]) == 0
    out = capsys.readouterr().out
    assert "more than one saved voice" not in out
    with session_factory() as s:
        assert snapshot(s) == before


def _case_clash(s: Session) -> tuple[uuid.UUID, Speaker]:
    """SPEAKER_00 the auto-saved "Voice 9", SPEAKER_01 a person "voice 9",
    SPEAKER_02 unnamed ("Voice 3")."""
    run = _three_voice_run(s)
    _run_a, placeholder_id, _ = placeholder_in(s, name="Voice 9", linked_runs=0)
    saved = s.get(Speaker, placeholder_id)
    assert saved is not None
    rule(s, run, saved, Decision.AUTO_ENROLL, label="SPEAKER_00", evidence="linked")
    person = Speaker(display_name="voice 9")
    s.add(person)
    s.flush()
    rule(s, run, person, Decision.ASSIGN, label="SPEAKER_01")
    s.commit()
    return run, saved


def test_a_letter_case_namesake_is_still_refused(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    """"Voice 9" matches the person "voice 9" in all but letter case, as #868
    refused. The auto-saved "Voice 9" shows its own label here (#880), so it
    is not the voice that reads alike."""
    with session_factory() as s:
        run, _saved = _case_clash(s)
        assert _voices(s, run) == {
            "SPEAKER_00": "Voice 1",
            "SPEAKER_01": "voice 9",
            "SPEAKER_02": "Voice 3",
        }
        before = snapshot(s)
    assert main(["speakers", "name", str(run), "SPEAKER_02", "Voice 9"]) == 2
    assert (
        'SPEAKER_01 shows "voice 9"; to name this voice the same person, '
        "type the name exactly as shown"
    ) in capsys.readouterr().out
    with session_factory() as s:
        assert snapshot(s) == before


def test_no_voice_is_listed_with_the_qualifier_once_the_saved_one_shows_its_label(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    """Before #880 the auto-saved voice listed as "Voice 9 (saved voice)" and
    typing that joined it. It now lists as "Voice 1", so the qualified text
    names no voice and is refused, with nothing written."""
    with session_factory() as s:
        run, _saved = _case_clash(s)
        before = snapshot(s)
    assert main(["speakers", "name", str(run), "SPEAKER_02", "Voice 9 (saved voice)"]) == 2
    assert "which Voxint adds on screen to tell two voices" in capsys.readouterr().out
    with session_factory() as s:
        assert snapshot(s) == before


def test_the_qualifier_goes_when_the_clash_does(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _clash(s)
        hash_clash = source_content_hash(load_source(s, run))
        person = Speaker(display_name="Sam")
        s.add(person)
        s.flush()
        rule(s, run, person, Decision.ASSIGN, label="SPEAKER_01")
        s.commit()
        assert _speakers(s, run) == {"SPEAKER_00": "Voice 2", "SPEAKER_01": "Sam"}
        assert run_voice_names(s, run).qualifiers == {}
        assert source_content_hash(load_source(s, run)) != hash_clash


def test_a_person_named_voice_n_next_to_an_unnamed_voice(
    session_factory: sessionmaker[Session],
) -> None:
    """A person-chosen "Voice 2" is a saved roster voice too, so it is the one
    qualified; the unnamed label keeps its own number."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        person = Speaker(display_name="Voice 2")
        s.add(person)
        s.flush()
        rule(s, run, person, Decision.ASSIGN)
        s.commit()
        assert _voices(s, run) == {"SPEAKER_00": SAVED, "SPEAKER_01": "Voice 2"}
        assert _speakers(s, run) == {"SPEAKER_00": SAVED, "SPEAKER_01": "Voice 2"}


def test_a_placeholder_on_a_label_never_meets_its_case_namesake(
    session_factory: sessionmaker[Session],
) -> None:
    """Stored names are unique, so two roster speakers clash only by case. An
    unnamed placeholder a label resolves to shows that label's "Voice N"
    (#880), so it never reads like the person, whichever label holds which."""
    orders = (("SPEAKER_01", "SPEAKER_00"), ("SPEAKER_00", "SPEAKER_01"))
    for person_label, placeholder_label in orders:
        with session_factory() as s:
            run = _seed_completed_run(s)
            placeholder = Speaker(display_name=f"Voice {uuid.uuid4().int % 10**12 + 100}")
            person = Speaker(display_name=placeholder.display_name.lower())
            s.add_all([placeholder, person])
            s.flush()
            rule(s, run, placeholder, Decision.AUTO_ENROLL, label=placeholder_label)
            rule(s, run, person, Decision.ASSIGN, label=person_label)
            s.commit()
            own = "Voice 1" if placeholder_label == "SPEAKER_00" else "Voice 2"
            assert _voices(s, run) == {placeholder_label: own, person_label: person.display_name}
            assert run_voice_names(s, run).qualifiers == {}


def test_a_placeholder_only_a_line_names_is_qualified_against_its_case_namesake(
    session_factory: sessionmaker[Session],
) -> None:
    """A placeholder that only a per-line override names has no label here, so
    it keeps its stored name; next to a person whose name differs only in
    case, the placeholder is the one marked."""
    with session_factory() as s:
        _run_a, placeholder_id, _ = placeholder_in(s, name="Voice 4321", linked_runs=0)
        run = _seed_completed_run(s)
        person = Speaker(display_name="voice 4321")
        s.add(person)
        s.flush()
        rule(s, run, person, Decision.ASSIGN, label="SPEAKER_01")
        line_one = (
            s.query(TranscriptSegment)
            .filter_by(pipeline_run_id=run, diarization_label="SPEAKER_00")
            .one()
        )
        record_decision(
            s,
            pipeline_run_id=run,
            diarization_label="SPEAKER_00",
            decision=Decision.ASSIGN,
            operator="seed",
            idempotency_key=str(uuid.uuid4()),
            speaker_id=placeholder_id,
            transcript_segment_id=line_one.id,
        )
        s.commit()
        assert _speakers(s, run) == {
            "SPEAKER_00": f"Voice 4321 ({SAVED_VOICE_QUALIFIER})",
            "SPEAKER_01": "voice 4321",
        }


def test_two_people_whose_names_differ_only_in_case_are_left_alone(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _seed_completed_run(s)
        upper, lower = Speaker(display_name="Priya"), Speaker(display_name="priya")
        s.add_all([upper, lower])
        s.flush()
        rule(s, run, upper, Decision.ASSIGN)
        rule(s, run, lower, Decision.ASSIGN, label="SPEAKER_01")
        s.commit()
        assert _voices(s, run) == {"SPEAKER_00": "Priya", "SPEAKER_01": "priya"}


@pytest.mark.parametrize(
    ("ruling", "shown"),
    [(Decision.EXCLUDE, "Voice 2 (not a person)"), (Decision.UNKNOWN, "Voice 2 (can't tell)")],
)
def test_excluded_and_unknown_voices_are_not_clashes(
    session_factory: sessionmaker[Session], ruling: Decision, shown: str
) -> None:
    with session_factory() as s:
        run = _clash(s)
        record_decision(
            s,
            pipeline_run_id=run,
            diarization_label="SPEAKER_01",
            decision=ruling,
            operator="seed",
            idempotency_key=str(uuid.uuid4()),
        )
        s.commit()
        assert _speakers(s, run) == {"SPEAKER_00": "Voice 2", "SPEAKER_01": shown}


def test_one_speaker_on_two_labels_is_one_voice(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _seed_completed_run(s)
        person = Speaker(display_name="Priya")
        s.add(person)
        s.flush()
        rule(s, run, person, Decision.ASSIGN)
        rule(s, run, person, Decision.ASSIGN, label="SPEAKER_01")
        s.commit()
        assert _speakers(s, run) == {"SPEAKER_00": "Priya", "SPEAKER_01": "Priya"}


def test_a_per_line_override_to_a_clashing_speaker_is_qualified(
    session_factory: sessionmaker[Session],
) -> None:
    """A line given to another recording's "Voice 2" next to this recording's
    unnamed "Voice 2" reads "(saved voice)", in the transcript and exports."""
    with session_factory() as s:
        _run_a, placeholder_id, _ = placeholder_in(s, name="Voice 2", linked_runs=0)
        run = _seed_completed_run(s)
        line_one = (
            s.query(TranscriptSegment)
            .filter_by(pipeline_run_id=run, diarization_label="SPEAKER_00")
            .one()
        )
        record_decision(
            s,
            pipeline_run_id=run,
            diarization_label="SPEAKER_00",
            decision=Decision.ASSIGN,
            operator="seed",
            idempotency_key=str(uuid.uuid4()),
            speaker_id=placeholder_id,
            transcript_segment_id=line_one.id,
        )
        s.commit()
        lines = attributed_transcript(s, run, text=TranscriptText.CORRECTED)
        assert [line.speaker for line in lines] == [SAVED, "Voice 2"]
        assert render_run_transcript(
            s, run, TranscriptFormat.TXT, text=TranscriptText.CORRECTED
        ) == f"[     0.00      1.00] {SAVED}: hello\n[     1.00      2.00] Voice 2: hi\n"
        # The cards name the same voices: SPEAKER_00 itself is unnamed "Voice 1".
        assert _voices(s, run) == {"SPEAKER_00": "Voice 1", "SPEAKER_01": "Voice 2"}


# ---- voices the rule must see, and ones it must not ---------------------------


def _saved_voice_2(
    s: Session, run: uuid.UUID, label: str = "SPEAKER_00", name: str = "Voice 2"
) -> Speaker:
    """A saved speaker a person called "Voice 2", given to ``label``: not an
    auto-saved placeholder, so it keeps its name in every recording (#880)."""
    speaker = Speaker(display_name=name)
    s.add(speaker)
    s.flush()
    rule(s, run, speaker, Decision.ASSIGN, label=label)
    s.commit()
    return speaker


def test_a_label_with_no_resolver_state_is_an_unnamed_voice(
    session_factory: sessionmaker[Session],
) -> None:
    """SPEAKER_01 has lines but no diarization turn, so no resolver state; it
    still prints "Voice 2" from its label, so the saved "Voice 2" is marked."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        s.query(DiarizationTurn).filter_by(pipeline_run_id=run, label="SPEAKER_01").delete()
        s.commit()
        _saved_voice_2(s, run)
        assert _speakers(s, run) == {"SPEAKER_00": SAVED, "SPEAKER_01": "Voice 2"}
        assert [seg.speaker for seg in load_source(s, run).segments] == [SAVED, "Voice 2"]
        assert _voices(s, run) == {"SPEAKER_00": SAVED}


def _three_voice_run(s: Session) -> uuid.UUID:
    """SPEAKER_00 "hello", SPEAKER_01 "hi", SPEAKER_02 "hey"."""
    run = _seed_completed_run(s)
    s.add(
        TranscriptSegment(
            pipeline_run_id=run, segment_index=2, start_seconds=2.0, end_seconds=3.0,
            raw_text="hey", diarization_label="SPEAKER_02",
        )
    )
    s.add(
        DiarizationTurn(
            pipeline_run_id=run, turn_index=2, start_seconds=2.0, end_seconds=3.0,
            label="SPEAKER_02", skip_reason="too_short",
        )
    )
    s.commit()
    return run


def _literal_person(s: Session, run: uuid.UUID, label: str) -> Speaker:
    """A person stored before 0.54 with the qualifier as part of the name. New
    names cannot end that way any more; old ones stay as stored."""
    person = Speaker(display_name=SAVED)
    s.add(person)
    s.flush()
    rule(s, run, person, Decision.ASSIGN, label=label)
    s.commit()
    return person


def test_a_stored_name_that_looks_qualified_never_collides(
    session_factory: sessionmaker[Session],
) -> None:
    """Unnamed "Voice 2", saved "Voice 2" and a person literally called "Voice 2
    (saved voice)": the person reads as its own name's saved form, so the three
    still read differently and the saved voice keeps the plain qualifier."""
    with session_factory() as s:
        run = _three_voice_run(s)
        _saved_voice_2(s, run, label="SPEAKER_00")
        _literal_person(s, run, "SPEAKER_02")
        shown = _speakers(s, run)
        assert shown == {
            "SPEAKER_00": SAVED,
            "SPEAKER_01": "Voice 2",
            "SPEAKER_02": f"{SAVED} ({SAVED_VOICE_QUALIFIER})",
        }
        assert len({name.casefold() for name in shown.values()}) == 3


def test_a_literal_name_next_to_only_the_saved_voice_is_marked_too(
    session_factory: sessionmaker[Session],
) -> None:
    """No unnamed "Voice 2" here: the saved voice and the person still read
    alike once the person's qualifier-looking tail is set aside, so the
    person's name is marked and can never read as the other's qualified
    form."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        _saved_voice_2(s, run)
        _literal_person(s, run, "SPEAKER_01")
        assert _speakers(s, run) == {
            "SPEAKER_00": "Voice 2",
            "SPEAKER_01": f"{SAVED} ({SAVED_VOICE_QUALIFIER})",
        }


def test_a_literal_name_next_to_the_unnamed_voice_it_mimics_is_marked(
    session_factory: sessionmaker[Session],
) -> None:
    """Shown plain, the person would read as the unnamed "Voice 2"'s saved form."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        _literal_person(s, run, "SPEAKER_00")
        assert _speakers(s, run) == {
            "SPEAKER_00": f"{SAVED} ({SAVED_VOICE_QUALIFIER})",
            "SPEAKER_01": "Voice 2",
        }


def test_a_literal_name_with_no_namesake_shows_as_stored(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _seed_completed_run(s)
        person = Speaker(display_name="Ana (saved voice)")
        s.add(person)
        s.flush()
        rule(s, run, person, Decision.ASSIGN)
        s.commit()
        assert _speakers(s, run) == {"SPEAKER_00": "Ana (saved voice)", "SPEAKER_01": "Voice 2"}


def _split_words_run(s: Session, *, split: bool) -> tuple[uuid.UUID, TranscriptSegment]:
    """SPEAKER_00's line has two words, optionally split between them, and a
    word-range override gives the second word to a person called "Voice 2",
    which is also what the unnamed SPEAKER_01 reads."""
    run = _seed_completed_run(s)
    line = s.query(TranscriptSegment).filter_by(pipeline_run_id=run, segment_index=0).one()
    line.raw_text = "hello there"
    line.words = [
        {"word": "hello", "start": 0.0, "end": 0.5},
        {"word": " there", "start": 0.5, "end": 1.0},
    ]
    s.flush()
    if split:
        record_split(s, parent=line, word_index=1, operator="seed")
    person = Speaker(display_name="Voice 2")
    s.add(person)
    s.flush()
    record_decision(
        s,
        pipeline_run_id=run,
        diarization_label="SPEAKER_00",
        decision=Decision.ASSIGN,
        operator="seed",
        idempotency_key=str(uuid.uuid4()),
        speaker_id=person.id,
        transcript_segment_id=line.id,
        start_word_index=1,
        end_word_index=2,
    )
    s.commit()
    return run, line


def test_a_stale_word_range_override_is_not_a_voice(
    session_factory: sessionmaker[Session],
) -> None:
    """The override's range matches no current piece of the line, so nobody
    sees the person "Voice 2" and nothing needs a qualifier, in the walk and
    in the readers that do not walk."""
    with session_factory() as s:
        run, _line = _split_words_run(s, split=False)
        lines = attributed_transcript(s, run, text=TranscriptText.CORRECTED)
        assert [line.speaker for line in lines] == ["Voice 1", "Voice 2"]
        assert run_voice_names(s, run).qualifiers == {}
        assert _voices(s, run) == {"SPEAKER_00": "Voice 1", "SPEAKER_01": "Voice 2"}


def test_a_current_word_range_override_is_a_voice(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _line = _split_words_run(s, split=True)
        lines = attributed_transcript(s, run, text=TranscriptText.CORRECTED)
        assert [line.speaker for line in lines] == ["Voice 1", SAVED, "Voice 2"]
        assert _voices(s, run) == {"SPEAKER_00": "Voice 1", "SPEAKER_01": "Voice 2"}


def test_a_merged_speaker_counts_as_its_survivor(
    session_factory: sessionmaker[Session],
) -> None:
    """A line overridden to a speaker since merged into the saved "Voice 2" is
    that voice: it reads the survivor's qualified name, never the old one.
    SPEAKER_01's card still shows the unnamed "Voice 2", so the mark stays."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        saved = _saved_voice_2(s, run)
        alias = Speaker(display_name="Old Name")
        s.add(alias)
        s.flush()
        line_two = (
            s.query(TranscriptSegment)
            .filter_by(pipeline_run_id=run, diarization_label="SPEAKER_01")
            .one()
        )
        record_decision(
            s,
            pipeline_run_id=run,
            diarization_label="SPEAKER_01",
            decision=Decision.ASSIGN,
            operator="seed",
            idempotency_key=str(uuid.uuid4()),
            speaker_id=alias.id,
            transcript_segment_id=line_two.id,
        )
        alias.merged_into_id = saved.id
        alias.merged_at = datetime.now(UTC)
        s.commit()
        lines = attributed_transcript(s, run, text=TranscriptText.CORRECTED)
        assert [line.speaker for line in lines] == [SAVED, SAVED]
        assert run_voice_names(s, run).qualifiers == {saved.id: SAVED_VOICE_QUALIFIER}
        assert _voices(s, run) == {"SPEAKER_00": SAVED, "SPEAKER_01": "Voice 2"}


# ---- the console and API JSON -------------------------------------------------


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        csrf_secret=_CSRF_KEY,
        voxint_api_key=API_KEY,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _media(session_factory: sessionmaker[Session], run: uuid.UUID) -> uuid.UUID:
    with session_factory() as s:
        row = s.get(PipelineRun, run)
        assert row is not None
        return row.media_item_id


def test_the_label_json_and_island_props_carry_the_qualified_name(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    with session_factory() as s:
        run = _clash(s)
    labels = client.get(f"/review/{run}/labels").json()
    shown = {
        state["label"]: (state["displayName"], state["displayQualifier"])
        for state in labels["labels"]
    }
    assert shown == {"SPEAKER_00": (SAVED, SAVED_VOICE_QUALIFIER), "SPEAKER_01": ("Voice 2", None)}
    assert [seg["speaker"] for seg in labels["segments"]] == [SAVED, "Voice 2"]

    html = client.get(f"/media/{_media(session_factory, run)}/editor").text
    anchor = html.find('data-island="media-editor"')
    start = html.find("data-props='", anchor) + len("data-props='")
    props = json.loads(html[start : html.find("'", start)])
    assert {st["label"]: st["displayName"] for st in props["labelStates"]} == {
        "SPEAKER_00": SAVED,
        "SPEAKER_01": "Voice 2",
    }
    assert [seg["speaker"] for seg in props["segments"]] == [SAVED, "Voice 2"]


def test_island_lines_carry_the_override_speaker_id(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    """The editor maps a per-line override to its speaker by id, never by the
    name the line shows (which can carry the qualifier)."""
    with session_factory() as s:
        _run_a, placeholder_id, _ = placeholder_in(s, name="Voice 2", linked_runs=0)
        run = _seed_completed_run(s)
        line_one = (
            s.query(TranscriptSegment)
            .filter_by(pipeline_run_id=run, diarization_label="SPEAKER_00")
            .one()
        )
        record_decision(
            s,
            pipeline_run_id=run,
            diarization_label="SPEAKER_00",
            decision=Decision.ASSIGN,
            operator="seed",
            idempotency_key=str(uuid.uuid4()),
            speaker_id=placeholder_id,
            transcript_segment_id=line_one.id,
        )
        s.commit()
    segments = client.get(f"/review/{run}/labels").json()["segments"]
    assert [(seg["speaker"], seg["segmentSpeakerId"]) for seg in segments] == [
        (SAVED, str(placeholder_id)),
        ("Voice 2", None),
    ]


def test_the_public_api_exports_the_qualified_name(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    with session_factory() as s:
        run = _clash(s)
    response = client.get(
        f"/api/v1/runs/{run}/transcript",
        params={"format": "json"},
        auth=None,
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert response.status_code == 200
    assert [seg["speaker"] for seg in response.json()] == [SAVED, "Voice 2"]
    console = client.get(f"/review/{run}/export.json")
    assert console.content == response.content


# ---- no clash: byte-identical to before #846 ----------------------------------

# Digests of every export layout and of the run-asset source hash for the
# fixture below, recorded on github/main before this change (338e1c72). A
# recording with no clash must render exactly as it did. #872's caption rule
# moved the .srt and .vtt speaker name onto the caption's first row
# ("Priya Raman: Good morning, everyone."); the digest was re-recorded for
# that alone, after checking every other layout is byte-identical to main.
# #880 shows an unnamed auto-saved voice by its own label's "Voice N": both
# values were re-recorded after diffing every layout against main, where the
# only change is the placeholder's lines reading "Voice 2" (SPEAKER_01), not
# its speakers-list name "Voice 9".
MAIN_EXPORT_DIGEST = "424dcc428fbd61b09b230462ecbb34774e8398de587dfa437638aea5a6ab5706"
MAIN_ASSET_HASH = "5b03e13adf988858ae9c7126d15047e576eb064431e74817d410919ae45353f6"
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _no_clash_run(s: Session) -> uuid.UUID:
    """Four lines: a person, an auto-saved placeholder, an unnamed voice, and a
    per-line override to another person, none of them reading alike."""
    media = MediaItem(source_path="incoming/characterization.wav")
    s.add(media)
    s.flush()
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    s.add(run)
    s.flush()
    lines = [
        ("SPEAKER_00", "Good morning, everyone."),
        ("SPEAKER_01", "Thanks for having me."),
        ("SPEAKER_02", "Let us begin."),
        ("SPEAKER_00", "First item on the list."),
    ]
    segments = []
    for index, (label, words) in enumerate(lines):
        seg = TranscriptSegment(
            pipeline_run_id=run.id,
            segment_index=index,
            start_seconds=float(index * 2),
            end_seconds=float(index * 2) + 1.5,
            raw_text=words,
            diarization_label=label,
        )
        s.add(seg)
        segments.append(seg)
        s.add(
            DiarizationTurn(
                pipeline_run_id=run.id,
                turn_index=index,
                start_seconds=float(index * 2),
                end_seconds=float(index * 2) + 1.5,
                label=label,
                skip_reason="too_short",
            )
        )
    s.flush()
    priya, placeholder, sam = (
        Speaker(display_name="Priya Raman"),
        Speaker(display_name="Voice 9"),
        Speaker(display_name="Sam Lee"),
    )
    s.add_all([priya, placeholder, sam])
    s.flush()
    rule(s, run.id, priya, Decision.ASSIGN)
    rule(s, run.id, placeholder, Decision.AUTO_ENROLL, label="SPEAKER_01")
    record_decision(
        s,
        pipeline_run_id=run.id,
        diarization_label="SPEAKER_00",
        decision=Decision.ASSIGN,
        operator="seed",
        idempotency_key=str(uuid.uuid4()),
        speaker_id=sam.id,
        transcript_segment_id=segments[3].id,
    )
    s.commit()
    return run.id


def test_a_recording_without_a_clash_renders_exactly_as_before(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _no_clash_run(s)
        exports = _exports(s, run)
        lines = attributed_transcript(s, run, text=TranscriptText.CORRECTED)
        assert [line.speaker for line in lines] == [
            "Priya Raman", "Voice 2", "Voice 3", "Sam Lee",
        ]
        blob = "\n\x00".join(f"{k}\n{_UUID.sub('<id>', v)}" for k, v in sorted(exports.items()))
        digest = hashlib.sha256(blob.encode()).hexdigest()
        source = dataclasses.replace(
            load_source(s, run), pipeline_run_id=uuid.UUID(int=846)
        )
        asset_hash = source_content_hash(source)
        # On a mismatch the message carries every layout, so the changed one
        # can be read rather than only seen to differ.
        dump = "\n".join(f"--- {k}\n{_UUID.sub('<id>', v)}" for k, v in sorted(exports.items()))
        assert (digest, asset_hash) == (MAIN_EXPORT_DIGEST, MAIN_ASSET_HASH), (
            f"export digest {digest}, asset hash {asset_hash}; source speakers "
            f"{[seg.speaker for seg in source.segments]}\n{dump}"
        )
