"""An unnamed auto-saved voice shows the recording's own "Voice N" (#880).

Auto-enrollment numbers its placeholders across every recording, so from the
second recording on, a voice from this recording's ``SPEAKER_01`` ("Voice 2")
can be saved as "Voice 1" in the speakers list. In the recording it shows
"Voice 2" everywhere: its card, its lines, the merge list, the merge prompt
and every export. The card adds the speakers-list name as ``savedAsName``,
the download note counts it as unnamed, and nothing stored changes. Once a
person names it, the name shows as before.
"""

import json
import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_export_menu_polish import _client, _editor, _menu
from tests.integration.test_shared_naming import (
    _seed_completed_run,
    confirmed,
    name,
    placeholder_in,
)
from tests.integration.test_speakers_name_cli import cli_db, rule, snapshot  # noqa: F401
from tests.integration.test_voice_name_clash import (
    _exports,
    _media,
    _speakers,
    _three_voice_run,
    _voices,
    client,  # noqa: F401
)
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.naming import RESERVED_NAME_TEXT, plan_naming
from voxint.adjudication.resolver import label_states
from voxint.adjudication.transcript import TranscriptText
from voxint.adjudication.turns import attributed_turns
from voxint.adjudication.voice_names import run_voice_names
from voxint.api.routers.adjudication_api import _name_undo_payload
from voxint.api.speaker_timeline import build_speaker_timeline
from voxint.cli import main
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    PipelineRun,
    Speaker,
    TranscriptSegment,
)
from voxint.enrichment.run_assets import load_source

pytestmark = pytest.mark.usefixtures("cli_db")


def _ada_and_saved(s: Session, run: uuid.UUID) -> Speaker:
    """SPEAKER_00 is the person "Ada Roster"; auto-enrollment saved this
    recording's SPEAKER_01 as "Voice 1", as it does once an earlier recording
    used the lower numbers."""
    ada = Speaker(display_name="Ada Roster")
    saved = Speaker(display_name="Voice 1")
    s.add_all([ada, saved])
    s.flush()
    rule(s, run, ada, Decision.ASSIGN)
    rule(s, run, saved, Decision.AUTO_ENROLL, label="SPEAKER_01")
    s.commit()
    return saved


def test_an_auto_saved_voice_shows_its_own_label_in_every_reader(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _seed_completed_run(s)
        saved = _ada_and_saved(s, run)
        expected = {"SPEAKER_00": "Ada Roster", "SPEAKER_01": "Voice 2"}
        assert _voices(s, run) == expected
        assert _speakers(s, run) == expected
        for layout, body in _exports(s, run).items():
            assert "Voice 2" in body, layout
            assert "Voice 1" not in body, layout
        turns = attributed_turns(s, run, text=TranscriptText.CORRECTED)
        assert [t.speaker for t in turns] == ["Ada Roster", "Voice 2"]
        assert [seg.speaker for seg in load_source(s, run).segments] == ["Ada Roster", "Voice 2"]
        timeline = build_speaker_timeline(s, run)
        assert timeline is not None
        assert {lane["label"]: lane["display_name"] for lane in timeline["lanes"]} == expected
        names = run_voice_names(s, run)
        assert names.qualifiers == {}
        assert {st.label: names.saved_as(st) for st in label_states(s, run)} == {
            "SPEAKER_00": None,
            "SPEAKER_01": "Voice 1",
        }
        # A display change only: the speakers list keeps the stored name.
        s.refresh(saved)
        assert saved.display_name == "Voice 1"


def test_a_voice_given_to_the_saved_voice_shares_its_name(
    session_factory: sessionmaker[Session],
) -> None:
    """Two labels resolving to one placeholder are one voice: both read as the
    label auto-enrollment ruled on, never as three different "Voice 1"s."""
    with session_factory() as s:
        run = _three_voice_run(s)
        saved = _ada_and_saved(s, run)
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_02")
        s.commit()
        assert _voices(s, run) == {
            "SPEAKER_00": "Ada Roster",
            "SPEAKER_01": "Voice 2",
            "SPEAKER_02": "Voice 2",
        }
        assert _speakers(s, run) == _voices(s, run)


def test_a_human_ruling_alone_shows_the_lowest_label(
    session_factory: sessionmaker[Session],
) -> None:
    """With no auto-enrollment ruling here, the voice reads as the
    lowest-numbered label given to it."""
    with session_factory() as s:
        _run_a, placeholder_id, _ = placeholder_in(s, name="Voice 1", linked_runs=0)
        run = _three_voice_run(s)
        saved = s.get(Speaker, placeholder_id)
        assert saved is not None
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_02")
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_01")
        s.commit()
        assert _voices(s, run) == {
            "SPEAKER_00": "Voice 1",
            "SPEAKER_01": "Voice 2",
            "SPEAKER_02": "Voice 2",
        }


def test_another_recordings_saved_voice_shows_this_recordings_label(
    session_factory: sessionmaker[Session],
) -> None:
    """Run A saved "Voice 1" from its SPEAKER_00; run B's SPEAKER_01 matched
    it. In run B it reads "Voice 2", and run B's unnamed SPEAKER_00 keeps
    "Voice 1" with no qualifier: one "Voice 1" in the recording."""
    with session_factory() as s:
        run_a, placeholder_id, _ = placeholder_in(s, name="Voice 1", linked_runs=0)
        run_b = _seed_completed_run(s)
        saved = s.get(Speaker, placeholder_id)
        assert saved is not None
        rule(s, run_b, saved, Decision.AUTO_ENROLL, label="SPEAKER_01", evidence="linked")
        s.commit()
        assert _voices(s, run_b) == {"SPEAKER_00": "Voice 1", "SPEAKER_01": "Voice 2"}
        assert run_voice_names(s, run_b).qualifiers == {}
        assert _voices(s, run_a) == {"SPEAKER_00": "Voice 1", "SPEAKER_01": "Voice 2"}


def test_a_named_saved_voice_shows_its_name(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, name="Voice 9", linked_runs=0)
        assert _voices(s, run) == {"SPEAKER_00": "Voice 1", "SPEAKER_01": "Voice 2"}
        confirmed(s, run, "Blair Roster")
        s.commit()
        assert _voices(s, run) == {"SPEAKER_00": "Blair Roster", "SPEAKER_01": "Voice 2"}
        names = run_voice_names(s, run)
        assert {names.saved_as(st) for st in label_states(s, run)} == {None}


def _card_shapes(
    http: TestClient, session_factory: sessionmaker[Session], run: uuid.UUID
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Both label-state payloads, by label: the labels JSON and the editor's."""
    labels = http.get(f"/review/{run}/labels").json()
    html = http.get(f"/media/{_media(session_factory, run)}/editor").text
    anchor = html.find('data-island="media-editor"')
    start = html.find("data-props='", anchor) + len("data-props='")
    props = json.loads(html[start : html.find("'", start)])
    return (
        {st["label"]: st for st in labels["labels"]},
        {st["label"]: st for st in props["labelStates"]},
    )


def test_the_card_payloads_carry_the_label_and_never_the_stored_name(
    session_factory: sessionmaker[Session], client: TestClient  # noqa: F811
) -> None:
    """One numbering system (#935): the card knows the voice is an unnamed
    saved one (``unnamedSaved``) but never carries its stored "Voice 1".
    Saved from this recording, it has no other recording to point to."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        _ada_and_saved(s, run)
    for shapes in _card_shapes(client, session_factory, run):
        shown = {
            label: (st["displayName"], st["unnamedSaved"], st["savedFrom"], st["displayQualifier"])
            for label, st in shapes.items()
        }
        assert shown == {
            "SPEAKER_00": ("Ada Roster", False, None, None),
            "SPEAKER_01": ("Voice 2", True, None, None),
        }
        assert all("savedAsName" not in st for st in shapes.values())
        # Review M7: the display-facing name is the local one; the stored
        # name is a search key only, in its own field.
        assert {
            label: (st["speakerName"], st["speakerSearchName"]) for label, st in shapes.items()
        } == {"SPEAKER_00": ("Ada Roster", None), "SPEAKER_01": ("Voice 2", "Voice 1")}
    labels = client.get(f"/review/{run}/labels").json()
    assert [seg["speaker"] for seg in labels["segments"]] == ["Ada Roster", "Voice 2"]


def test_a_voice_saved_in_another_recording_says_where(
    session_factory: sessionmaker[Session], client: TestClient  # noqa: F811
) -> None:
    """Run A saved the voice from its SPEAKER_00; run B's SPEAKER_01 matched
    it. Run B's card reads it as "Voice 2" and says it is the same voice as
    Voice 1 in run A's recording. With run A's recording in the trash, the
    card has no recording to name."""
    with session_factory() as s:
        run_a, placeholder_id, _ = placeholder_in(s, name="Voice 9", linked_runs=0)
        run_b = _seed_completed_run(s)
        saved = s.get_one(Speaker, placeholder_id)
        rule(s, run_b, saved, Decision.AUTO_ENROLL, label="SPEAKER_01", evidence="linked")
        s.commit()
        source = s.get_one(PipelineRun, run_a).media_item
        recording = source.source_path.rsplit("/", 1)[-1]
    for shapes in _card_shapes(client, session_factory, run_b):
        st = shapes["SPEAKER_01"]
        assert (st["displayName"], st["unnamedSaved"], st["savedFrom"]) == (
            "Voice 2",
            True,
            f"Voice 1 in {recording}",
        )
    with session_factory() as s:
        s.get_one(PipelineRun, run_a).media_item.trashed_at = datetime.now(UTC)
        s.commit()
    for shapes in _card_shapes(client, session_factory, run_b):
        st = shapes["SPEAKER_01"]
        assert (st["displayName"], st["unnamedSaved"], st["savedFrom"]) == ("Voice 2", True, None)


def test_the_download_note_counts_the_saved_voice_by_its_label(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _three_voice_run(s)
        _ada_and_saved(s, run)
        media = _media(session_factory, run)
    menu = _menu(_editor(_client(session_factory), media))
    assert (
        "2 voices have no name yet, so the transcript and subtitle files call them"
        " Voice 2 and Voice 3."
    ) in menu
    assert "Voice 1" not in menu


def test_the_cli_names_the_saved_voice_by_its_shown_name(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    """``speakers name`` lists and matches "Voice 2", and refuses giving
    another voice that name, since it already means the saved voice here."""
    with session_factory() as s:
        run = _three_voice_run(s)
        saved = _ada_and_saved(s, run)
        before = snapshot(s)
    assert main(["speakers", "name", str(run), "SPEAKER_02", "Voice 2"]) == 2
    # "Voice N" is kept for saved voices (#935): refused before the clash
    # check that used to answer this.
    assert RESERVED_NAME_TEXT in capsys.readouterr().out
    with session_factory() as s:
        assert snapshot(s) == before
    # Renaming an auto-saved voice asks first, naming it as listed here.
    assert main(["speakers", "name", str(run), "Voice 2", "Blair Roster"]) == 2
    assert (
        '"Voice 2" is an auto-saved voice (saved as "Voice 1" in the speakers list).'
        in capsys.readouterr().out
    )
    argv = ["speakers", "name", str(run), "Voice 2", "Blair Roster", "--everywhere"]
    assert main(argv) == 0
    with session_factory() as s:
        renamed = s.get(Speaker, saved.id)
        assert renamed is not None and renamed.display_name == "Blair Roster"
        assert _voices(s, run)["SPEAKER_01"] == "Blair Roster"


def test_the_naming_plan_says_how_the_voice_reads_here(
    session_factory: sessionmaker[Session],
) -> None:
    """The console's confirm step names the voice as the card does (#880)."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        _ada_and_saved(s, run)
        plan = plan_naming(s, run, "SPEAKER_01", "Blair Roster", existing="refuse")
        assert (plan.action, plan.old_name, plan.shown_name) == ("rename", "Voice 1", "Voice 2")
        assert plan.to_json()["shownName"] == "Voice 2"


# ---- review fixes (#880 review 1) ------------------------------------------------


def _saved_on_speaker_01(s: Session, run: uuid.UUID, stored: str = "Voice 1") -> Speaker:
    """Auto-enrollment saved this recording's SPEAKER_01 as ``stored``."""
    saved = Speaker(display_name=stored)
    s.add(saved)
    s.flush()
    rule(s, run, saved, Decision.AUTO_ENROLL, label="SPEAKER_01")
    s.commit()
    return saved


def test_typing_a_saved_name_another_voice_shows_is_refused(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    """Worker H1: SPEAKER_00 is unnamed "Voice 1" and SPEAKER_01 is saved as
    "Voice 1" in the speakers list. "Voice 1" could mean either, so the CLI
    refuses and lists both instead of naming SPEAKER_00."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        _saved_on_speaker_01(s, run)
        before = snapshot(s)
    assert main(["speakers", "name", str(run), "Voice 1", "Maria"]) == 2
    out = capsys.readouterr().out
    assert "ambiguous" in out
    assert 'SPEAKER_00 "Voice 1", SPEAKER_01 "Voice 2" (saved as "Voice 1")' in out
    with session_factory() as s:
        assert snapshot(s) == before


def test_naming_a_saved_voice_the_number_it_shows_says_where_it_comes_from(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    """Worker L5: SPEAKER_01 is given to the voice saved from SPEAKER_02, so it
    shows "Voice 3", not its own label's number. Naming it "Voice 3" is
    refused without claiming the number comes from its label."""
    with session_factory() as s:
        run = _three_voice_run(s)
        saved = Speaker(display_name="Voice 1")
        s.add(saved)
        s.flush()
        rule(s, run, saved, Decision.AUTO_ENROLL, label="SPEAKER_02")
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_01")
        s.commit()
        before = snapshot(s)
    assert main(["speakers", "name", str(run), "SPEAKER_01", "Voice 3", "--everywhere"]) == 2
    out = capsys.readouterr().out
    # "Voice N" is kept for saved voices (#935).
    assert RESERVED_NAME_TEXT in out
    assert "from its label number" not in out
    with session_factory() as s:
        assert snapshot(s) == before


def test_the_cli_list_says_where_a_voice_is_saved(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run = _seed_completed_run(s)
        _saved_on_speaker_01(s, run)
    assert main(["speakers", "name", str(run)]) == 0
    assert 'Voice 2, saved as "Voice 1"' in capsys.readouterr().out
    assert main(["speakers", "name", str(run), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [(r["label"], r["name"], r["saved_as"]) for r in rows] == [
        ("SPEAKER_00", "Voice 1", None),
        ("SPEAKER_01", "Voice 2", "Voice 1"),
    ]


def test_a_person_called_like_the_saved_voices_label_is_marked(
    session_factory: sessionmaker[Session],
) -> None:
    """Worker M4: a person someone named "Voice 2" next to the auto-saved
    voice that shows SPEAKER_01's "Voice 2". The person is marked, so the two
    never print the same name."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        person = Speaker(display_name="Voice 2")
        s.add(person)
        s.flush()
        rule(s, run, person, Decision.ASSIGN)
        _saved_on_speaker_01(s, run, stored="Voice 9")
        marked = "Voice 2 (saved voice)"
        assert _voices(s, run) == {"SPEAKER_00": marked, "SPEAKER_01": "Voice 2"}
        assert _speakers(s, run) == {"SPEAKER_00": marked, "SPEAKER_01": "Voice 2"}
        txt = _exports(s, run)["txt:"]
        assert txt == (
            f"[     0.00      1.00] {marked}: hello\n[     1.00      2.00] Voice 2: hi\n"
        )


def test_an_override_only_saved_voice_called_like_the_label_is_marked(
    session_factory: sessionmaker[Session],
) -> None:
    """Worker M4: another recording's auto-saved "Voice 2" that only a line
    override names, next to this recording's auto-saved voice shown as
    SPEAKER_01's "Voice 2". The override one keeps its stored name, marked."""
    with session_factory() as s:
        _run_a, other_id, _ = placeholder_in(s, name="Voice 2", linked_runs=0)
        run = _seed_completed_run(s)
        _saved_on_speaker_01(s, run, stored="Voice 9")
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
            speaker_id=other_id,
            transcript_segment_id=line_one.id,
        )
        s.commit()
        marked = "Voice 2 (saved voice)"
        assert _speakers(s, run) == {"SPEAKER_00": marked, "SPEAKER_01": "Voice 2"}
        txt = _exports(s, run)["txt:"]
        assert txt == (
            f"[     0.00      1.00] {marked}: hello\n[     1.00      2.00] Voice 2: hi\n"
        )
        assert _voices(s, run)["SPEAKER_01"] == "Voice 2"


def test_the_shown_label_does_not_move_with_a_later_ruling(
    session_factory: sessionmaker[Session],
) -> None:
    """Worker M5: auto-enrollment saved SPEAKER_02 ("Voice 3") and SPEAKER_01
    was given to it, so both read "Voice 3". Re-picking the voice for
    SPEAKER_02 replaces its auto-enroll ruling; it still reads "Voice 3"."""
    with session_factory() as s:
        run = _three_voice_run(s)
        saved = Speaker(display_name="Voice 1")
        s.add(saved)
        s.flush()
        rule(s, run, saved, Decision.AUTO_ENROLL, label="SPEAKER_02")
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_01")
        s.commit()
        assert _voices(s, run) == {
            "SPEAKER_00": "Voice 1", "SPEAKER_01": "Voice 3", "SPEAKER_02": "Voice 3",
        }
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_02")
        s.commit()
        assert {st.label: st.resolution.value for st in label_states(s, run)}["SPEAKER_02"] == (
            "human_assign"
        )
        expected = {"SPEAKER_00": "Voice 1", "SPEAKER_01": "Voice 3", "SPEAKER_02": "Voice 3"}
        assert _voices(s, run) == expected
        assert _speakers(s, run) == expected


def test_an_undone_auto_save_no_longer_picks_the_shown_label(
    session_factory: sessionmaker[Session],
) -> None:
    """Round-2 review: auto-enrollment saved SPEAKER_02, then a REVOKE voided
    that row (an undo, or a restart from transcription that reuses the label
    names). Both labels are later given to the voice by hand; the voided row
    no longer picks "Voice 3", so the lowest label's "Voice 2" shows."""
    with session_factory() as s:
        run = _three_voice_run(s)
        saved = Speaker(display_name="Voice 1")
        s.add(saved)
        s.flush()
        rule(s, run, saved, Decision.AUTO_ENROLL, label="SPEAKER_02")
        s.flush()
        enrolled = s.scalars(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run,
                AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
            )
        ).one()
        record_decision(
            s, pipeline_run_id=run, diarization_label="SPEAKER_02",
            decision=Decision.REVOKE, operator="seed", idempotency_key=str(uuid.uuid4()),
            voids_decision_id=enrolled.id,
        )
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_01")
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_02")
        s.commit()
        expected = {"SPEAKER_00": "Voice 1", "SPEAKER_01": "Voice 2", "SPEAKER_02": "Voice 2"}
        assert _voices(s, run) == expected
        assert _speakers(s, run) == expected


def test_a_replayed_rename_names_the_voice_as_shown(
    session_factory: sessionmaker[Session],
) -> None:
    """Round-2 review: a replay of a rename (same idempotency key) rebuilt its
    plan from the event alone and lost the shown name, so a merge replay's
    result fell back to the speakers-list name. Auto-enrollment saved
    SPEAKER_02 here and SPEAKER_01 was given to it; naming SPEAKER_01 and
    replaying it both say it showed "Voice 3"."""
    with session_factory() as s:
        run = _three_voice_run(s)
        saved = Speaker(display_name="Voice 1")
        s.add(saved)
        s.flush()
        rule(s, run, saved, Decision.AUTO_ENROLL, label="SPEAKER_02")
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_01")
        s.commit()
        plan = plan_naming(s, run, "SPEAKER_01", "Priya", existing="refuse")
        key = uuid.uuid4().hex
        first = name(s, run, "Priya", label="SPEAKER_01", expected=plan.fingerprint, nonce=key)
        s.commit()
        again = name(s, run, "Priya", label="SPEAKER_01", expected=plan.fingerprint, nonce=key)
        s.commit()
    assert (first.replay, again.replay) == (False, True)
    assert first.plan.shown_name == again.plan.shown_name == "Voice 3"


def _rename_twice(s: Session, run: uuid.UUID, label: str) -> tuple[Any, Any]:
    """Name ``label`` "Priya", then replay the same request."""
    plan = plan_naming(s, run, label, "Priya", existing="refuse")
    key = uuid.uuid4().hex
    first = name(s, run, "Priya", label=label, expected=plan.fingerprint, nonce=key)
    s.commit()
    again = name(s, run, "Priya", label=label, expected=plan.fingerprint, nonce=key)
    s.commit()
    return first, again


def test_a_replayed_rename_does_not_use_another_persons_label(
    session_factory: sessionmaker[Session],
) -> None:
    """Delta review (worker L2a, Kimi Medium): the voice was saved from
    SPEAKER_02, which was then given to Maria, and stays on SPEAKER_01 only.
    It showed "Voice 2"; the replay must not say "Voice 3", Maria's label."""
    with session_factory() as s:
        run = _three_voice_run(s)
        saved = Speaker(display_name="Voice 1")
        maria = Speaker(display_name="Maria")
        s.add_all([saved, maria])
        s.flush()
        rule(s, run, saved, Decision.AUTO_ENROLL, label="SPEAKER_02")
        s.commit()  # the later rulings get a later timestamp
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_01")
        rule(s, run, maria, Decision.ASSIGN, label="SPEAKER_02")
        s.commit()
        assert _voices(s, run)["SPEAKER_01"] == "Voice 2"
        first, again = _rename_twice(s, run, "SPEAKER_01")
    assert again.replay is True
    assert first.plan.shown_name == again.plan.shown_name == "Voice 2"


def test_a_replayed_rename_of_a_linked_voice_keeps_the_lowest_label(
    session_factory: sessionmaker[Session],
) -> None:
    """Delta review (worker L2b): a voice saved in another recording as "Voice 9" was given
    to SPEAKER_00 and SPEAKER_02 here, then renamed from SPEAKER_02. It showed
    "Voice 1" (the lowest label); the replay says so too, not "Voice 3"."""
    with session_factory() as s:
        elsewhere = _seed_completed_run(s)
        run = _three_voice_run(s)
        saved = Speaker(display_name="Voice 9")
        s.add(saved)
        s.flush()
        rule(s, elsewhere, saved, Decision.AUTO_ENROLL)
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_00")
        rule(s, run, saved, Decision.ASSIGN, label="SPEAKER_02")
        s.commit()
        first, again = _rename_twice(s, run, "SPEAKER_02")
    assert again.replay is True
    assert first.plan.shown_name == again.plan.shown_name == "Voice 1"


def test_the_rename_undo_names_the_voice_as_shown(
    session_factory: sessionmaker[Session],
) -> None:
    """Worker M3: the toast after naming says "Renamed Voice 2 to …", the
    name the card showed, with the stored name alongside."""
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, name="Voice 9", linked_runs=0)
        outcome = confirmed(s, run, "Priya")
        s.commit()
    payload = _name_undo_payload(outcome)
    assert payload is not None
    assert (payload["oldName"], payload["shownName"]) == ("Voice 9", "Voice 1")


def test_the_naming_plan_says_where_another_recordings_voice_was_saved(
    session_factory: sessionmaker[Session],
) -> None:
    """The confirm names the voice as this recording shows it and, for a
    voice saved in another recording, where (#935): never its stored name."""
    with session_factory() as s:
        run_a, placeholder_id, _ = placeholder_in(s, name="Voice 9", linked_runs=0)
        run_b = _seed_completed_run(s)
        saved = s.get_one(Speaker, placeholder_id)
        rule(s, run_b, saved, Decision.AUTO_ENROLL, label="SPEAKER_01", evidence="linked")
        s.commit()
        recording = s.get_one(PipelineRun, run_a).media_item.source_path.rsplit("/", 1)[-1]
        there = plan_naming(s, run_b, "SPEAKER_01", "Priya", existing="refuse").to_json()
        assert (there["shownName"], there["savedFrom"]) == ("Voice 2", f"Voice 1 in {recording}")
        here = plan_naming(s, run_a, "SPEAKER_00", "Priya", existing="refuse").to_json()
        assert (here["shownName"], here["savedFrom"]) == ("Voice 1", None)


def test_the_confirm_never_names_or_links_a_recording_in_the_trash(
    session_factory: sessionmaker[Session],
) -> None:
    """High review 1: a recording the voice reaches that is in the trash is
    counted, and still affected by the naming and its undo, but its file name
    and link are never shown."""
    with session_factory() as s:
        run_a, placeholder_id, (run_c,) = placeholder_in(s, name="Voice 9", linked_runs=1)
        run_b = _seed_completed_run(s)
        saved = s.get_one(Speaker, placeholder_id)
        rule(s, run_b, saved, Decision.AUTO_ENROLL, label="SPEAKER_01", evidence="linked")
        trashed = s.get_one(PipelineRun, run_c).media_item
        trashed.trashed_at = datetime.now(UTC)
        hidden_name = trashed.source_path.rsplit("/", 1)[-1]
        shown_name = s.get_one(PipelineRun, run_a).media_item.source_path.rsplit("/", 1)[-1]
        s.commit()
        plan = plan_naming(s, run_b, "SPEAKER_01", "Priya", existing="refuse")
        assert {o.run_id for o in plan.others} == {run_a, run_c}
        body = plan.to_json()
        assert [o["title"] for o in body["otherRecordings"]] == [shown_name]  # type: ignore[attr-defined]
        assert body["hiddenRecordings"] == 1
        assert hidden_name not in json.dumps(body)
        assert str(trashed.id) not in json.dumps(body)


def test_the_confirm_lists_its_recordings_in_a_fixed_number_of_queries(
    session_factory: sessionmaker[Session],
) -> None:
    """Medium review 5: the other recordings load in one query, however many.
    Delta review M5: each reached run has a summary, so the freshness check
    of their assets is counted too."""
    from sqlalchemy import event

    from tests.integration.test_shared_naming_review import summary

    counts = []
    for linked in (1, 6):
        with session_factory() as s:
            run_a, placeholder_id, others = placeholder_in(
                s, name=f"Voice {900 + linked}", linked_runs=linked
            )
            run_b = _seed_completed_run(s)
            saved = s.get_one(Speaker, placeholder_id)
            rule(s, run_b, saved, Decision.AUTO_ENROLL, label="SPEAKER_01", evidence="linked")
            for run in (run_a, *others):
                summary(s, run, "A talk.")
            s.commit()
            seen: list[int] = []
            bind = s.connection()

            def tick(*_args: object, _seen: list[int] = seen) -> None:
                _seen.append(1)

            event.listen(bind, "before_cursor_execute", tick)
            try:
                plan = plan_naming(s, run_b, "SPEAKER_01", "Priya", existing="refuse")
            finally:
                event.remove(bind, "before_cursor_execute", tick)
            assert len(plan.others) == linked + 1
            assert plan.asset_runs == linked + 1
            counts.append(len(seen))
    assert counts[0] == counts[1], counts


def test_the_speakers_page_confirm_never_names_a_recording_in_the_trash(
    session_factory: sessionmaker[Session], client: TestClient  # noqa: F811
) -> None:
    """High review 1, the Speakers-page confirm: a reached recording in the
    trash is counted, never named or linked."""
    with session_factory() as s:
        _run_a, placeholder_id, (run_c, run_d) = placeholder_in(
            s, name="Voice 9", linked_runs=2
        )
        trashed = s.get_one(PipelineRun, run_c).media_item
        trashed.trashed_at = datetime.now(UTC)
        hidden_name = trashed.source_path.rsplit("/", 1)[-1]
        shown_name = s.get_one(PipelineRun, run_d).media_item.source_path.rsplit("/", 1)[-1]
        s.commit()
    page = client.get(f"/speakers/{placeholder_id}/rename", params={"display_name": "Priya"})
    assert page.status_code == 200
    assert shown_name in page.text
    assert hidden_name not in page.text
    assert str(trashed.id) not in page.text
    assert "and 1 in the trash or deleted" in page.text


def test_the_cli_confirm_never_names_a_recording_in_the_trash(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        _run_a, placeholder_id, (run_c,) = placeholder_in(s, name="Voice 9", linked_runs=1)
        run_b = _seed_completed_run(s)
        saved = s.get_one(Speaker, placeholder_id)
        rule(s, run_b, saved, Decision.AUTO_ENROLL, label="SPEAKER_01", evidence="linked")
        s.get_one(PipelineRun, run_c).media_item.trashed_at = datetime.now(UTC)
        s.commit()
    assert main(["speakers", "name", str(run_b), "SPEAKER_01", "Priya"]) == 2
    out = capsys.readouterr().out
    assert str(run_c) not in out
    assert "  - and 1 in the trash or deleted" in out


def test_two_runs_of_one_trashed_recording_count_as_one_recording(
    session_factory: sessionmaker[Session], client: TestClient  # noqa: F811
) -> None:
    """#935 delta review M6: hidden recordings are counted by recording, not
    by run; every run stays in the plan for the naming, its undo and the
    asset check."""
    with session_factory() as s:
        run_a, placeholder_id, (run_c,) = placeholder_in(s, name="Voice 9", linked_runs=1)
        saved = s.get_one(Speaker, placeholder_id)
        trashed = s.get_one(PipelineRun, run_c).media_item
        run_d = _seed_completed_run(s)
        s.get_one(PipelineRun, run_d).media_item_id = trashed.id
        rule(s, run_d, saved, Decision.ASSIGN, label="SPEAKER_00")
        trashed.trashed_at = datetime.now(UTC)
        s.commit()
        plan = plan_naming(s, run_a, "SPEAKER_00", "Priya", existing="refuse")
        assert {o.run_id for o in plan.others} == {run_c, run_d}
        body = plan.to_json()
        assert (body["otherRecordings"], body["hiddenRecordings"]) == ([], 1)
    page = client.get(f"/speakers/{placeholder_id}/rename", params={"display_name": "Priya"})
    assert "is in 2 recordings:" in page.text
    assert "and 1 in the trash or deleted" in page.text
