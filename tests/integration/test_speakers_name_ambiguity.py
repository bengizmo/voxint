"""#846: `voxint speakers name` refuses a voice or name that could mean more
than one voice in the recording."""

import json
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_shared_naming import _seed_completed_run as shared_seed_completed_run
from tests.integration.test_shared_naming import placeholder_in as shared_placeholder_in
from tests.integration.test_speakers_name_cli import cli_db, rule  # noqa: F401
from voxint.adjudication.naming import RESERVED_NAME_TEXT
from voxint.adjudication.resolver import label_states
from voxint.cli import main
from voxint.db.models import Decision, DiarizationTurn, Speaker, TranscriptSegment

pytestmark = pytest.mark.usefixtures("cli_db")


def _two_voice_clash(session: Session) -> tuple[uuid.UUID, uuid.UUID]:
    """Run A auto-created "Voice 2"; run B's SPEAKER_00 links to it, while run
    B's own unnamed SPEAKER_01 shows "Voice 2" from its label number."""
    _run_a, placeholder, others = shared_placeholder_in(session, name="Voice 2", linked_runs=1)
    return others[0], placeholder


def _states(session: Session, run: uuid.UUID) -> dict[str, tuple[str, uuid.UUID | None]]:
    return {s.label: (s.resolution.value, s.speaker_id) for s in label_states(session, run)}


def test_846_a_label_that_another_voice_shows_as_its_name_is_ambiguous(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run = shared_seed_completed_run(s)
        person = Speaker(display_name="SPEAKER_01")
        s.add(person)
        s.flush()
        rule(s, run, person, Decision.ASSIGN)
        s.commit()
        before = _states(s, run)
    assert main(["speakers", "name", str(run), "SPEAKER_01", "Priya"]) == 2
    out = capsys.readouterr().out
    assert "ambiguous voice 'SPEAKER_01'" in out
    assert "rename SPEAKER_00 first, then name SPEAKER_01" in out
    with session_factory() as s:
        assert _states(s, run) == before


def test_846_naming_a_voice_the_number_it_shows_does_not_join_another_recordings_voice(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run_b, _placeholder = _two_voice_clash(s)
        before = _states(s, run_b)
    assert main(["speakers", "name", str(run_b), "SPEAKER_01", "Voice 2"]) == 2
    out = capsys.readouterr().out
    assert (
        'SPEAKER_01 only shows "Voice 2" from its label number, which is not a name yet; '
        'a saved voice is already called "Voice 2", so naming it that would join the two'
    ) in out
    with session_factory() as s:
        assert _states(s, run_b) == before


def test_846_naming_a_voice_what_another_unnamed_voice_shows_is_refused(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    # SPEAKER_01 shows "Voice 2" from its label; naming SPEAKER_00 "Voice 2"
    # would make two voices read "Voice 2".
    with session_factory() as s:
        run = shared_seed_completed_run(s)
        s.commit()
        before = _states(s, run)
    assert main(["speakers", "name", str(run), "SPEAKER_00", "voice 2"]) == 2
    out = capsys.readouterr().out
    assert '"voice 2" already means another voice in this recording (SPEAKER_01)' in out
    with session_factory() as s:
        assert _states(s, run) == before
        assert s.scalar(select(Speaker).where(Speaker.display_name == "voice 2")) is None


def test_846_naming_a_voice_after_a_person_another_voice_shows_still_joins_them(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    # Two labels can be one person: the refusal is only for names that would
    # read the same while meaning different voices.
    with session_factory() as s:
        run = shared_seed_completed_run(s)
        priya = Speaker(display_name="Priya")
        s.add(priya)
        s.flush()
        rule(s, run, priya, Decision.ASSIGN)
        s.commit()
        priya_id = priya.id
    assert main(["speakers", "name", str(run), "SPEAKER_01", "Priya"]) == 0
    capsys.readouterr()
    with session_factory() as s:
        states = _states(s, run)
        assert states["SPEAKER_01"][1] == priya_id
        assert states["SPEAKER_00"][1] == priya_id


def test_846_naming_a_voice_the_name_it_has_still_changes_nothing(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run = shared_seed_completed_run(s)
        priya = Speaker(display_name="Priya")
        s.add(priya)
        s.flush()
        rule(s, run, priya, Decision.ASSIGN)
        s.commit()
        before = _states(s, run)
    assert main(["speakers", "name", str(run), "SPEAKER_00", "Priya"]) == 0
    capsys.readouterr()
    with session_factory() as s:
        assert _states(s, run) == before


def _with_priya(session: Session) -> tuple[uuid.UUID, uuid.UUID]:
    run = shared_seed_completed_run(session)
    priya = Speaker(display_name="Priya")
    session.add(priya)
    session.flush()
    rule(session, run, priya, Decision.ASSIGN)
    session.commit()
    return run, priya.id


def test_846_a_noop_inside_an_existing_clash_still_changes_nothing(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run_b, _placeholder = _two_voice_clash(s)
        before = _states(s, run_b)
    assert main(["speakers", "name", str(run_b), "SPEAKER_00", "Voice 2"]) == 0
    capsys.readouterr()
    with session_factory() as s:
        assert _states(s, run_b) == before


def test_846_a_case_only_match_with_another_voice_says_to_type_it_exactly(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run, _priya = _with_priya(s)
        before = _states(s, run)
    assert main(["speakers", "name", str(run), "SPEAKER_01", "priya"]) == 2
    out = capsys.readouterr().out
    assert (
        'SPEAKER_00 shows "Priya"; to name this voice the same person, type the name exactly'
    ) in out
    with session_factory() as s:
        assert _states(s, run) == before


def test_846_a_case_only_rename_of_the_name_a_voice_shows_does_not_split_it_off(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run, _priya = _with_priya(s)
        before = _states(s, run)
    assert main(["speakers", "name", str(run), "SPEAKER_00", "priya"]) == 2
    out = capsys.readouterr().out
    assert 'SPEAKER_00 already shows "Priya"; type it exactly as shown to keep it' in out
    with session_factory() as s:
        assert _states(s, run) == before
        assert s.scalar(select(Speaker).where(Speaker.display_name == "priya")) is None


def test_846_naming_a_voice_its_own_label_number_name_is_refused(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    # No saved voice is called "Voice 1": saving one would seed the clash in
    # every recording whose SPEAKER_00 is unnamed.
    with session_factory() as s:
        run = shared_seed_completed_run(s)
        s.commit()
    assert main(["speakers", "name", str(run), "SPEAKER_00", "Voice 1"]) == 2
    out = capsys.readouterr().out
    # "Voice N" is kept for saved voices (#935).
    assert RESERVED_NAME_TEXT in out
    assert "join" not in out
    with session_factory() as s:
        assert s.scalar(select(Speaker).where(Speaker.display_name == "Voice 1")) is None


def test_846_an_inactive_saved_voice_is_not_offered_as_a_join(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run = shared_seed_completed_run(s)
        s.add(Speaker(display_name="Voice 2", deleted_at=datetime.now(UTC)))
        s.commit()
    assert main(["speakers", "name", str(run), "SPEAKER_01", "Voice 2"]) == 2
    out = capsys.readouterr().out
    assert "would join" not in out


def test_846_a_name_that_is_another_voices_label_is_refused(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run = shared_seed_completed_run(s)
        s.commit()
    assert main(["speakers", "name", str(run), "SPEAKER_00", "speaker_01"]) == 2
    out = capsys.readouterr().out
    assert '"speaker_01" is the label of another voice in this recording' in out
    with session_factory() as s:
        assert s.scalar(select(Speaker).where(Speaker.display_name == "speaker_01")) is None


def test_846_a_rename_that_would_clash_in_another_recording_is_refused(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    # Run B links the placeholder from SPEAKER_01, and its unnamed SPEAKER_02
    # shows "Voice 3": renaming the placeholder "Voice 3" everywhere would
    # make run B read "Voice 3" twice. (Run A has no "Voice 3", so only run
    # B's check sees it.)
    with session_factory() as s:
        run_a, placeholder, _ = shared_placeholder_in(s, name="Voice 9", linked_runs=0)
        run_b = shared_seed_completed_run(s)
        s.add(
            TranscriptSegment(
                pipeline_run_id=run_b, segment_index=2, start_seconds=2.0, end_seconds=3.0,
                raw_text="hey", diarization_label="SPEAKER_02",
            )
        )
        s.add(
            DiarizationTurn(
                pipeline_run_id=run_b, turn_index=2, start_seconds=2.0, end_seconds=3.0,
                label="SPEAKER_02", skip_reason="too_short",
            )
        )
        speaker = s.get(Speaker, placeholder)
        assert speaker is not None
        rule(s, run_b, speaker, Decision.AUTO_ENROLL, label="SPEAKER_01", evidence="linked")
        s.commit()
        before_a, before_b = _states(s, run_a), _states(s, run_b)
    code = main(["speakers", "name", str(run_a), "SPEAKER_00", "Voice 3", "--everywhere"])
    out = capsys.readouterr().out
    assert code == 2
    # "Voice N" is kept for saved voices (#935), so the rename never reaches
    # the clash check that named the other recording.
    assert RESERVED_NAME_TEXT in out
    with session_factory() as s:
        assert (_states(s, run_a), _states(s, run_b)) == (before_a, before_b)
        assert s.get(Speaker, placeholder).display_name == "Voice 9"  # type: ignore[union-attr]


def test_846_a_rename_to_a_label_in_another_recording_is_refused(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run_a, placeholder, (run_b,) = shared_placeholder_in(s, name="Voice 9", linked_runs=1)
    # speaker_00 is the target's own label here, so only run B's check sees it.
    code = main(["speakers", "name", str(run_a), "SPEAKER_00", "speaker_00", "--everywhere"])
    out = capsys.readouterr().out
    assert code == 2
    assert '"speaker_00" is the label of a voice in' in out
    assert str(run_b) in out
    with session_factory() as s:
        assert s.get(Speaker, placeholder).display_name == "Voice 9"  # type: ignore[union-attr]


def test_846_refusals_are_json_with_json(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run_b, _placeholder = _two_voice_clash(s)
    assert main(["speakers", "name", str(run_b), "SPEAKER_01", "Voice 2", "--json"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert "which is not a name yet" in json.dumps(payload)


@pytest.mark.parametrize("as_json", [False, True])
def test_a_clash_in_a_trashed_recording_is_refused_without_naming_it(
    session_factory: sessionmaker[Session],
    capsys: pytest.CaptureFixture[str],
    as_json: bool,
) -> None:
    """#935 delta review High 2: the rename still refuses a name that is a
    label in a recording it reaches, but a recording in the trash is never
    named or identified, in text or JSON."""
    from voxint.db.models import MediaItem, PipelineRun

    with session_factory() as s:
        run_a, placeholder, (run_b,) = shared_placeholder_in(s, name="Voice 9", linked_runs=1)
        media = s.get_one(MediaItem, s.get_one(PipelineRun, run_b).media_item_id)
        media.trashed_at = datetime.now(UTC)
        title = media.source_path.rsplit("/", 1)[-1]
        media_id = media.id
        s.commit()
    argv = ["speakers", "name", str(run_a), "SPEAKER_00", "speaker_00", "--everywhere"]
    code = main([*argv, "--json"] if as_json else argv)
    out = capsys.readouterr().out
    assert code == 2
    message = json.loads(out)["error"] if as_json else out
    assert '"speaker_00" is the label of a voice in a recording in the trash' in message
    for secret in (str(run_b), str(media_id), title):
        assert secret not in out
    with session_factory() as s:
        assert s.get(Speaker, placeholder).display_name == "Voice 9"  # type: ignore[union-attr]
