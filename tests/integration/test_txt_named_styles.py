"""Real-database goldens for the named txt profiles ``reading`` and ``clock`` (#833).

Each profile is pinned byte for byte through all three surfaces (the console
export route, the CLI and ``/api/v1``), next to the default txt and the
``turns`` style on the same run, which must stay as they were.
"""

import html
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from starlette.testclient import TestClient

from tests.integration.test_translation_jobs import record_spanish, seed_run
from tests.integration.test_translation_view_export import _build_client
from tests.integration.test_turn_exports import seed_words
from voxint.adjudication.ledger import record_decision
from voxint.cli import main
from voxint.db.models import (
    Decision,
    DiarizationTurn,
    PipelineRun,
    SegmentReviewState,
    Speaker,
    TranscriptSegment,
)

API_KEY = "synthetic-api-key"
BEARER = {"Authorization": f"Bearer {API_KEY}"}

# (start, end, label, raw text): fractional starts and one past the hour, so
# the clock's floor and its h:mm:ss form are both on the golden.
_SEGMENTS = [
    (7.9, 9.0, "SPEAKER_00", "Hello there."),
    (65.2, 70.0, "SPEAKER_01", "Hi."),
    (3725.0, 3726.5, "SPEAKER_00", "Later on."),
]
_TITLE = "Board meeting notes"

READING_GOLDEN = (
    b"Board meeting notes\n\nAlex: Hello there.\n\nSam: Hi.\n\nAlex: Later on.\n"
)
CLOCK_GOLDEN = b"[0:07] Alex: Hello there.\n[1:05] Sam: Hi.\n[1:02:05] Alex: Later on.\n"
# The same run's default txt and turns bytes: pinned to prove the profiles
# added nothing to them.
DEFAULT_GOLDEN = (
    b"[     7.90      9.00] Alex: Hello there.\n"
    b"[    65.20     70.00] Sam: Hi.\n"
    b"[  3725.00   3726.50] Alex: Later on.\n"
)
DEFAULT_UNTIMED_GOLDEN = b"Alex: Hello there.\nSam: Hi.\nAlex: Later on.\n"
TURNS_GOLDEN = (
    b"[00:00:07] Alex: Hello there.\n\n[00:01:05] Sam: Hi.\n\n"
    b"[01:02:05] Alex: Later on.\n"
)
TURNS_UNTIMED_GOLDEN = b"Alex: Hello there.\n\nSam: Hi.\n\nAlex: Later on.\n"


def seed_profile_run(session: Session, *, title: object = "Board\nmeeting   notes") -> uuid.UUID:
    """Three segments, two named voices, a sidecar title with a line break."""
    run_id = seed_run(session, texts=[text for *_, text in _SEGMENTS])
    run = session.get(PipelineRun, run_id)
    assert run is not None
    run.sidecar = {"title": title}
    segments = session.scalars(select(TranscriptSegment).where(
        TranscriptSegment.pipeline_run_id == run_id,
    ).order_by(TranscriptSegment.segment_index)).all()
    for segment, (start, end, label, _) in zip(segments, _SEGMENTS, strict=True):
        segment.start_seconds, segment.end_seconds = start, end
        segment.diarization_label = label
    for i, (start, end, label, _) in enumerate(_SEGMENTS):
        session.add(DiarizationTurn(
            pipeline_run_id=run_id, turn_index=i, start_seconds=start, end_seconds=end,
            label=label, skip_reason="too_short",
        ))
    for i, name in enumerate(("Alex", "Sam")):
        speaker = Speaker(display_name=name)
        session.add(speaker)
        session.flush()
        record_decision(session, pipeline_run_id=run_id, diarization_label=f"SPEAKER_{i:02}",
                        decision=Decision.ASSIGN, speaker_id=speaker.id,
                        operator="test", idempotency_key=str(uuid.uuid4()))
    session.commit()
    return run_id


@pytest.fixture
def run_id(session_factory: sessionmaker[Session]) -> uuid.UUID:
    with session_factory() as session:
        return seed_profile_run(session)


@pytest.fixture
def client(session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch) -> TestClient:
    # The CLI uses the fixture's disposable DB, including its worker-specific name.
    monkeypatch.setattr("voxint.cli._engine_or_report", lambda: (
        create_engine(session_factory.kw["bind"].url), 0,
    ))
    return _build_client(session_factory, voxint_api_key=API_KEY)


def three_surfaces(
    client: TestClient, tmp_path: Path, run_id: uuid.UUID,
    params: dict[str, str], cli_args: list[str],
) -> bytes:
    """Export once per surface, assert the bytes agree, and return them."""
    path = tmp_path / f"{uuid.uuid4()}.txt"
    assert main(["export", str(run_id), "--format", "txt", *cli_args, "-o", str(path)]) == 0
    console = client.get(f"/review/{run_id}/export.txt", params=params)
    public = client.get(f"/api/v1/runs/{run_id}/transcript",
                        params={"format": "txt", **params}, auth=None, headers=BEARER)
    assert console.status_code == public.status_code == 200, (console.text, public.text)
    assert console.headers["content-type"] == public.headers["content-type"]
    assert console.headers["content-type"] == "text/plain; charset=utf-8"
    assert path.read_bytes() == console.content == public.content
    return console.content


@pytest.mark.parametrize("timestamps", [None, True, False])
@pytest.mark.parametrize("style, golden", [("reading", READING_GOLDEN), ("clock", CLOCK_GOLDEN)])
def test_profile_three_surface_goldens(
    client: TestClient, tmp_path: Path, run_id: uuid.UUID,
    style: str, golden: bytes, timestamps: bool | None,
) -> None:
    """A profile fixes its own timing: the timestamps option leaves it unchanged."""
    params = {"style": style}
    args = ["--style", style]
    if timestamps is not None:
        params["timestamps"] = str(timestamps).lower()
        if not timestamps:
            args.append("--no-timestamps")
    assert three_surfaces(client, tmp_path, run_id, params, args) == golden


@pytest.mark.parametrize("params, args, golden", [
    ({}, [], DEFAULT_GOLDEN),
    ({"timestamps": "false"}, ["--no-timestamps"], DEFAULT_UNTIMED_GOLDEN),
    ({"style": "turns"}, ["--style", "turns"], TURNS_GOLDEN),
    ({"style": "turns", "timestamps": "false"}, ["--style", "turns", "--no-timestamps"],
     TURNS_UNTIMED_GOLDEN),
])
def test_default_and_turns_unchanged_on_the_same_run(
    client: TestClient, tmp_path: Path, run_id: uuid.UUID,
    params: dict[str, str], args: list[str], golden: bytes,
) -> None:
    assert three_surfaces(client, tmp_path, run_id, params, args) == golden


def test_reading_body_is_the_untimed_turns_body(
    client: TestClient, tmp_path: Path, run_id: uuid.UUID,
) -> None:
    reading = three_surfaces(client, tmp_path, run_id, {"style": "reading"},
                             ["--style", "reading"])
    turns = three_surfaces(client, tmp_path, run_id, {"style": "turns", "timestamps": "false"},
                           ["--style", "turns", "--no-timestamps"])
    assert reading == _TITLE.encode() + b"\n\n" + turns


@pytest.mark.parametrize("variant", ["corrected", "enhanced", "raw"])
def test_profiles_follow_the_text_variant(
    session_factory: sessionmaker[Session], client: TestClient, tmp_path: Path,
    run_id: uuid.UUID, variant: str,
) -> None:
    with session_factory() as session:
        first = session.scalars(select(TranscriptSegment).where(
            TranscriptSegment.pipeline_run_id == run_id, TranscriptSegment.segment_index == 0,
        )).one()
        first.enhanced_text = "Hello, there."
        session.add(SegmentReviewState(
            transcript_segment_id=first.id, pipeline_run_id=run_id,
            corrected_text="Hello there, Sam.", corrected_at=datetime.now(UTC),
        ))
        session.commit()
    first_text = {
        "corrected": "Hello there, Sam.", "enhanced": "Hello, there.", "raw": "Hello there.",
    }[variant].encode()
    reading = three_surfaces(client, tmp_path, run_id, {"style": "reading", "text": variant},
                             ["--style", "reading", "--text", variant])
    assert reading == READING_GOLDEN.replace(b"Hello there.", first_text)
    clock = three_surfaces(client, tmp_path, run_id, {"style": "clock", "text": variant},
                           ["--style", "clock", "--text", variant])
    assert clock == CLOCK_GOLDEN.replace(b"Hello there.", first_text)
    # The default and turns bytes for the same variant, unchanged.
    for params, args, golden in (
        ({}, [], DEFAULT_GOLDEN),
        ({"timestamps": "false"}, ["--no-timestamps"], DEFAULT_UNTIMED_GOLDEN),
        ({"style": "turns"}, ["--style", "turns"], TURNS_GOLDEN),
        ({"style": "turns", "timestamps": "false"}, ["--style", "turns", "--no-timestamps"],
         TURNS_UNTIMED_GOLDEN),
    ):
        body = three_surfaces(client, tmp_path, run_id, {"text": variant, **params},
                              [*args, "--text", variant])
        assert body == golden.replace(b"Hello there.", first_text), params


def test_reading_takes_the_turn_filters(
    session_factory: sessionmaker[Session], client: TestClient, tmp_path: Path,
    run_id: uuid.UUID,
) -> None:
    with session_factory() as session:
        first = session.scalars(select(TranscriptSegment).where(
            TranscriptSegment.pipeline_run_id == run_id, TranscriptSegment.segment_index == 0,
        )).one()
        first.raw_text = "Um the the end."
        # Word timing, as the repeat filter's pause guard reads it.
        first.words = [
            {"word": word, "start": 7.9 + i * 0.2, "end": 8.0 + i * 0.2}
            for i, word in enumerate(("Um", " the", " the", " end."))
        ]
        session.commit()
    kept = three_surfaces(client, tmp_path, run_id, {"style": "reading"}, ["--style", "reading"])
    assert kept == READING_GOLDEN.replace(b"Hello there.", b"Um the the end.")
    for params, args, text in (
        # Removing a sentence-initial filler capitalizes what follows.
        ({"fillers": "drop"}, ["--drop-fillers"], b"The the end."),
        ({"repeats": "drop"}, ["--drop-repeats"], b"Um the end."),
        ({"fillers": "drop", "repeats": "drop"}, ["--drop-fillers", "--drop-repeats"],
         b"The end."),
    ):
        body = three_surfaces(client, tmp_path, run_id, {"style": "reading", **params},
                              ["--style", "reading", *args])
        assert body == READING_GOLDEN.replace(b"Hello there.", text)
        turns = three_surfaces(
            client, tmp_path, run_id, {"style": "turns", "timestamps": "false", **params},
            ["--style", "turns", "--no-timestamps", *args],
        )
        assert turns == TURNS_UNTIMED_GOLDEN.replace(b"Hello there.", text)
        assert body == _TITLE.encode() + b"\n\n" + turns
        timed = three_surfaces(client, tmp_path, run_id, {"style": "turns", **params},
                               ["--style", "turns", *args])
        # Without "Um" (7.9 s) the turn starts at "the" (8.1 s).
        clock = b"[00:00:08]" if "fillers" in params else b"[00:00:07]"
        assert timed == TURNS_GOLDEN.replace(
            b"[00:00:07] Alex: Hello there.", clock + b" Alex: " + text,
        )


@pytest.mark.parametrize("name", ["fillers", "repeats"])
@pytest.mark.parametrize("value", ["keep", "drop"])
def test_clock_refuses_the_turn_filters(
    client: TestClient, run_id: uuid.UUID, capsys: pytest.CaptureFixture[str],
    name: str, value: str,
) -> None:
    detail = f"{name} applies to md turns, txt turns and txt reading only"
    if value == "drop":
        assert main(["export", str(run_id), "--format", "txt", "--style", "clock",
                     f"--drop-{name}"]) == 2
        assert capsys.readouterr().out == f"error: {detail}\n"
    params = {"style": "clock", name: value}
    console = client.get(f"/review/{run_id}/export.txt", params=params)
    assert console.status_code == 422
    assert console.json()["detail"] == detail
    public = client.get(f"/api/v1/runs/{run_id}/transcript",
                        params={"format": "txt", **params}, auth=None, headers=BEARER)
    assert public.status_code == 422
    assert public.json()["error"]["message"] == detail


@pytest.mark.parametrize("style", [
    "reading,clock", "turns,reading", "reading clock", "clock+turns", "READING", "Clock",
])
def test_profiles_do_not_compose(
    client: TestClient, run_id: uuid.UUID, capsys: pytest.CaptureFixture[str], style: str,
) -> None:
    detail = f"unknown style {style!r} for txt; valid: turns, reading, clock"
    console = client.get(f"/review/{run_id}/export.txt", params={"style": style})
    assert console.status_code == 422
    assert console.json()["detail"] == detail
    public = client.get(f"/api/v1/runs/{run_id}/transcript",
                        params={"format": "txt", "style": style}, auth=None, headers=BEARER)
    assert public.status_code == 422
    assert public.json()["error"]["message"] == detail
    # argparse rejects anything outside its choices before the shared parser.
    with pytest.raises(SystemExit) as exited:
        main(["export", str(run_id), "--format", "txt", "--style", style])
    assert exited.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("style", ["reading", "clock"])
@pytest.mark.parametrize("fmt", ["md", "srt", "vtt", "json", "rttm"])
def test_profiles_are_txt_only(
    client: TestClient, run_id: uuid.UUID, capsys: pytest.CaptureFixture[str],
    style: str, fmt: str,
) -> None:
    detail = (
        f"unknown style {style!r}; valid: turns, blocks" if fmt == "md"
        else "style applies to the md and txt formats only"
    )
    assert main(["export", str(run_id), "--format", fmt, "--style", style]) == 2
    assert capsys.readouterr().out == f"error: {detail}\n"
    console = client.get(f"/review/{run_id}/export.{fmt}", params={"style": style})
    assert console.status_code == 422
    assert console.json()["detail"] == detail
    public = client.get(f"/api/v1/runs/{run_id}/transcript",
                        params={"format": fmt, "style": style}, auth=None, headers=BEARER)
    assert public.status_code == 422
    assert public.json()["error"]["message"] == detail


@pytest.mark.parametrize("snapshot, source_path, expected", [
    ({"title": "  Synthetic\r\ntitle\u2028here  "}, "incoming/a.wav", "Synthetic title here"),
    ({"title": "Report ###"}, "incoming/a.wav", "Report ###"),
    ({"title": "   "}, "incoming/Synthetic%20recording.wav", "Synthetic recording.wav"),
    ({"title": 42}, "incoming/Synthetic%20recording.wav", "Synthetic recording.wav"),
    ({}, "incoming/Synthetic%0Arecording.wav", "Synthetic recording.wav"),
])
def test_reading_title_is_the_reading_view_name(
    session_factory: sessionmaker[Session], client: TestClient, run_id: uuid.UUID,
    snapshot: object, source_path: str, expected: str,
) -> None:
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.sidecar = snapshot
        run.media_item.source_path = source_path
        session.commit()
    body = client.get(f"/review/{run_id}/export.txt", params={"style": "reading"})
    assert body.status_code == 200
    assert body.text.split("\n", 1)[0] == expected
    # The reading view's heading prints the same name (HTML-escaped).
    view = client.get(f"/runs/{run_id}/transcript", params={"read": "1"})
    assert view.status_code == 200
    assert f"<h1>{html.escape(expected)}</h1>" in view.text
    # Deterministic: a second export is byte-identical.
    again = client.get(f"/review/{run_id}/export.txt", params={"style": "reading"})
    assert again.content == body.content


@pytest.mark.parametrize("style, params, suffix", [
    ("reading", {}, "reading"), ("reading", {"timestamps": "true"}, "reading"),
    ("clock", {}, "timed"), ("clock", {"timestamps": "false"}, "timed"),
])
def test_console_filename_names_the_profile(
    client: TestClient, run_id: uuid.UUID, style: str, params: dict[str, str], suffix: str,
) -> None:
    response = client.get(f"/review/{run_id}/export.txt", params={"style": style, **params})
    assert response.status_code == 200
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment; filename=")
    assert f' - {suffix}.txt"' in disposition, disposition


@pytest.mark.parametrize("split", [False, True])
def test_profiles_with_a_translation(
    session_factory: sessionmaker[Session], client: TestClient, split: bool,
) -> None:
    with session_factory() as session:
        run_id = seed_words(session, split=split)
        record_spanish(session, run_id)
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.sidecar = {"title": "Entrevista"}
        session.commit()
    reading = client.get(f"/review/{run_id}/export.txt", params={"style": "reading", "lang": "es"})
    assert reading.status_code == 200
    assert reading.text == (
        "Entrevista\n\nAlex: ES:Hello\n\nSam: ES:there.\n" if split
        else "Entrevista\n\nAlex: ES:Hello there.\n"
    )
    clock = client.get(f"/review/{run_id}/export.txt", params={"style": "clock", "lang": "es"})
    assert clock.status_code == 200
    assert clock.text == (
        "[0:00] Alex: ES:Hello\n[0:01] Sam: ES:there.\n" if split
        else "[0:00] Alex: ES:Hello there.\n"
    )
    # The translated default and turns bytes (console only), unchanged.
    translated = {
        (None, True): (
            "[     0.00      1.00] Alex: ES:Hello\n[     1.00      2.00] Sam: ES:there.\n"
            if split else "[     0.00      5.00] Alex: ES:Hello there.\n"
        ),
        (None, False): (
            "Alex: ES:Hello\nSam: ES:there.\n" if split else "Alex: ES:Hello there.\n"
        ),
        ("turns", True): (
            "[00:00:00] Alex: ES:Hello\n\n[00:00:01] Sam: ES:there.\n" if split
            else "[00:00:00] Alex: ES:Hello there.\n"
        ),
        ("turns", False): (
            "Alex: ES:Hello\n\nSam: ES:there.\n" if split else "Alex: ES:Hello there.\n"
        ),
    }
    for (style, timestamps), golden in translated.items():
        params = {"lang": "es", "timestamps": str(timestamps).lower()}
        if style:
            params["style"] = style
        response = client.get(f"/review/{run_id}/export.txt", params=params)
        assert response.status_code == 200
        assert response.text == golden, (style, timestamps)
    for style in ("reading", "clock"):
        dropped = client.get(f"/review/{run_id}/export.txt",
                             params={"style": style, "lang": "es", "fillers": "drop"})
        assert dropped.status_code == 422


def test_empty_run(
    session_factory: sessionmaker[Session], client: TestClient, tmp_path: Path,
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, texts=[])
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.sidecar = {"title": "Silence"}
        session.commit()
    assert three_surfaces(client, tmp_path, run_id, {"style": "reading"},
                          ["--style", "reading"]) == b"Silence\n"
    assert three_surfaces(client, tmp_path, run_id, {"style": "clock"},
                          ["--style", "clock"]) == b""
    # The default and turns stay empty files too.
    for params, args in (
        ({}, []), ({"timestamps": "false"}, ["--no-timestamps"]),
        ({"style": "turns"}, ["--style", "turns"]),
        ({"style": "turns", "timestamps": "false"}, ["--style", "turns", "--no-timestamps"]),
    ):
        assert three_surfaces(client, tmp_path, run_id, params, args) == b"", params
