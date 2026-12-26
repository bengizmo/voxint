"""The editor's downloads honour the operator's clean-up marks (#872).

Words marked Omit in the editor's Clean up mode used to apply only through
``fillers=drop`` from the reading view, which also drops every auto-detected
filler. ``marks=apply`` applies the marks alone, in every text format the
editor's menu offers, and leaves everything else as it was. Without the
parameter every export is byte-identical to before, on the console, the public
API and the CLI.
"""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_export_menu_polish import _client, _editor, _menu, _menu_links, _read
from tests.integration.test_translation_view_export import _build_client
from tests.integration.test_word_mark_surfaces import API_HEADERS, mark
from voxint.adjudication.transcript import TranscriptText
from voxint.cli import main
from voxint.db.models import (
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    TranscriptSegment,
    WordMarkAction,
)
from voxint.export import TranscriptFormat
from voxint.export.filler_lists import DEFAULT_FILLER_LIST
from voxint.export.service import (
    TxtProfile,
    WordMarkPlacementError,
    render_run_transcript,
)

FIRST = "Um, basically, we start now."
SECOND = "Right then."

# Every text download the editor's menu offers (RTTM carries no words).
MENU_TEXT_LINKS = (
    ("txt", "text=corrected&style=reading"),
    ("txt", "text=corrected&style=clock"),
    ("md", "text=corrected&timestamps=false"),
    ("md", "text=corrected"),
    ("srt", "text=corrected"),
    ("vtt", "text=corrected"),
    ("json", "text=corrected"),
)
# The same set plus the layouts only the CLI and API name, for the byte-identity pin.
ALL_LAYOUTS = (
    ("txt", {}),
    ("txt", {"style": "turns"}),
    ("txt", {"style": "reading"}),
    ("txt", {"style": "clock"}),
    ("txt", {"timestamps": "false"}),
    ("md", {}),
    ("md", {"timestamps": "false"}),
    ("md", {"style": "blocks"}),
    ("srt", {}),
    ("vtt", {}),
    ("json", {}),
)


def _seed(session: Session) -> tuple[uuid.UUID, uuid.UUID, list[uuid.UUID]]:
    """Two lines by two voices, each with word timings so its words can be marked."""
    media = MediaItem(source_path=f"shows/{uuid.uuid4().hex}/Morning show.wav", duration_seconds=10)
    session.add(media)
    session.flush()
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    session.add(run)
    session.flush()
    segment_ids: list[uuid.UUID] = []
    for index, (label, body, start) in enumerate(
        [("SPEAKER_00", FIRST, 0.0), ("SPEAKER_01", SECOND, 6.0)]
    ):
        words = body.split()
        segment = TranscriptSegment(
            pipeline_run_id=run.id,
            segment_index=index,
            start_seconds=start,
            end_seconds=start + len(words),
            raw_text=body,
            diarization_label=label,
            words=[
                {"word": (" " if i else "") + word, "start": start + i, "end": start + i + 1}
                for i, word in enumerate(words)
            ],
        )
        session.add(segment)
        session.add(DiarizationTurn(
            pipeline_run_id=run.id, turn_index=index, start_seconds=start,
            end_seconds=start + len(words), label=label, skip_reason="synthetic",
        ))
        session.flush()
        segment_ids.append(segment.id)
    session.commit()
    return media.id, run.id, segment_ids


@pytest.fixture
def api_client(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    monkeypatch.setattr(
        "voxint.cli._engine_or_report",
        lambda: (create_engine(session_factory.kw["bind"].url), 0),
    )
    with _build_client(session_factory, voxint_api_key="synthetic-api-key") as client:
        yield client


@pytest.mark.parametrize(("fmt", "query"), MENU_TEXT_LINKS)
def test_marks_apply_leaves_out_only_the_marked_word(
    session_factory: sessionmaker[Session], fmt: str, query: str,
) -> None:
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    client = _client(session_factory)
    plain = client.get(f"/review/{run_id}/export.{fmt}?{query}")
    marked = client.get(f"/review/{run_id}/export.{fmt}?{query}&marks=apply")
    assert plain.status_code == marked.status_code == 200
    assert "basically" in plain.text and "basically" not in marked.text
    # The auto-detected filler "Um" the operator never marked stays, and nothing
    # else in the file changes.
    assert marked.text == plain.text.replace(FIRST, "Um, we start now.")
    assert marked.headers["content-disposition"] == plain.headers["content-disposition"]


@pytest.mark.parametrize("fmt", ["txt", "md", "srt", "vtt", "json"])
def test_a_line_left_wholly_out_is_dropped(
    session_factory: sessionmaker[Session], fmt: str,
) -> None:
    with session_factory() as session:
        _media, run_id, (_first, second) = _seed(session)
        mark(session, run_id, second, 0, WordMarkAction.OMIT)
        mark(session, run_id, second, 1, WordMarkAction.OMIT)
    client = _client(session_factory)
    style = "&style=clock" if fmt == "txt" else ""
    marked = client.get(f"/review/{run_id}/export.{fmt}?text=corrected{style}&marks=apply")
    assert marked.status_code == 200
    assert "Right" not in marked.text and "Voice 2" not in marked.text
    assert "basically" in marked.text
    if fmt == "srt":
        assert marked.text.startswith("1\n") and "\n2\n" not in marked.text


def test_keep_marks_change_nothing_without_a_filler_list(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 0, WordMarkAction.KEEP)
    client = _client(session_factory)
    for fmt, query in MENU_TEXT_LINKS:
        plain = client.get(f"/review/{run_id}/export.{fmt}?{query}")
        marked = client.get(f"/review/{run_id}/export.{fmt}?{query}&marks=apply")
        assert marked.status_code == 200 and marked.content == plain.content


def test_default_exports_are_byte_identical_everywhere(
    session_factory: sessionmaker[Session],
    api_client: TestClient,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Marks present, no ``marks`` parameter: the console, the API and the CLI
    print the unmarked words exactly as before, and ``marks=ignore`` matches."""
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    for fmt, params in ALL_LAYOUTS:
        console = api_client.get(f"/review/{run_id}/export.{fmt}", params=params)
        ignored = api_client.get(
            f"/review/{run_id}/export.{fmt}", params={**params, "marks": "ignore"},
        )
        public = api_client.get(
            f"/api/v1/runs/{run_id}/transcript",
            params={"format": fmt, **params}, auth=None, headers=API_HEADERS,
        )
        path = tmp_path / f"{uuid.uuid4().hex}.{fmt}"
        argv = ["export", str(run_id), "--format", fmt, "-o", str(path)]
        if "style" in params:
            argv += ["--style", params["style"]]
        if params.get("timestamps") == "false":
            argv.append("--no-timestamps")
        assert main(argv) == 0
        capsys.readouterr()
        assert console.status_code == ignored.status_code == public.status_code == 200
        assert console.content == ignored.content == public.content == path.read_bytes()
        assert b"basically" in console.content


def test_marks_apply_without_marks_is_the_default_export(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _media, run_id, _segments = _seed(session)
    client = _client(session_factory)
    for fmt, params in ALL_LAYOUTS:
        plain = client.get(f"/review/{run_id}/export.{fmt}", params=params)
        marked = client.get(f"/review/{run_id}/export.{fmt}", params={**params, "marks": "apply"})
        assert marked.status_code == 200 and marked.content == plain.content


def test_marks_apply_with_fillers_drop_matches_fillers_drop(
    session_factory: sessionmaker[Session],
) -> None:
    """``fillers=drop`` already applies the marks; adding ``marks=apply`` changes nothing."""
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    client = _client(session_factory)
    for query in ("style=reading", "timestamps=false"):
        fmt = "txt" if "style" in query else "md"
        both = client.get(f"/review/{run_id}/export.{fmt}?{query}&fillers=drop&marks=apply")
        fillers = client.get(f"/review/{run_id}/export.{fmt}?{query}&fillers=drop")
        assert both.status_code == 200 and both.content == fillers.content
        assert "Um" not in both.text and "basically" not in both.text


@pytest.mark.parametrize(
    ("url", "detail"),
    [
        ("export.txt?marks=yes", "unknown marks value 'yes'; valid: ignore, apply"),
        ("export.rttm?marks=apply", "marks apply to the transcript formats only, not rttm"),
        ("export.srt?marks=apply&lang=es", "marks cannot be combined with a translation"),
        ("export.md?marks=apply&text=cleaned", "marks cannot be combined with the cleaned variant"),
    ],
)
def test_marks_option_refusals(
    session_factory: sessionmaker[Session], url: str, detail: str,
) -> None:
    with session_factory() as session:
        _media, run_id, _segments = _seed(session)
    response = _client(session_factory).get(f"/review/{run_id}/{url}")
    assert response.status_code == 422
    assert response.json()["detail"] == detail


STALE_SECOND = "Right then, folks, see you all next week."


def _fitting_and_stale(session: Session) -> tuple[uuid.UUID, uuid.UUID]:
    """One Omit mark that fits ("basically," in the first line) and one that no
    longer does: the second line was rewritten after "Right" was marked."""
    media_id, run_id, (first, second) = _seed(session)
    mark(session, run_id, first, 1, WordMarkAction.OMIT)
    mark(session, run_id, second, 0, WordMarkAction.OMIT)
    segment = session.get(TranscriptSegment, second)
    assert segment is not None
    segment.enhanced_text = STALE_SECOND
    session.commit()
    return media_id, run_id


@pytest.mark.parametrize(("fmt", "query"), MENU_TEXT_LINKS)
def test_a_stale_omit_mark_is_skipped_and_the_fitting_one_applies(
    session_factory: sessionmaker[Session], fmt: str, query: str,
) -> None:
    """A mark that no longer fits its line never stops a ``marks=apply``
    download: its word stays, and the marks that still fit apply."""
    with session_factory() as session:
        _media, run_id = _fitting_and_stale(session)
    client = _client(session_factory)
    plain = client.get(f"/review/{run_id}/export.{fmt}?{query}")
    marked = client.get(f"/review/{run_id}/export.{fmt}?{query}&marks=apply")
    assert plain.status_code == marked.status_code == 200
    assert STALE_SECOND in plain.text
    assert marked.text == plain.text.replace(FIRST, "Um, we start now.")


@pytest.mark.parametrize("fmt", [TranscriptFormat.SRT, TranscriptFormat.MARKDOWN])
def test_the_renderer_skips_marks_the_text_cannot_place(
    session_factory: sessionmaker[Session], fmt: TranscriptFormat,
) -> None:
    with session_factory() as session:
        _media, run_id = _fitting_and_stale(session)
        content = render_run_transcript(
            session, run_id, fmt, text=TranscriptText.CORRECTED, apply_marks=True,
        )
    assert "Um, we start now." in content and "basically" not in content
    assert STALE_SECOND in content


def test_fillers_drop_still_refuses_a_stale_mark(session_factory: sessionmaker[Session]) -> None:
    """``fillers=drop`` keeps failing closed on a mark it cannot place."""
    with session_factory() as session:
        _media, run_id = _fitting_and_stale(session)
        with pytest.raises(WordMarkPlacementError):
            render_run_transcript(
                session, run_id, TranscriptFormat.MARKDOWN, text=TranscriptText.CORRECTED,
                fillers=DEFAULT_FILLER_LIST,
            )
    response = _client(session_factory).get(f"/review/{run_id}/export.md?fillers=drop")
    assert response.status_code == 409
    assert "export with fillers kept" in response.json()["detail"]


def test_the_renderer_applies_marks_to_the_clock_profile(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
        content = render_run_transcript(
            session, run_id, TranscriptFormat.TXT, text=TranscriptText.CORRECTED,
            style=TxtProfile.CLOCK, apply_marks=True,
        )
    assert content == "[0:00] Voice 1: Um, we start now.\n[0:06] Voice 2: Right then.\n"


# ------------------------------------------------------------------ the menu


def test_the_editor_menu_links_honour_the_marks_and_say_so(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        media_id, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    client = _client(session_factory)
    html = _editor(client, media_id)
    menu = _menu(html)
    assert "Downloads leave out 1 word you marked." in menu
    links = [link.replace("&amp;", "&") for link in _menu_links(html)]
    for fmt, query in MENU_TEXT_LINKS:
        href = f"/review/{run_id}/export.{fmt}?{query}&marks=apply"
        assert href in links, href
        response = client.get(href)
        assert response.status_code == 200 and "basically" not in response.text
    assert f"/review/{run_id}/export.rttm" in links
    # The raw and enhanced variants are the words as transcribed, so the marks,
    # which belong to the reviewed text, stay off them.
    assert not [link for link in links if "text=raw" in link and "marks=" in link]


def test_the_menu_counts_every_marked_word(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media_id, run_id, (first, second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
        mark(session, run_id, second, 0, WordMarkAction.OMIT)
        mark(session, run_id, first, 0, WordMarkAction.KEEP)
    menu = _menu(_editor(_client(session_factory), media_id))
    assert "Downloads leave out 2 words you marked." in menu


def test_no_marks_means_no_note_and_the_same_files(
    session_factory: sessionmaker[Session],
) -> None:
    """The links still ask for the marks, so a word marked after the page loaded
    is left out too; with no Omit mark the files are the plain ones."""
    with session_factory() as session:
        media_id, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 0, WordMarkAction.KEEP)
    client = _client(session_factory)
    html = _editor(client, media_id)
    menu = _menu(html)
    assert "you marked" not in menu
    assert '<p class="text-sm" id="export-marks-note" role="note" hidden></p>' in menu
    assert '<p class="text-sm" id="export-marks-stale" role="note" hidden></p>' in menu
    links = [link.replace("&amp;", "&") for link in _menu_links(html)]
    for fmt, query in MENU_TEXT_LINKS:
        href = f"/review/{run_id}/export.{fmt}?{query}&marks=apply"
        assert href in links
        plain = client.get(f"/review/{run_id}/export.{fmt}?{query}")
        assert client.get(href).content == plain.content
    # A word marked after the page loaded applies through the same link.
    with session_factory() as session:
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    later = client.get(f"/review/{run_id}/export.srt?text=corrected&marks=apply")
    assert "basically" not in later.text


def test_the_reading_view_menu_is_unchanged(session_factory: sessionmaker[Session]) -> None:
    """The reading view has its own "Remove filler words" switch, which applies
    the marks with the filler list; its menu keeps following that switch."""
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    html = _read(_client(session_factory), run_id)
    assert "you marked" not in _menu(html)
    assert not [link for link in _menu_links(html) if "marks=" in link]


def test_a_stale_omit_mark_is_named_in_the_menu(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media_id, _run_id = _fitting_and_stale(session)
    client = _client(session_factory)
    html = _editor(client, media_id)
    menu = " ".join(_menu(html).split())
    assert "Downloads leave out 1 word you marked." in menu
    assert (
        "1 word you marked no longer matches its line, so it is left in."
        " Open the line to mark it again."
    ) in menu
    # The menu's own links download without a 409.
    for link in _menu_links(html):
        if "marks=apply" in link:
            assert client.get(link.replace("&amp;", "&")).status_code == 200
