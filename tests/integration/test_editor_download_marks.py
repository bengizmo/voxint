"""The editor's downloads honour the operator's clean-up marks (#872).

Words marked Omit in the editor's Clean up mode used to apply only through
``fillers=drop`` from the reading view, which also drops every auto-detected
filler. ``marks=apply`` applies the marks alone, in every text format the
editor's menu offers, and leaves everything else as it was. Without the
parameter every export is byte-identical to before, on the console, the public
API and the CLI.
"""

import re
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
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
    agree byte for byte and still print the marked word, and ``marks=ignore``
    matches. Bytes from before this change are pinned by the existing golden
    export tests; this one pins that the three transports did not drift."""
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
    # Subtitle captions wrap long text onto two rows (#872), so compare the
    # words with the row breaks folded.
    assert STALE_SECOND in " ".join(plain.text.split())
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
    assert STALE_SECOND in " ".join(content.split())  # captions may wrap (#872)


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
    assert "Reviewed downloads leave out 1 word you marked." in menu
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
    assert "Reviewed downloads leave out 2 words you marked." in menu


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
    for note in ("export-marks-note", "export-marks-stale"):
        tag = f'<p class="text-sm" id="{note}" data-can-edit="true" role="note" hidden></p>'
        assert tag in menu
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


def test_the_reading_view_menu_links_honour_the_marks_and_say_so(
    session_factory: sessionmaker[Session],
) -> None:
    """#880: the reading view's reviewed downloads leave out the Omit marks too,
    as the editor's do; the raw links and RTTM stay verbatim."""
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    client = _client(session_factory)
    html = _read(client, run_id)
    assert "Reviewed downloads leave out 1 word you marked." in _menu(html)
    links = [link.replace("&amp;", "&") for link in _menu_links(html)]
    for fmt, query in MENU_TEXT_LINKS:
        href = f"/review/{run_id}/export.{fmt}?{query}&marks=apply"
        assert href in links, href
        response = client.get(href)
        assert response.status_code == 200 and "basically" not in response.text
    assert f"/review/{run_id}/export.rttm" in links
    assert not [link for link in links if "text=raw" in link and "marks=" in link]


def test_the_reading_view_leaves_out_omit_marks_with_fillers_shown(
    session_factory: sessionmaker[Session],
) -> None:
    """#880: the page text always applies the Omit marks; a filler stays
    until "Remove filler words" is on."""
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    html = _read(_client(session_factory), run_id)
    body = html.split('<div class="read-mode">', 1)[1]
    assert "basically" not in body
    assert "Um, we start now." in body
    assert "Words you left out: 1. The saved transcript is unchanged." in html


def test_the_reading_view_with_fillers_on_still_applies_every_mark(
    session_factory: sessionmaker[Session],
) -> None:
    """With the filler switch on, a Keep overrides the list, as before."""
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    client = _client(session_factory)
    url = f"/runs/{run_id}/transcript?read=1&text=corrected&timestamps=false&fillers=drop"
    body = client.get(url).text.split('<div class="read-mode">', 1)[1]
    assert "basically" not in body and "Um" not in body
    with session_factory() as session:
        mark(session, run_id, first, 0, WordMarkAction.KEEP)
    body = client.get(url).text.split('<div class="read-mode">', 1)[1]
    assert "Um, we start now." in body


def test_the_reading_view_skips_a_stale_mark_with_fillers_shown(
    session_factory: sessionmaker[Session],
) -> None:
    """A mark the shown text cannot place leaves its word in, as ``marks=apply``
    does, rather than refusing the page."""
    with session_factory() as session:
        _media, run_id = _fitting_and_stale(session)
    html = _read(_client(session_factory), run_id)
    body = " ".join(html.split('<div class="read-mode">', 1)[1].split())
    assert "basically" not in body
    assert STALE_SECOND in body


def test_the_reading_view_without_marks_is_unchanged(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _media, run_id, _ids = _seed(session)
    html = _read(_client(session_factory), run_id)
    assert FIRST in html and "Words you left out" not in html
    assert "Reviewed downloads leave out" not in html


def test_the_reading_view_menu_mirrors_the_page_filler_toggle(
    session_factory: sessionmaker[Session],
) -> None:
    """One filler control per page (#880): the menu says what the page's toggle
    does and links to the same flip; it renders no checkbox of its own."""
    with session_factory() as session:
        _media, run_id, _ids = _seed(session)
    client = _client(session_factory)
    base = f"/runs/{run_id}/transcript?text=corrected&read=1&timestamps=false"
    off = _menu(client.get(base).text)
    assert "Filler words stay on this page and in every file." in off
    assert f'href="{base.replace("&", "&amp;")}&amp;fillers=drop">Remove filler words</a>' in off
    on = _menu(client.get(base + "&fillers=drop").text)
    assert "data files, other text variants and translations keep them." in on
    assert f'href="{base.replace("&", "&amp;")}">Show filler words</a>' in on
    for menu in (off, on):
        assert 'type="checkbox"' not in menu and "data-filler-link" not in menu


def test_the_editor_filler_switch_is_inert_without_javascript(
    session_factory: sessionmaker[Session],
) -> None:
    """#880: the switch renders hidden and disabled (the island reveals it), off,
    and marks exactly the reviewed reading .txt, both Markdown copies and
    "Read on screen" as the links it rewrites."""
    with session_factory() as session:
        media_id, run_id, _ids = _seed(session)
    menu = _menu(_editor(_client(session_factory), media_id))
    assert '<div class="export-fillers text-sm" id="export-fillers" hidden>' in menu
    assert (
        '<input type="checkbox" id="export-fillers-switch" autocomplete="off"'
        ' aria-describedby="export-fillers-note" disabled>'
    ) in menu
    assert "fillers=drop" not in menu
    marked = sorted(
        link.replace("&amp;", "&")
        for link in re.findall(r'<a href="([^"]+)"[^>]*\bdata-filler-link\b', menu)
    )
    assert marked == sorted([
        f"/runs/{run_id}/transcript?read=1&timestamps=false",
        f"/review/{run_id}/export.txt?text=corrected&style=reading&marks=apply",
        f"/review/{run_id}/export.md?text=corrected&timestamps=false&marks=apply",
        f"/review/{run_id}/export.md?text=corrected&marks=apply",
    ])
    # Each one the switch can produce downloads, with fillers gone.
    client = _client(session_factory)
    for link in (link for link in marked if link.startswith("/review/")):
        response = client.get(link + "&fillers=drop")
        assert response.status_code == 200 and "Um" not in response.text, link
        assert "no%20fillers" in response.headers["content-disposition"]


@pytest.mark.parametrize(("fmt", "query", "name"), [
    ("txt", "text=corrected&style=reading", "Morning show - reading.txt"),
    ("txt", "text=corrected&style=reading&fillers=drop", "Morning show - reading, no fillers.txt"),
    ("md", "text=corrected&timestamps=false&fillers=drop", "Morning show - reading, no fillers.md"),
    ("md", "text=corrected&fillers=drop&marks=apply", "Morning show - timed, no fillers.md"),
    ("txt", "text=raw&style=reading&fillers=drop", "Morning show - reading, no fillers (raw).txt"),
    ("srt", "text=corrected&marks=apply", "Morning show.srt"),
])
def test_a_copy_without_fillers_has_its_own_file_name(
    session_factory: sessionmaker[Session], fmt: str, query: str, name: str,
) -> None:
    from urllib.parse import quote

    with session_factory() as session:
        _media, run_id, _ids = _seed(session)
    response = _client(session_factory).get(f"/review/{run_id}/export.{fmt}?{query}")
    assert response.status_code == 200
    assert response.headers["content-disposition"].endswith("''" + quote(name, safe=""))


def test_a_stale_omit_mark_is_named_in_the_menu(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media_id, _run_id = _fitting_and_stale(session)
    client = _client(session_factory)
    html = _editor(client, media_id)
    menu = " ".join(_menu(html).split())
    assert "Reviewed downloads leave out 1 word you marked." in menu
    assert (
        "1 word you marked no longer matches its line, so it is left in."
        " Press Clear on that line, then mark the word again."
    ) in menu
    # The menu's own links download without a 409.
    for link in _menu_links(html):
        if "marks=apply" in link:
            assert client.get(link.replace("&amp;", "&")).status_code == 200


# ------------------------------------------------------------------ timing and combinations


def _json_line(text: str, index: int = 0) -> dict[str, object]:
    import json

    line: dict[str, object] = json.loads(text)[index]
    return line


def test_edge_omits_narrow_every_format_to_the_kept_words(
    session_factory: sessionmaker[Session],
) -> None:
    """Leaving out a line's first and last words moves its times to the kept
    words in every format, as the Markdown with times already did."""
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 0, WordMarkAction.OMIT)  # "Um," 0-1 s
        mark(session, run_id, first, 4, WordMarkAction.OMIT)  # "now." 4-5 s
    client = _client(session_factory)

    def get(fmt: str, query: str) -> str:
        response = client.get(f"/review/{run_id}/export.{fmt}?{query}&marks=apply")
        assert response.status_code == 200
        return response.text

    line = _json_line(get("json", "text=corrected"))
    assert (line["start_seconds"], line["end_seconds"]) == (1.0, 4.0)
    assert "00:00:01,000 --> 00:00:04,000" in get("srt", "text=corrected")
    assert "00:00:01.000 --> 00:00:04.000" in get("vtt", "text=corrected")
    assert get("txt", "text=corrected&style=clock").startswith("[0:01] Voice 1:")
    assert get("txt", "text=corrected").startswith("[     1.00      4.00] Voice 1:")
    assert "00:01" in get("md", "text=corrected").split("Voice 1")[0]
    # The second line, untouched, keeps its own times.
    assert _json_line(get("json", "text=corrected"), 1)["start_seconds"] == 6.0


def test_a_middle_omit_keeps_the_line_times(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 2, WordMarkAction.OMIT)
    client = _client(session_factory)
    plain = _json_line(client.get(f"/review/{run_id}/export.json").text)
    marked = _json_line(client.get(f"/review/{run_id}/export.json?marks=apply").text)
    assert (marked["start_seconds"], marked["end_seconds"]) == (
        plain["start_seconds"], plain["end_seconds"],
    )
    assert marked["text"] != plain["text"]


@pytest.mark.parametrize("ruled", [False, True])
def test_a_split_piece_times_like_the_turns_export(
    session_factory: sessionmaker[Session], ruled: bool,
) -> None:
    """A split piece is timed as the turns exports time it (#901): an unruled
    piece is projected word by word, so omitting its first word moves its start
    to the next kept word, as on a whole line; a ruled piece is one coarse unit
    and keeps its own interval."""
    from voxint.adjudication.ledger import record_decision
    from voxint.adjudication.splits import record_split
    from voxint.db.models import Decision, Speaker

    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        parent = session.get(TranscriptSegment, first)
        assert parent is not None
        record_split(session, parent=parent, word_index=2, operator="test")
        if ruled:
            speaker = Speaker(display_name="Piece Owner")
            session.add(speaker)
            session.flush()
            record_decision(
                session, pipeline_run_id=run_id, diarization_label="SPEAKER_00",
                transcript_segment_id=first, decision=Decision.ASSIGN,
                speaker_id=speaker.id, operator="test", idempotency_key=str(uuid.uuid4()),
                start_word_index=2, end_word_index=len(FIRST.split()),
            )
        session.commit()
        mark(session, run_id, first, 2, WordMarkAction.OMIT)  # "we", first word of piece 2
    client = _client(session_factory)
    plain = client.get(f"/review/{run_id}/export.json").text
    marked = client.get(f"/review/{run_id}/export.json?marks=apply").text
    assert "we start" in plain and "we start" not in marked
    assert _json_line(plain, 1)["start_seconds"] == 2.0
    assert _json_line(marked, 1)["start_seconds"] == (2.0 if ruled else 3.0)


def test_marks_apply_with_repeats_drop(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media = MediaItem(source_path=f"shows/{uuid.uuid4().hex}/r.wav", duration_seconds=9)
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        body = "So we go to the the store."
        words = body.split()
        segment = TranscriptSegment(
            pipeline_run_id=run.id, segment_index=0, start_seconds=0.0,
            end_seconds=float(len(words)), raw_text=body, diarization_label="S0",
            words=[{"word": (" " if i else "") + w, "start": float(i), "end": i + 1.0}
                   for i, w in enumerate(words)],
        )
        session.add(segment)
        session.add(DiarizationTurn(pipeline_run_id=run.id, turn_index=0, start_seconds=0.0,
                                    end_seconds=float(len(words)), label="S0",
                                    skip_reason="synthetic"))
        session.commit()
        run_id, segment_id = run.id, segment.id
        mark(session, run_id, segment_id, 0, WordMarkAction.OMIT)
    response = _client(session_factory).get(
        f"/review/{run_id}/export.txt?style=turns&timestamps=false&repeats=drop&marks=apply",
    )
    assert response.status_code == 200
    assert response.text == "S0: We go to the store.\n"


def test_marks_apply_on_the_raw_text(session_factory: sessionmaker[Session]) -> None:
    """A direct ``text=raw`` link applies marks the raw words still place."""
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    response = _client(session_factory).get(f"/review/{run_id}/export.srt?text=raw&marks=apply")
    assert response.status_code == 200
    assert "Um, we start now." in response.text


def test_menu_facts_count_marks_only_when_asked(session_factory: sessionmaker[Session]) -> None:
    """Mark counts cost a query, so only the menus that show them (the editor and,
    since #880, the reading view) ask for them."""
    from voxint.adjudication.turns import load_turn_inputs, project_turns
    from voxint.api.export_menu import export_menu_facts

    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
        run = session.get(PipelineRun, run_id)
        assert run is not None
        states, spans, emissions = load_turn_inputs(session, run_id)
        turns = project_turns(emissions, spans, states, text=TranscriptText.CORRECTED)
        assert export_menu_facts(session, run, emissions, turns).marked_omits == 0
        counted = export_menu_facts(session, run, emissions, turns, count_marks=True)
        assert (counted.marked_omits, counted.stale_omits) == (1, 0)


def test_a_line_left_with_only_punctuation_drops_in_every_layout(
    session_factory: sessionmaker[Session],
) -> None:
    """Turn and segment layouts agree: words gone, leftover dots do not survive."""
    with session_factory() as session:
        media = MediaItem(source_path=f"shows/{uuid.uuid4().hex}/p.wav", duration_seconds=9)
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        ids = []
        for index, (label, body, words) in enumerate([
            ("SPEAKER_00", "Hello there.", ["Hello", " there."]),
            ("SPEAKER_01", "Okay ...", ["Okay", " ..."]),
        ]):
            segment = TranscriptSegment(
                pipeline_run_id=run.id, segment_index=index, start_seconds=index * 3.0,
                end_seconds=index * 3.0 + 2, raw_text=body, diarization_label=label,
                words=[{"word": w, "start": index * 3.0 + i, "end": index * 3.0 + i + 1}
                       for i, w in enumerate(words)],
            )
            session.add(segment)
            session.add(DiarizationTurn(pipeline_run_id=run.id, turn_index=index,
                                        start_seconds=index * 3.0, end_seconds=index * 3.0 + 2,
                                        label=label, skip_reason="synthetic"))
            session.flush()
            ids.append(segment.id)
        session.commit()
        run_id = run.id
        mark(session, run_id, ids[1], 0, WordMarkAction.OMIT)
    client = _client(session_factory)
    for fmt, query in MENU_TEXT_LINKS:
        body = client.get(f"/review/{run_id}/export.{fmt}?{query}&marks=apply").text
        assert "..." not in body and "Voice 2" not in body, (fmt, query)
        assert "Hello there." in body


# ------------------------------------------------------------------ invariants (delta review)


def _seed_variants(session: Session, variant: str) -> uuid.UUID:
    """The stale fixture, plus a split piece or a whole-line speaker ruling."""
    from voxint.adjudication.ledger import record_decision
    from voxint.adjudication.splits import record_split
    from voxint.db.models import Decision, Speaker

    _media, run_id = _fitting_and_stale(session)
    first = session.scalars(
        select(TranscriptSegment).where(TranscriptSegment.pipeline_run_id == run_id)
        .order_by(TranscriptSegment.segment_index)
    ).first()
    assert first is not None
    if variant == "split":
        record_split(session, parent=first, word_index=3, operator="test")
    elif variant == "override":
        ada = Speaker(display_name="Ada")
        session.add(ada)
        session.flush()
        record_decision(
            session, pipeline_run_id=run_id, diarization_label="SPEAKER_00",
            transcript_segment_id=first.id, decision=Decision.ASSIGN, speaker_id=ada.id,
            operator="test", idempotency_key=str(uuid.uuid4()),
        )
    session.commit()
    return run_id


@pytest.mark.parametrize("variant", ["plain", "split", "override"])
def test_the_menu_and_every_download_agree_on_which_marks_fit(
    session_factory: sessionmaker[Session], variant: str,
) -> None:
    """D1: the turn layouts decide placement from the projected pieces, the
    segment layouts and the menu's stale count from the emission anchors. The
    two sets must be the same, or a download would leave out a word the menu
    calls "left in"."""
    from voxint.adjudication.turns import load_turn_inputs, project_turns
    from voxint.api.export_menu import export_menu_facts
    from voxint.export.service import omit_marks, placed_keys

    with session_factory() as session:
        run_id = _seed_variants(session, variant)
        run = session.get(PipelineRun, run_id)
        assert run is not None
        states, spans, emissions = load_turn_inputs(session, run_id)
        turns = project_turns(emissions, spans, states, text=TranscriptText.CORRECTED)
        in_pieces = {
            (a.segment_id, a.token_start, a.token_end)
            for turn in turns for piece in turn.pieces for a in piece.anchors
        }
        assert in_pieces == placed_keys(emissions, TranscriptText.CORRECTED)
        omits = omit_marks(session, run_id)
        facts = export_menu_facts(session, run, emissions, turns, count_marks=True)
        assert facts.stale_omits == len(omits.keys() - in_pieces) == 1
        assert facts.marked_omits == len(omits.keys() & in_pieces)


@pytest.mark.parametrize("variant", ["plain", "split", "override"])
def test_every_word_anchor_has_its_word_unit_time(
    session_factory: sessionmaker[Session], variant: str,
) -> None:
    """D3: the edge-time narrowing reads a word unit's time by the anchor's
    token range. Pin that every anchor of a word-timed line has one."""
    from voxint.adjudication.attribution import walk_attributions
    from voxint.adjudication.turns import emission_anchors, word_unit_times

    with session_factory() as session:
        run_id = _seed_variants(session, variant)
        timed = 0
        for emission in walk_attributions(session, run_id):
            times = word_unit_times(emission)
            if not times:
                continue
            timed += 1
            for text in TranscriptText:
                for anchor in emission_anchors(emission, text=text).anchors:
                    assert (anchor.token_start, anchor.token_end) in times
        assert timed >= 1


def test_a_missing_word_time_is_a_clear_error() -> None:
    from voxint.export.service import kept_word_time

    with pytest.raises(RuntimeError, match="no word timing for tokens 2-3"):
        kept_word_time({(0, 1): (0.0, 1.0)}, (2, 3))


def test_a_viewer_menu_gives_no_editing_advice(
    session_factory: sessionmaker[Session], tmp_path: Path,
) -> None:
    """D2: a read-only viewer has no Clear button and marks nothing, so the
    notes say what the files hold and nothing else."""
    from tests.integration.test_editor_ux_batch3 import _viewer_client

    with session_factory() as session:
        media_id, _run_id = _fitting_and_stale(session)
    menu = " ".join(_menu(_editor(_viewer_client(session_factory, tmp_path), media_id)).split())
    assert "Reviewed downloads leave out 1 marked word." in menu
    assert "1 marked word no longer matches its line, so it is left in." in menu
    assert "Press Clear" not in menu and "you marked" not in menu
    assert 'data-can-edit="false"' in menu


# ------------------------------------------------------------------ review M1-M3 (#880)


@pytest.mark.parametrize(("fmt", "query"), [
    ("txt", "text=corrected&style=reading"),
    ("md", "text=corrected&timestamps=false"),
    ("md", "text=corrected"),
])
def test_the_filler_switch_skips_a_stale_mark(
    session_factory: sessionmaker[Session], fmt: str, query: str,
) -> None:
    """The console's filler links send ``fillers=drop&marks=apply``; a mark the
    text cannot place is skipped (its word left in, as the stale note says),
    not a 409. ``fillers=drop`` alone still refuses (pinned above)."""
    with session_factory() as session:
        _media, run_id = _fitting_and_stale(session)
    client = _client(session_factory)
    response = client.get(f"/review/{run_id}/export.{fmt}?{query}&fillers=drop&marks=apply")
    assert response.status_code == 200, response.text
    body = " ".join(response.text.split())
    assert "basically" not in body and "Um" not in body
    assert STALE_SECOND in body


def test_the_reading_view_with_fillers_on_skips_a_stale_mark(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _media, run_id = _fitting_and_stale(session)
    response = _client(session_factory).get(
        f"/runs/{run_id}/transcript?read=1&text=corrected&timestamps=false&fillers=drop"
    )
    assert response.status_code == 200
    body = " ".join(response.text.split('<div class="read-mode">', 1)[1].split())
    assert "basically" not in body and STALE_SECOND in body
    # Every filler-capable link in its menu downloads too.
    for link in _menu_links(response.text):
        if "fillers=drop" in link and "/review/" in link:
            assert _client(session_factory).get(link.replace("&amp;", "&")).status_code == 200


def test_the_reading_view_raw_and_enhanced_links_take_no_filters(
    session_factory: sessionmaker[Session],
) -> None:
    """Raw and enhanced are the words as transcribed, in both menus: no marks
    and no filler or repeat filter on their links."""
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    client = _client(session_factory)
    url = (
        f"/runs/{run_id}/transcript?read=1&text=corrected&timestamps=false"
        "&fillers=drop&repeats=drop"
    )
    links = _menu_links(client.get(url).text)
    variant = [link for link in links if "text=raw" in link or "text=enhanced" in link]
    assert variant
    assert not [link for link in variant if "fillers=" in link or "repeats=" in link
                or "marks=" in link]
    raw = client.get(f"/review/{run_id}/export.txt?text=raw&style=reading")
    assert "basically" in raw.text and "Um" in raw.text


@pytest.mark.parametrize("fillers", ["", "&fillers=drop"])
def test_the_raw_reading_view_shows_marked_words(
    session_factory: sessionmaker[Session], fillers: str,
) -> None:
    """Omit marks apply to the reviewed text only (#880): the raw page shows the
    marked word, as the raw downloads do; its filler toggle still works."""
    with session_factory() as session:
        _media, run_id, (first, _second) = _seed(session)
        mark(session, run_id, first, 1, WordMarkAction.OMIT)
    response = _client(session_factory).get(
        f"/runs/{run_id}/transcript?read=1&text=raw&timestamps=false{fillers}"
    )
    assert response.status_code == 200
    body = response.text.split('<div class="read-mode">', 1)[1]
    assert "asically" in body
    assert ("Um" in body) is (not fillers)
    assert "Words you left out" not in response.text


def test_the_reading_view_stale_note_points_to_the_editor(
    session_factory: sessionmaker[Session],
) -> None:
    """The reading view has no Clear button, so its stale note sends the
    operator to the editor; the editor keeps its own wording."""
    with session_factory() as session:
        media_id, run_id = _fitting_and_stale(session)
    client = _client(session_factory)
    read = " ".join(_menu(_read(client, run_id)).split())
    assert (
        "1 word you marked no longer matches its line, so it is left in."
        f' <a href="/media/{media_id}/editor?run={run_id}">Open the editor</a>,'
        " press Clear on that line, then mark the word again."
    ) in read
    editor = " ".join(_menu(_editor(client, media_id)).split())
    assert (
        "1 word you marked no longer matches its line, so it is left in."
        " Press Clear on that line, then mark the word again."
    ) in editor
    assert "Open the editor" not in editor
