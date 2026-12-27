"""Phone layouts (#872): wide tables stack into cards and terminal commands
wrap below about 600px, so nothing is pushed off a 390px screen.

The layout itself was checked in a browser at 390x844 (no page wider than the
screen, every Review/Open link on screen); these tests pin the pieces that make
it work so a template edit cannot silently drop them."""

import re
from pathlib import Path
from types import SimpleNamespace

from voxint.api.app import templates

_TEMPLATES = Path(__file__).resolve().parents[2] / "src/voxint/api/templates"


def _phone_css() -> str:
    css = (_TEMPLATES / "base.html").read_text()
    blocks = re.findall(r"@media \(max-width: 37\.5rem\) \{(.*?)\n    \}", css, flags=re.DOTALL)
    return "\n".join(blocks)


def test_phone_css_stacks_tables_and_wraps_commands() -> None:
    css = _phone_css()
    assert ".grid-table.gt-stack { display: block;" in css
    assert ".grid-table.gt-stack .gt-header { display: none; }" in css
    assert ".grid-table.gt-stack .gt-row:not([hidden]) { display: flex;" in css
    assert ".component-row { flex-wrap: wrap; }" in css
    assert ".filter-tabs { flex-wrap: wrap; }" in css


def test_phone_css_shows_the_select_all_and_the_cell_labels() -> None:
    """The header row is hidden on phones, so what it carried moves into the
    cards: a phone-only Select all, and a label on cells whose bare value
    would not say what it is."""
    css = _phone_css()
    assert ".gt-phone-only { display: inline-flex; }" in css
    assert (
        '.grid-table.gt-stack .gt-row > [data-label]::before { content: attr(data-label) ": ";'
        in css
    )
    whole = (_TEMPLATES / "base.html").read_text()
    assert ".gt-phone-only { display: none; }" in whole


def test_runs_rows_label_took_and_created() -> None:
    row = (_TEMPLATES / "legacy_runs/_run_row.html").read_text()
    assert 'data-label="Took"' in row
    assert 'data-label="Created"' in row


def test_media_and_runs_tables_opt_in_to_stacking() -> None:
    media = (_TEMPLATES / "media/media.html").read_text()
    assert media.count('class="grid-table gt-stack media-grid"') == 2
    runs = (_TEMPLATES / "legacy_runs/runs.html").read_text()
    assert 'class="grid-table gt-stack"' in runs and 'aria-label="Runs"' in runs
    assert 'class="gt-primary"' in (_TEMPLATES / "legacy_runs/_run_row.html").read_text()
    assert (_TEMPLATES / "media/_results.html").read_text().count("gt-primary") == 4


def test_terminal_hint_renders_as_a_wrapping_command() -> None:
    row = SimpleNamespace(
        key="whisper", dot="warn", label="Transcriber", state_text="unreachable",
        is_model_service=True, controllable=False, state=None,
        terminal_hint="docker compose restart whisper", action_url=None,
    )
    html = templates.env.get_template("settings/_service_row.html").render(c=row)
    assert '<span class="oc-muted cr-hint"' in html
    assert "docker compose restart whisper" in html
    assert ".component-row .cr-hint { white-space: normal; overflow-wrap: anywhere;" in (
        _TEMPLATES / "base.html"
    ).read_text()


def test_restart_menu_cannot_widen_the_run_page() -> None:
    """Browser lane F1 (#872): the restart <select> sized to its longest
    option and made the run page 498 px wide at 390. It is capped to its row,
    and fills the row on phones."""
    body = (_TEMPLATES / "legacy_runs/_run_detail_body.html").read_text()
    assert 'id="restart-stage" class="restart-stage-select"' in body
    whole = (_TEMPLATES / "base.html").read_text()
    assert ".restart-stage-select { max-width: 100%; min-width: 0;" in whole
    assert ".restart-stage-select { flex: 1 1 100%; width: 100%; }" in _phone_css()


def test_stacked_editor_puts_the_voice_cards_above_the_transcript() -> None:
    """#880: in one column the speaker rail comes first, or a long recording
    puts the cards that need naming screens below the transcript. Start
    reviewing goes to the first card at the same width, so the editor's media
    query must match the stylesheet's."""
    css = (_TEMPLATES / "base.html").read_text()
    stacked = re.search(
        r"@media \(max-width: 48rem\) \{ (\.me-layout \{.*?\}) \}\n", css, re.DOTALL
    )
    assert stacked is not None
    assert ".me-layout { grid-template-columns: 1fr; }" in stacked.group(1)
    assert ".me-layout > .lib-sidebar:has(#rail-needs-you) { order: -1; }" in stacked.group(1)
    components = Path(__file__).resolve().parents[2] / "frontend/src/components"
    stacked_query = (components.parent / "lib/stacked-layout.ts").read_text()
    assert 'export const STACKED_EDITOR_QUERY = "(max-width: 48rem)";' in stacked_query
    # The rule targets the rail's root class and its "needs you" heading id.
    rail = (components / "SpeakerRail.tsx").read_text()
    assert 'className="lib-sidebar"' in rail
    assert 'id="rail-needs-you"' in rail
