"""The console and the server word a missing voice sample the same (#880).

The voice card says why a voice can't be saved as a new person before a name
is typed (frontend/src/lib/sample-problems.ts); the naming refusal says the
same thing after (voxint.speakers.sample_problems). Both key on the same codes.
A drift would show the operator two different reasons for one voice.
"""

import re
from pathlib import Path

from voxint.speakers.sample_problems import NAMING_REFUSAL_TAIL, SAMPLE_PROBLEM_TEXT

FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib" / "sample-problems.ts"


def _frontend_texts() -> dict[str, str]:
    source = FRONTEND.read_text(encoding="utf-8")
    block = source[source.index("SAMPLE_PROBLEM_TEXT") :]
    block = block[: block.index("};")]
    return dict(re.findall(r'^\s+(\w+): "([^"]*)",$', block, flags=re.MULTILINE))


def test_every_code_reads_the_same_on_both_sides() -> None:
    assert _frontend_texts() == SAMPLE_PROBLEM_TEXT


def test_the_card_note_says_what_the_refusal_says() -> None:
    # The card's note continues with the refusal's own consequence clause.
    source = FRONTEND.read_text(encoding="utf-8")
    assert "This voice can't be saved as a new person, so choose" in source
    assert NAMING_REFUSAL_TAIL.startswith("This voice can't be saved as a new person, so choose")
