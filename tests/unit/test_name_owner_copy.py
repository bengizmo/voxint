"""A taken name's owner, described in plain words (#880 review point b)."""

import datetime as dt
import uuid

from voxint.db.models import Speaker
from voxint.speakers.roster import describe_name_owner, describe_saved_voice


def test_archived_and_merged_owners_read_plainly() -> None:
    archived = Speaker(display_name="Maria Chen", deleted_at=dt.datetime.now(dt.UTC))
    merged = Speaker(display_name="Sam", merged_into_id=uuid.uuid4())
    assert describe_name_owner(archived) == (
        "Maria Chen is archived. Restore them on the Speakers page if this is them, "
        "or choose another name."
    )
    assert describe_name_owner(merged) == (
        "Sam was merged into another person. Choose that person instead, or choose another name."
    )
    for text in (describe_name_owner(archived), describe_name_owner(merged)):
        assert "\u2014" not in text and "'" not in text


def test_a_voice_whose_own_placeholder_is_gone_reads_right() -> None:
    # Delta review D5: "Restore them ... if this is them" read oddly for "Voice 3".
    archived = Speaker(display_name="Voice 3", deleted_at=dt.datetime.now(dt.UTC))
    merged = Speaker(display_name="Voice 3", merged_into_id=uuid.uuid4())
    assert describe_saved_voice(archived) == (
        "This voice was saved as Voice 3, which is archived. Restore Voice 3 on the "
        "Speakers page, then name this voice."
    )
    assert describe_saved_voice(merged) == (
        "This voice was saved as Voice 3, which was merged into another person. "
        "Choose that person for this voice instead."
    )
