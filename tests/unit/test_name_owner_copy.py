"""A taken name's owner, described in plain words (#880 review point b)."""

import datetime as dt
import uuid

from voxint.db.models import Speaker
from voxint.speakers.roster import describe_name_owner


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
