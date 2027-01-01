"""Pin how a system cut is told from an operator cut (plan 2026-12-31-09-54, slice 2).

A cut's provenance is its ``operator`` column: ``system:voice_cuts`` for the
automatic voice cuts, the operator's username otherwise. A username can never
contain ``:``, so no operator can pass for the system. The key a cut was written
under says which writer made it: ``voice-cut:`` for the pipeline, ``unjoin:``
for a join's undo (which keeps the original ``operator``), and ``split-join:``
and ``undo:`` for the rulings a join and its undo append. Client split and join
nonces in any of those key spaces are refused, so a client key can never pass
for one of those writes.
"""

import uuid

import pytest

from voxint.adjudication.split_join import RESERVED_KEY_PREFIXES
from voxint.adjudication.splits import (
    SYSTEM_CUT_OPERATOR,
    VOICE_CUT_KEY_PREFIX,
    is_system_cut,
    voice_cut_key,
)
from voxint.adjudication.undo import undo_key
from voxint.users import create_user


def test_system_cut_operator_is_in_the_system_namespace() -> None:
    assert SYSTEM_CUT_OPERATOR == "system:voice_cuts"
    assert is_system_cut(SYSTEM_CUT_OPERATOR)
    assert not is_system_cut("reviewer")
    assert not is_system_cut("system:auto_enroll")


def test_reserved_prefixes_cover_every_server_written_key_space() -> None:
    assert set(RESERVED_KEY_PREFIXES) == {"voice-cut:", "split-join:", "unjoin:", "undo:"}
    assert VOICE_CUT_KEY_PREFIX in RESERVED_KEY_PREFIXES
    assert undo_key(uuid.uuid4()).startswith(RESERVED_KEY_PREFIXES)


def test_voice_cut_key_is_deterministic_and_reserved() -> None:
    run, seg = uuid.uuid4(), uuid.uuid4()
    key = voice_cut_key(run, seg, 7, cycle=2)
    assert key == f"voice-cut:v1:{run}:{seg}:7:c2"
    assert key == voice_cut_key(run, seg, 7, cycle=2)
    assert key.startswith(RESERVED_KEY_PREFIXES)


def test_no_username_can_pass_for_the_system() -> None:
    with pytest.raises(
        ValueError,
        match="Usernames can use lowercase letters, digits, dots, dashes and underscores",
    ):
        create_user(None, username=SYSTEM_CUT_OPERATOR, password="x" * 32)  # type: ignore[arg-type]
