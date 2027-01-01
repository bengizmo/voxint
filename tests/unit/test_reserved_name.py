"""Names shaped like "Voice 3" are kept for voices Voxint saved by itself (#935)."""

from __future__ import annotations

import pytest

from voxint.adjudication.naming import RESERVED_NAME_TEXT, NamingError, refuse_reserved_name


@pytest.mark.parametrize("name", ["Voice 1", "Voice 3", "Voice 40", "Voice 0012"])
def test_the_placeholder_shape_is_refused(name: str) -> None:
    with pytest.raises(NamingError) as refused:
        refuse_reserved_name(name)
    assert str(refused.value) == RESERVED_NAME_TEXT


@pytest.mark.parametrize(
    "name", ["Anna", "Voice", "Voice 3b", "Voice 3 Smith", "voice 3", "Voice of God", "Voice  3"]
)
def test_other_names_pass(name: str) -> None:
    refuse_reserved_name(name)


def test_the_copy() -> None:
    assert RESERVED_NAME_TEXT == 'Names like "Voice 3" are kept for voices Voxint saved by itself.'
