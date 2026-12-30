"""Pure rules of the in-recording "same voice?" suggestion (slice 9)."""

import uuid
from dataclasses import dataclass

import numpy as np

from voxint.adjudication.resolver import Resolution
from voxint.speakers.same_voice import SameVoice, label_centroids, same_voice_suggestions

SPACE = "titanet-large-v2"


@dataclass(frozen=True)
class _State:
    label: str
    resolution: Resolution
    speaker_id: uuid.UUID | None = None
    total_seconds: float = 10.0


def _vec(cos: float) -> np.ndarray:
    """A unit vector at cosine *cos* to the first axis."""
    return np.array([cos, float(np.sqrt(1 - cos**2)), 0.0])


AXIS = np.array([1.0, 0.0, 0.0])
VOICE = uuid.uuid4()


def test_an_open_label_near_a_settled_one_is_offered_that_speaker() -> None:
    found = same_voice_suggestions(
        {"S0": (SPACE, AXIS), "S1": (SPACE, _vec(0.65))},
        [_State("S0", Resolution.AUTO_ENROLL, VOICE), _State("S1", Resolution.UNRESOLVED)],
        0.60,
    )
    assert found == {"S1": SameVoice("S0", VOICE, found["S1"].similarity)}
    assert abs(found["S1"].similarity - 0.65) < 1e-9


def test_below_the_floor_nothing_is_offered() -> None:
    assert same_voice_suggestions(
        {"S0": (SPACE, AXIS), "S1": (SPACE, _vec(0.59))},
        [_State("S0", Resolution.HUMAN_ASSIGN, VOICE), _State("S1", Resolution.UNRESOLVED)],
        0.60,
    ) == {}


def test_settled_pairs_and_not_a_person_are_never_offered() -> None:
    near = {"S0": (SPACE, AXIS), "S1": (SPACE, _vec(0.9))}
    for a, b in [
        (Resolution.HUMAN_ASSIGN, Resolution.AUTO_ENROLL),
        (Resolution.HUMAN_EXCLUDE, Resolution.UNRESOLVED),
        (Resolution.HUMAN_UNKNOWN, Resolution.UNRESOLVED),
    ]:
        assert same_voice_suggestions(
            near, [_State("S0", a, VOICE), _State("S1", b)], 0.60
        ) == {}, (a, b)


def test_two_open_labels_the_one_with_less_speech_carries_it() -> None:
    found = same_voice_suggestions(
        {"S0": (SPACE, AXIS), "S1": (SPACE, _vec(0.7))},
        [
            _State("S0", Resolution.UNRESOLVED, total_seconds=5.0),
            _State("S1", Resolution.UNRESOLVED, total_seconds=40.0),
        ],
        0.60,
    )
    assert list(found) == ["S0"]
    assert found["S0"].partner == "S1"
    assert found["S0"].speaker_id is None


def test_the_closest_voice_wins_and_spaces_never_mix() -> None:
    other = uuid.uuid4()
    found = same_voice_suggestions(
        {
            "S0": (SPACE, AXIS),
            "S1": (SPACE, _vec(0.95)),
            "S2": (SPACE, _vec(0.8)),
            "S3": ("other-space", AXIS),
        },
        [
            _State("S0", Resolution.UNRESOLVED),
            _State("S1", Resolution.HUMAN_ASSIGN, VOICE),
            _State("S2", Resolution.GROUNDED_COSINE, other),
            _State("S3", Resolution.HUMAN_ASSIGN, uuid.uuid4()),
        ],
        0.60,
    )
    assert found["S0"].partner == "S1"
    assert found["S0"].speaker_id == VOICE


def test_a_label_without_a_centroid_is_skipped() -> None:
    from voxint.speakers.matching import MatchingGates

    centroids = label_centroids(
        {
            "S0": (SPACE, [(AXIS, 4.0), (AXIS, 4.0)]),
            "S1": (SPACE, []),
            # One turn: too little to match, so too little to pair.
            "S2": (SPACE, [(AXIS, 20.0)]),
            # Two turns but under the matching floor of 6 s.
            "S3": (SPACE, [(AXIS, 2.0), (AXIS, 2.0)]),
        },
        MatchingGates(),
    )
    assert list(centroids) == ["S0"]


def test_an_archived_partner_is_named_but_offers_no_one() -> None:
    found = same_voice_suggestions(
        {"S0": (SPACE, AXIS), "S1": (SPACE, _vec(0.7))},
        [_State("S0", Resolution.HUMAN_ASSIGN, VOICE), _State("S1", Resolution.UNRESOLVED)],
        0.60,
        frozenset(),
    )
    assert found["S1"].partner == "S0"
    assert found["S1"].speaker_id is None
