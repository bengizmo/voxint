"""Which voices in a run have no voice sample to save as a new person (#880).

Naming a voice as a new person stores a voice sample: the centroid of its
eligible turns (:func:`voxint.speakers.matching.centroid_for_label`). A voice
with no such centroid can still be given to someone already named, but it
can't become a new person. This module says which voices those are, and why,
with one code per voice, so the console can say so before the operator types
a name and a refusal can name the real cause.

The test is the enrollment's own: :func:`eligible_label_vectors` and
:func:`label_centroid` with the same gates, so a voice listed here is exactly
one whose enrollment would raise ``NoSpeakerAudioError``. Reads only.

Codes, and the plain sentence each one stands for (the console shows the
same words, pinned by ``tests/contracts/test_sample_problem_copy.py``):

- ``too_short``: every turn was too short for the voice model to sample.
- ``noisy``: every turn had too much background noise to sample.
- ``short_or_noisy``: every turn was one or the other.
- ``overlapped``: every turn was sampled, and every one overlaps someone
  else's speech past the matching gate, so no clean sample is left.
- ``no_samples_in_recording``: no turn in the whole recording was sampled, and
  this voice's turns carry a skip reason the embedder never sends. The
  pipeline always embeds every turn (``diarize_embed``) and the titanet
  client accepts only ``too_short`` and ``low_snr``, so a real run gets one of
  the codes above instead; this one covers seeded or hand-made data, such as
  the browser lane's seeds.
- ``no_sample``: this voice has no sample for a mix of reasons, or for a skip
  reason this version doesn't know.
- ``unusable``: the samples exist but cancel out (a zero centroid), or mix
  two embedding spaces.
"""

import uuid
from collections import defaultdict

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.db.models import DiarizationTurn
from voxint.speakers.matching import MatchingGates, eligible_label_vectors, label_centroid

# The titanet service's skip reasons (voxint.clients.embed validates them).
_SKIP_TOO_SHORT = "too_short"
_SKIP_LOW_SNR = "low_snr"

# Each code's plain reason, written about one voice. The console's card note
# and the naming refusal both start with it.
SAMPLE_PROBLEM_TEXT: dict[str, str] = {
    "too_short": "Every turn of this voice is too short to take a voice sample from.",
    "noisy": "Every turn of this voice has too much background noise to take a voice sample from.",
    "short_or_noisy": (
        "Every turn of this voice is too short or too noisy to take a voice sample from."
    ),
    "overlapped": (
        "Every turn of this voice overlaps someone else's speech, so Voxint has no "
        "clean sample of it."
    ),
    "no_samples_in_recording": "Voxint took no voice samples from this recording.",
    "no_sample": "Voxint has no voice sample of this voice.",
    "unusable": "Voxint couldn't get a usable voice sample from this voice.",
}

# What the operator can do instead; the console's card note ends the same way.
NAMING_REFUSAL_TAIL = (
    "This voice can't be saved as a new person, so choose someone already named instead."
)

# The merge's refusal when no merged voice has a sample (#880): the voices are
# several, so the per-voice reasons don't read; this says the shared outcome.
MERGE_NO_SAMPLE_TEXT = (
    "None of these voices has a voice sample Voxint can save as a new person. "
    "Choose someone already named under \u201cWho are they?\u201d instead."
)
MERGE_NO_SAMPLES_IN_RECORDING_TEXT = (
    "Voxint took no voice samples from this recording, so these voices can't be "
    "saved as a new person. Choose someone already named under \u201cWho are they?\u201d "
    "instead."
)


def naming_refusal_text(code: str) -> str:
    """The refusal for naming one voice as a new person, in plain words."""
    reason = SAMPLE_PROBLEM_TEXT.get(code, SAMPLE_PROBLEM_TEXT["no_sample"])
    return f"{reason} {NAMING_REFUSAL_TAIL}"


def merge_refusal_text(codes: list[str]) -> str:
    """The merge's refusal when none of the merged voices has a sample."""
    if codes and all(code == "no_samples_in_recording" for code in codes):
        return MERGE_NO_SAMPLES_IN_RECORDING_TEXT
    return MERGE_NO_SAMPLE_TEXT


def voice_sample_problems(
    session: Session,
    run_id: uuid.UUID,
    gates: MatchingGates,
    eligible: dict[str, tuple[str, list[tuple[np.ndarray, float]]]] | None = None,
) -> dict[str, str]:
    """Each voice of the run that has no voice sample, with its code.

    A voice absent from the result has one: naming it as a new person can
    store a sample. Same eligibility and centroid as the enrollment.
    *eligible* is the run's :func:`eligible_label_vectors`, when the caller
    already has it."""
    if eligible is None:
        eligible = eligible_label_vectors(session, run_id, gates)
    sampled = {
        label
        for label, (_space, entries) in eligible.items()
        if entries and label_centroid(entries, gates.turn_weight_cap_seconds) is not None
    }
    rows = session.execute(
        select(
            DiarizationTurn.label,
            DiarizationTurn.skip_reason,
            DiarizationTurn.embedding.is_not(None),
            DiarizationTurn.start_seconds,
            DiarizationTurn.end_seconds,
            DiarizationTurn.overlap_seconds,
        ).where(DiarizationTurn.pipeline_run_id == run_id)
    ).all()
    skips: dict[str, set[str | None]] = defaultdict(set)
    embedded: dict[str, int] = defaultdict(int)
    # Sampled turns within the overlap gate (matching's own test).
    clean: dict[str, int] = defaultdict(int)
    labels: set[str] = set()
    for label, skip_reason, has_embedding, start, end, overlap in rows:
        labels.add(label)
        if has_embedding:
            embedded[label] += 1
            duration = end - start
            if duration > 0 and overlap / duration <= gates.max_overlap_ratio:
                clean[label] += 1
        else:
            skips[label].add(skip_reason)
    run_sampled = any(embedded.values())
    problems: dict[str, str] = {}
    for label in sorted(labels - sampled):
        if embedded[label] > 0:
            # Sampled turns exist but none passed: the overlap gate, or
            # vectors that cancel out or mix spaces.
            if clean[label] > 0:
                problems[label] = "unusable"
            elif skips[label]:
                # Some turns skipped, the sampled ones overlapped: neither
                # one-cause sentence is true (review L1).
                problems[label] = "no_sample"
            else:
                problems[label] = "overlapped"
            continue
        reasons = skips[label]
        if reasons == {_SKIP_TOO_SHORT}:
            problems[label] = "too_short"
        elif reasons == {_SKIP_LOW_SNR}:
            problems[label] = "noisy"
        elif reasons == {_SKIP_TOO_SHORT, _SKIP_LOW_SNR}:
            problems[label] = "short_or_noisy"
        elif not run_sampled:
            problems[label] = "no_samples_in_recording"
        else:
            problems[label] = "no_sample"
    return problems
