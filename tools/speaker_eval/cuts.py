"""Automatic per-speaker lines against the reference (#935 finding 4).

``cuts`` joins the cached transcripts with a cached diarization run, projects
the words exactly as the product does (:func:`project_turns` on an unruled
run), and renders the lines each cut policy would show. Every policy is scored
on the same words with the same label mapping, so the numbers compare:

* ``parent``: today's lines, one per segment, shown under the segment label.
* ``shipped``: :func:`voice_cut_indices` as shipped (the doubts the editor
  flags block a cut; an overlap does not).
* ``no_overlap``: the same rule with every doubt, overlap included, blocking.
* ``smooth``: ``shipped`` with every piece under ``SMOOTH_WORDS`` words or
  ``SMOOTH_SECONDS`` seconds merged into the piece before it (the variant the
  plan rejects; it is measured to show what short replies it loses).
* ``shipped_punct1``, ``shipped_punct2``: ``shipped`` with each cut moved to
  the nearest word boundary within 1 or 2 words that follows a sentence end
  (``.``, ``?`` or ``!``), when the cut does not already follow one.

Cuts are applied as the product applies them: a line whose words are not
splittable (:func:`derive_children` refuses it) stays whole. Each piece is
shown under the label the product credits it to
(:func:`voxint.adjudication.piece_voice.piece_labels` on an unruled run); a
line with no cut keeps its segment label.

Per policy, over words inside the UEM that a reference speaker talks in:

* wrong words: the shown speaker does not map to a reference speaker talking
  longest in the word, overall and per reference speaker (recall);
* lines, lines per minute, and lines holding more than one reference speaker;
* short replies (a run of 1 to ``REPLY_WORDS`` words by one reference speaker
  between other speakers) shown wholly under the right speaker;
* cut precision and recall against the reference's speaker changes inside a
  segment, a cut matching a change within ``slack`` words;
* cuts with an unmapped label on one side, the kind auto-enroll can later show
  as one person on both sides;
* labels and reference speakers with 10 s or more of speech that own no line.

The label mapping is the DER scorer's optimal one-to-one assignment, computed
once per meeting from the turns, never from any policy's lines.
"""

from __future__ import annotations

import itertools
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from tools.speaker_eval.data import RefSegment, Uem
from tools.speaker_eval.lines import _inside, _leaders, _Span, _speaker_time
from tools.speaker_eval.scoring import der

from voxint.adjudication.attribution import Emission
from voxint.adjudication.piece_voice import TurnLookup, piece_labels
from voxint.adjudication.splits import derive_children
from voxint.adjudication.transcript import TranscriptText
from voxint.adjudication.turns import SpeakerDoubt, project_turns, voice_cut_indices
from voxint.adjudication.voice_names import VoiceNames
from voxint.clients.base import DiarizationTurn as TurnResult
from voxint.db.models import TranscriptSegment
from voxint.pipeline.stages.diarize_embed import line_label

POLICIES = ("parent", "shipped", "no_overlap", "smooth", "shipped_punct1", "shipped_punct2")
SENTENCE_ENDS = (".", "?", "!")
SMOOTH_WORDS = 2
SMOOTH_SECONDS = 0.5
REPLY_WORDS = 3
# Replies up to this many words are counted too: the two-speaker set
# (synth2spk.REPLY_WORDS) generates replies of up to 6 words.
LONG_REPLY_WORDS = 6
MATERIAL_SECONDS = 10.0


@dataclass(frozen=True)
class _Word:
    segment: int
    token: int
    start: float
    end: float
    label: str | None
    text: str = ""


@dataclass
class PolicyScore:
    words: int = 0
    wrong: int = 0
    lines: int = 0
    mixed_lines: int = 0
    replies: int = 0
    replies_owned: int = 0
    long_replies: int = 0
    long_replies_owned: int = 0
    cuts: int = 0
    cuts_matched: int = 0
    changes: int = 0
    changes_found: int = 0
    cuts_unmapped_side: int = 0
    material_labels: int = 0
    material_labels_without_line: int = 0
    material_speakers: int = 0
    material_speakers_without_line: int = 0
    minutes: float = 0.0
    per_speaker: dict[str, list[int]] = field(default_factory=dict)

    def add(self, other: PolicyScore) -> None:
        for name in self.__dataclass_fields__:
            if name == "per_speaker":
                continue
            setattr(self, name, getattr(self, name) + getattr(other, name))
        for speaker, (right, total) in other.per_speaker.items():
            mine = self.per_speaker.setdefault(speaker, [0, 0])
            mine[0] += right
            mine[1] += total

    def summary(self) -> dict[str, Any]:
        recalls = {
            s: right / total for s, (right, total) in sorted(self.per_speaker.items()) if total
        }
        return {
            "words": self.words,
            "wrong": self.wrong,
            "error_rate": self.wrong / self.words if self.words else 0.0,
            "lines": self.lines,
            "lines_per_minute": self.lines / self.minutes if self.minutes else 0.0,
            "mixed_line_share": self.mixed_lines / self.lines if self.lines else 0.0,
            "replies": self.replies,
            "reply_owned_share": self.replies_owned / self.replies if self.replies else 0.0,
            "long_replies": self.long_replies,
            "long_reply_owned_share": (
                self.long_replies_owned / self.long_replies if self.long_replies else 0.0
            ),
            "cuts": self.cuts,
            "cut_precision": self.cuts_matched / self.cuts if self.cuts else 0.0,
            "changes_inside_lines": self.changes,
            "change_recall": self.changes_found / self.changes if self.changes else 0.0,
            "cuts_unmapped_side": self.cuts_unmapped_side,
            "material_labels_without_line": self.material_labels_without_line,
            "material_speakers_without_line": self.material_speakers_without_line,
            "worst_speaker_recall": min(recalls.values()) if recalls else 0.0,
            "speaker_recall": recalls,
        }


def smooth(
    cuts: dict[uuid.UUID, tuple[int, ...]],
    words_of: Callable[[uuid.UUID], Sequence[_Word]],
) -> dict[uuid.UUID, tuple[int, ...]]:
    """Merge every short piece into the one before it (the first into the next)."""
    out: dict[uuid.UUID, tuple[int, ...]] = {}
    for seg_id, indices in cuts.items():
        words = words_of(seg_id)
        kept = list(indices)
        changed = True
        while changed and kept:
            changed = False
            for k, piece in enumerate(_pieces(words, kept)):
                n = len(piece)
                secs = piece[-1].end - piece[0].start if piece else 0.0
                if n < SMOOTH_WORDS or secs < SMOOTH_SECONDS:
                    del kept[max(k - 1, 0)]
                    changed = True
                    break
        if kept:
            out[seg_id] = tuple(kept)
    return out


def match_one_to_one(cuts: Sequence[int], changes: Sequence[tuple[int, int]], slack: int) -> int:
    """The largest number of cuts that pair each with a distinct change.

    A change ``(left, right)`` lies between word positions ``left`` and
    ``right``; a cut at ``k`` reaches it when ``left - slack < k <=
    right + slack``. Each change is a window of positions, so a maximum
    matching takes the changes by the end of their window and gives each the
    smallest unused cut inside it.
    """
    windows = sorted((right + slack, left - slack + 1) for left, right in changes)
    free = sorted(cuts)
    used = [False] * len(free)
    matched = 0
    for hi, lo in windows:
        for i, k in enumerate(free):
            if not used[i] and lo <= k <= hi:
                used[i] = True
                matched += 1
                break
    return matched


def _pieces(words: Sequence[_Word], cuts: Sequence[int]) -> list[list[_Word]]:
    bounds = [0, *cuts]
    out: list[list[_Word]] = []
    for k, lo in enumerate(bounds):
        hi = bounds[k + 1] if k + 1 < len(bounds) else None
        out.append([w for w in words if w.token >= lo and (hi is None or w.token < hi)])
    return out


def ends_sentence(text: str) -> bool:
    """Whether a word ends a sentence: its last character before closing quotes
    and brackets is ``.``, ``?`` or ``!``."""
    return text.rstrip().rstrip("\"')]}\u201d\u2019").endswith(SENTENCE_ENDS)


def punct_nudge(
    cuts: dict[uuid.UUID, tuple[int, ...]],
    words_of: Callable[[uuid.UUID], Sequence[_Word]],
    reach: int,
) -> dict[uuid.UUID, tuple[int, ...]]:
    """Move each cut to the nearest boundary within ``reach`` words that follows
    a sentence end, unless it already follows one. Ties go to the earlier
    boundary; two cuts landing on one boundary become one cut.

    ``words_of`` gives a line's timed, anchored word units, the only units a
    cut can start at; an untimed unit is not seen, so its punctuation neither
    attracts a cut nor counts as the word before one."""
    out: dict[uuid.UUID, tuple[int, ...]] = {}
    for seg_id, indices in cuts.items():
        words = words_of(seg_id)
        position = {w.token: k for k, w in enumerate(words)}
        moved: set[int] = set()
        for cut in indices:
            k = position.get(cut)
            if k is None or k == 0 or ends_sentence(words[k - 1].text):
                moved.add(cut)
                continue
            near = [
                j
                for j in range(max(1, k - reach), min(len(words) - 1, k + reach) + 1)
                if ends_sentence(words[j - 1].text)
            ]
            j = min(near, key=lambda j: (abs(j - k), j)) if near else k
            moved.add(words[j].token)
        if moved:
            out[seg_id] = tuple(sorted(moved))
    return out


def score_recording(
    turns: Sequence[TurnResult],
    segments: list[dict[str, Any]],
    reference: Sequence[RefSegment],
    uem: Uem | None,
    *,
    slack: int = 1,
    lines_out: dict[str, list[dict[str, Any]]] | None = None,
    recording: str = "",
) -> dict[str, PolicyScore]:
    """Score every policy on one recording. With ``lines_out``, also append
    each policy's lines inside the UEM, as SegLST rows (``session_id``,
    ``speaker``, ``start_time``, ``end_time``, ``words``) plus the line's
    ``word_tokens`` and ``word_times``, for scoring with other tools. A line
    with no voice gets a speaker id of its own (``unknown:<recording>:<line>``),
    so no two voiceless lines pool into one stream."""
    hyp = [(t.start_seconds, t.end_seconds, t.label) for t in turns]
    mapping = der(reference, hyp, uem).mapping
    run_id = uuid.uuid4()
    emissions: list[Emission] = []
    seg_labels: dict[uuid.UUID, str | None] = {}
    seg_order: dict[uuid.UUID, int] = {}
    seg_rows: dict[uuid.UUID, TranscriptSegment] = {}
    for index, raw in enumerate(segments):
        start, end = float(raw["start_seconds"]), float(raw["end_seconds"])
        label = line_label(start, end, turns)
        seg = TranscriptSegment(
            id=uuid.uuid4(),
            pipeline_run_id=run_id,
            segment_index=index,
            start_seconds=start,
            end_seconds=end,
            raw_text=raw["text"],
            enhanced_text=None,
            diarization_label=label,
            words=raw["words"] or None,
        )
        seg_labels[seg.id] = label
        seg_order[seg.id] = index
        seg_rows[seg.id] = seg
        emissions.append(Emission(seg, None, None, None, None, None, None, VoiceNames()))
    spans = [_Span(i, t.start_seconds, t.end_seconds, t.label) for i, t in enumerate(turns)]
    projected = project_turns(emissions, spans, {}, text=TranscriptText.RAW)

    words: dict[uuid.UUID, list[_Word]] = defaultdict(list)
    for turn in projected:
        label = turn.identity_key[1] if turn.identity_key[0] == "label" else None
        for piece in turn.pieces:
            if not piece.timed or piece.segment_id is None or not piece.anchors:
                continue
            words[piece.segment_id].append(
                _Word(
                    seg_order[piece.segment_id],
                    piece.anchors[0].token_start,
                    piece.start_seconds,
                    piece.end_seconds,
                    label,
                    piece.text,
                )
            )
    for seg_id in seg_labels:
        words[seg_id].sort(key=lambda w: w.token)

    shipped = voice_cut_indices(projected)
    policies: dict[str, dict[uuid.UUID, tuple[int, ...]]] = {
        "parent": {},
        "shipped": shipped,
        "no_overlap": voice_cut_indices(projected, blocking=frozenset(SpeakerDoubt)),
        "smooth": smooth(shipped, lambda s: words[s]),
        "shipped_punct1": punct_nudge(shipped, lambda s: words[s], 1),
        "shipped_punct2": punct_nudge(shipped, lambda s: words[s], 2),
    }
    lookup = TurnLookup(spans)

    def split(seg_id: uuid.UUID, indices: tuple[int, ...]) -> list[tuple[list[_Word], str | None]]:
        """The line's pieces and their shown labels, as the product renders them."""
        seg_words = words[seg_id]
        children = derive_children(seg_rows[seg_id], list(indices)) if indices else None
        if children is None or len(children) < 2:
            return [(seg_words, seg_labels[seg_id])]
        voices = piece_labels(seg_rows[seg_id], children, lookup, {})
        return [
            ([w for w in seg_words if child.word_start <= w.token < child.word_end], voice)
            for child, voice in zip(children, voices, strict=True)
        ]

    # The reference speaker of each word: the single leader, or None when the
    # word is shared or silent in the reference.
    def leaders(w: _Word) -> set[str]:
        lo, hi = (w.start, w.end) if w.end > w.start else (w.start - 0.01, w.start + 0.01)
        return _leaders(_speaker_time(reference, lo, hi))

    scored = [
        (w, leaders(w))
        for seg_id in sorted(seg_labels, key=seg_order.__getitem__)
        for w in words[seg_id]
        if _inside(uem, w.start, w.end)
    ]
    single = [(w, next(iter(ls))) for w, ls in scored if len(ls) == 1]
    who = {(w.segment, w.token): spk for w, spk in single}

    # Short replies over the whole recording, in time order.
    replies: list[tuple[str, list[_Word]]] = []
    long_replies: list[tuple[str, list[_Word]]] = []
    runs: list[tuple[str, list[_Word]]] = []
    for w, spk in sorted(single, key=lambda x: x[0].start):
        if runs and runs[-1][0] == spk:
            runs[-1][1].append(w)
        else:
            runs.append((spk, [w]))
    for k, (spk, run) in enumerate(runs):
        if 0 < k < len(runs) - 1 and len(run) <= REPLY_WORDS:
            replies.append((spk, run))
        if 0 < k < len(runs) - 1 and len(run) <= LONG_REPLY_WORDS:
            long_replies.append((spk, run))

    # Reference speaker changes between adjacent single-speaker words of one
    # segment, as (segment, position of the later word in the segment's word
    # list). Positions, not times: a pause between two words would otherwise
    # put a correct cut outside any time collar.
    position = {
        (w.segment, w.token): k for seg_id in seg_labels for k, w in enumerate(words[seg_id])
    }
    changes: list[tuple[int, int, int]] = []
    by_seg: dict[int, list[tuple[_Word, str]]] = defaultdict(list)
    for w, spk in single:
        by_seg[w.segment].append((w, spk))
    for seg_index, items in by_seg.items():
        for (a, sa), (b, sb) in itertools.pairwise(items):
            if sa != sb:
                changes.append(
                    (seg_index, position[a.segment, a.token], position[b.segment, b.token])
                )

    talk: dict[str, float] = defaultdict(float)
    for t in turns:
        talk[t.label] += t.end_seconds - t.start_seconds
    ref_talk: dict[str, float] = defaultdict(float)
    for lo, hi, spk in reference:
        if _inside(uem, lo, hi):
            ref_talk[spk] += hi - lo
    if uem is not None:
        minutes = (uem[1] - uem[0]) / 60
    else:
        minutes = max((t.end_seconds for t in turns), default=0.0) / 60

    out: dict[str, PolicyScore] = {}
    for name, cuts in policies.items():
        score = PolicyScore(minutes=minutes)
        shown_as: dict[tuple[int, int], str | None] = {}
        cut_at: list[tuple[int, int, float]] = []
        owners: set[str] = set()
        rows = lines_out.setdefault(name, []) if lines_out is not None else None
        for seg_id, label in seg_labels.items():
            seg_words = words[seg_id]
            previous: str | None = None
            for k, (piece, voice) in enumerate(split(seg_id, cuts.get(seg_id, ()))):
                if not piece:
                    continue
                if rows is not None:
                    inside = [w for w in piece if _inside(uem, w.start, w.end)]
                    if inside:
                        rows.append(
                            {
                                "session_id": recording,
                                "speaker": voice
                                or f"unknown:{recording}:{seg_order[seg_id]}:{k}",
                                "start_time": inside[0].start,
                                "end_time": max(w.end for w in inside),
                                "words": " ".join(w.text.strip() for w in inside),
                                "word_tokens": [w.text.strip() for w in inside],
                                "word_times": [[w.start, w.end] for w in inside],
                            }
                        )
                for w in piece:
                    shown_as[w.segment, w.token] = voice
                if voice is not None:
                    owners.add(voice)
                if any(_inside(uem, w.start, w.end) for w in piece):
                    score.lines += 1
                    ref = {who[w.segment, w.token] for w in piece if (w.segment, w.token) in who}
                    score.mixed_lines += len(ref) > 1
                if k > 0:
                    cut_at.append(
                        (
                            seg_order[seg_id],
                            position[piece[0].segment, piece[0].token],
                            piece[0].start,
                        )
                    )
                    unmapped = (
                        mapping.get(previous or "") is None or mapping.get(voice or "") is None
                    )
                    if unmapped and _inside(uem, piece[0].start, piece[0].start):
                        score.cuts_unmapped_side += 1
                previous = voice
            if not seg_words and label is not None:
                owners.add(label)
        for w, ls in scored:
            if not ls:
                continue
            score.words += 1
            right = mapping.get(shown_as.get((w.segment, w.token)) or "") in ls
            score.wrong += not right
            if len(ls) == 1:
                tally = score.per_speaker.setdefault(next(iter(ls)), [0, 0])
                tally[0] += right
                tally[1] += 1
        for spk, run in replies:
            score.replies += 1
            score.replies_owned += all(
                mapping.get(shown_as.get((w.segment, w.token)) or "") == spk for w in run
            )
        for spk, run in long_replies:
            score.long_replies += 1
            score.long_replies_owned += all(
                mapping.get(shown_as.get((w.segment, w.token)) or "") == spk for w in run
            )
        # A cut at position k may match a change whose two words straddle it,
        # allowing ``slack`` words of timing slop either side. Matching is one
        # to one, so two cuts never share a change and one cut never finds two.
        inside_cuts = [(s, k) for s, k, t in cut_at if _inside(uem, t, t)]
        by_seg_changes: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for cs, left, right in changes:
            by_seg_changes[cs].append((left, right))

        cut_set: dict[int, list[int]] = defaultdict(list)
        for s, k in inside_cuts:
            cut_set[s].append(k)
        matched = sum(
            match_one_to_one(cut_set[seg_index], by_seg_changes[seg_index], slack)
            for seg_index in cut_set
        )
        score.cuts = len(inside_cuts)
        score.cuts_matched = matched
        score.changes = len(changes)
        score.changes_found = matched
        material = {label for label, secs in talk.items() if secs >= MATERIAL_SECONDS}
        score.material_labels = len(material)
        score.material_labels_without_line = len(material - owners)
        speakers = {s for s, secs in ref_talk.items() if secs >= MATERIAL_SECONDS}
        mapped_owners = {mapping.get(o) for o in owners}
        score.material_speakers = len(speakers)
        score.material_speakers_without_line = len(speakers - mapped_owners)
        out[name] = score
    return out
