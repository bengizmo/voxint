"""Self-introductions heard in a voice's own lines: the editor's name chip (#833).

Pure: lines in, at most one suggested name per voice out. No I/O, nothing
stored, nothing applied. A suggestion is a heard name, never identity; the
operator's click names the voice through the ordinary enroll path.

The matching reuses the offline name producer's extractor
(:mod:`voxint.enrichment.producers.name_patterns`) and then applies a much
stricter gate, because a chip invites a one-click write where a draft list
only invites review:

- Self-introductions only: "my name is X", "I'm X" / "I am X", and "this is X"
  after a greeting ("Hi, this is X"). Never "X here", never a name said to
  someone else, and never an introduction inside reported speech ("she goes,
  I'm X", "he said, my name is X", or after a quotation mark).
- Casing is evidence. Every name token starts with a capital in the line, the
  run's text is mixed-case, and all-caps tokens are refused. An all-lowercase
  or all-caps transcript therefore yields nothing.
- Refused words: predicates, states and identity words that ASR may
  capitalise after "I'm" ("I'm Ready", "I'm Married", "I'm Black"),
  nationalities and faiths, service words ("This is Support"), any "-ing" or
  "-ed" word after "I'm" / "this is" ("I'm Calling", "I'm Exhausted"), and
  first names that double as common words ("I'm Frank with you"). After
  "my name is" only the plain-word lists apply.
- Possessives are someone else's name ("I'm Priya's sister"): refused.
- Titles ("Dr", "Officer", "Nurse") and suffixes ("Junior") are stripped.
- Conflicts yield nothing: two different names on one voice, or one name on two
  voices (probably one person split in two, a merge question).
- English only, and only when whisper's detection score for English is at least
  :data:`MIN_LANGUAGE_PROBABILITY`. No score (a legacy run or a fallback) means
  no suggestion.

The caller supplies each line's evidence text: the operator's correction when
one exists, else the raw ASR text. Never the LLM-enhanced text, which a model
may have recased or reworded.

Changing any rule here changes what the editor suggests: extend the corpus in
``tests/unit/test_heard_names.py`` in the same change.
"""

import re
import unicodedata
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from voxint.enrichment.producers.name_patterns import (
    AMBIGUOUS_SINGLE_TOKEN_NAMES,
    GENERIC_NONNAMES,
    PREDICATE_STOPWORDS,
    TRANSCRIPT_PATTERNS,
    RawMention,
    extract_from_segment,
    normalize_name,
)

HEARD_NAME_LANGUAGE = "en"
# Whisper's detection score (not calibrated) below which a run labelled English
# may well not be English: no suggestions then.
MIN_LANGUAGE_PROBABILITY = 0.8
MAX_NAME_TOKENS = 3
QUOTE_CONTEXT_CHARS = 60

_STRONG_PATTERN = "self_my_name_is"
_CHIP_PATTERNS = frozenset({_STRONG_PATTERN, "self_i_am", "self_this_is"})
_PATTERNS = {p.pattern_id: p.regex for p in TRANSCRIPT_PATTERNS if p.pattern_id in _CHIP_PATTERNS}

# "this is X" introduces the speaker only after a greeting; without one it is as
# often a host introducing a guest ("So this is Marcus").
_GREETING_THIS_IS = re.compile(
    r"^\W{0,8}(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))\b[\w\s,!]{0,24}?"
    r"\bthis\s+is\s",
    re.IGNORECASE,
)
# "Hi, this is Marcus, he runs the lab": the next words are about a third person.
_THIRD_PERSON_AFTER = re.compile(r"^[\s,]*(?:he|she|they|he's|she's|they're)\b", re.IGNORECASE)
# Reported speech earlier in the same sentence: the introduction is someone
# else's words ("And she goes, I'm Priya", "he was like, I'm Priya").
_REPORTED_SPEECH = re.compile(
    r"\b(?:goes|go|went|like|said|says|say|saying|told|tells|asked|asks|wrote|writes"
    r"|replied|replies|answered|yelled|shouted|whispered|screamed|quote|quoting)\b"
    r"|[\"“”‘]",  # noqa: RUF001 - curly quotation marks intended
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.!?…]")
# The trigger at the end of the words before a name ("... I'm ", "my name is ").
_TRIGGER_TAIL = re.compile(
    r"(?:\b(?:i'm|i\s+am|my\s+name(?:\s+is|'s)|this\s+is)\s+)$", re.IGNORECASE
)
# Words that may open a sentence before "I'm X" without making it mid-sentence.
_OPENERS = r"(?:yes|yeah|yep|okay|ok|so|well|oh|um|uh|right|alright)"
_OPENER_PREFIX = re.compile(rf"^\W*(?:{_OPENERS}\b\W*)*$", re.IGNORECASE)
# A greeting before the trigger in the same sentence ("Hi everyone, I'm X").
_GREETED_PREFIX = re.compile(
    rf"^\W*(?:{_OPENERS}\b\W*)*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))\b"
    r"[\w\s,!]{0,24}$",
    re.IGNORECASE,
)


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Words ASR may capitalise after "I'm" / "this is" that are never names: states,
# places, service desks, nationalities, regions and faiths.
REFUSED_WORDS = _words(
    """
    home here back ready fine sorry sure late early new old alone lost free busy
    live online outside inside support reception security dispatch customer service
    services sales billing voicemail everyone morning afternoon evening
    american british english irish scottish welsh canadian australian french german
    spanish italian portuguese dutch swedish norwegian danish polish russian
    ukrainian greek turkish mexican brazilian chinese japanese korean indian
    pakistani african european asian latino latina hispanic catholic protestant
    jewish muslim hindu buddhist sikh mormon atheist persian israeli palestinian
    filipino filipina nigerian arab arabic vietnamese iranian iraqi syrian lebanese
    egyptian moroccan ethiopian somali kenyan ghanaian thai cambodian laotian
    indonesian malaysian bangladeshi nepali afghan taiwanese cuban colombian
    peruvian chilean argentinian venezuelan jamaican haitian dominican
    america england london chicago
    boston canada jesus batman superman
    """
)

# Adjectives and identity words that follow "I'm" in ordinary speech. Refused
# when they would be the whole name ("I'm Black"), not as part of a longer one
# ("Charlie Brown", "Young Kim").
STATE_WORDS = _words(
    """
    hungry thirsty sleepy exhausted confused jealous married single divorced
    widowed engaged pregnant honest wrong right mad angry upset bitter scared
    nervous worried sick ill cold hot warm cool broke poor vegan vegetarian
    republican democrat conservative liberal independent gay lesbian bisexual bi
    straight queer trans transgender nonbinary black white brown disabled deaf
    blind autistic retired unemployed positive negative serious kidding joking
    allergic ok okay good great bad shy drunk famous young dead lonely sober tired
    bored proud glad happy sad alive awake asleep pumped thrilled stoked
    """
)

# First names that are also ordinary words: kept only after "my name is".
AMBIGUOUS_NAMES = AMBIGUOUS_SINGLE_TOKEN_NAMES | _words(
    "frank christian rich sunny joy ernest earnest lucky sterling"
)

# Names that end like "-ing" / "-ed" words.
_SUFFIX_NAMES = _words(
    "alfred mildred winifred manfred ahmed mohammed muhammed mohamed hamed javed"
    " rasheed saeed fareed irving ewing channing manning fielding harding browning"
)

# Titles stripped from the front of a name, suffixes from the end.
_TITLES = _words(
    "dr mr mrs ms mx miss prof professor doctor sir dame rev reverend pastor coach"
    " captain agent officer nurse detective sergeant sgt lieutenant lt judge senator"
    " mayor father sister brother"
)
_SUFFIXES = _words("junior senior jr sr ii iii iv")


@dataclass(frozen=True)
class HeardLine:
    """One transcript line as the rule reads it.

    ``label`` is the voice the line is attributed to; the caller leaves out
    lines a per-line ruling gave to someone else. ``text`` is the evidence
    (correction, else raw ASR); ``shown_text`` is what the editor displays,
    carried through so the editor can tell when the line has changed.
    """

    label: str
    segment_id: uuid.UUID
    word_start: int | None
    start_seconds: float
    text: str
    shown_text: str
    suspect: bool = False


@dataclass(frozen=True)
class HeardName:
    """One voice's suggested name and the line it was heard in.

    The quote is the words around the introduction in three pieces (before,
    the name as spoken, after), with an ellipsis where it is clipped. Pieces,
    not offsets, so no client has to agree with Python on string indexing.
    """

    label: str
    name: str
    quote_before: str
    quote_name: str
    quote_after: str
    start_seconds: float
    segment_id: uuid.UUID
    word_start: int | None
    shown_text: str

    @property
    def quote(self) -> str:
        return self.quote_before + self.quote_name + self.quote_after


def fold_name(name: str) -> str:
    """The one comparison key for names: NFKC, straight apostrophes, single
    spaces, casefolded. The clash check folds both sides with it."""
    text = unicodedata.normalize("NFKC", name).replace("’", "'").replace("‘", "'")  # noqa: RUF001
    return " ".join(text.split()).casefold()


def language_allows(
    language: str | None, probability: float | None, *, known: bool = False
) -> bool:
    """Whether the run's language lets the English rule run.

    ``known`` marks a language set for the recording rather than detected (the
    bundled tutorial sample, #880): it carries no detection score, so the
    probability bar does not apply to it.
    """
    if language != HEARD_NAME_LANGUAGE:
        return False
    if known:
        return True
    return probability is not None and probability >= MIN_LANGUAGE_PROBABILITY


def _mixed_case(texts: Iterable[str]) -> bool:
    has_upper = has_lower = False
    for text in texts:
        has_upper = has_upper or any(ch.isupper() for ch in text)
        has_lower = has_lower or any(ch.islower() for ch in text)
        if has_upper and has_lower:
            return True
    return False


def _capitalised(token: str) -> bool:
    letters = [ch for ch in token if ch.isalpha()]
    if not letters or not letters[0].isupper():
        return False
    # "OK", "CNN": an all-caps token of two or more letters is not a name.
    return len(letters) == 1 or any(ch.islower() for ch in letters[1:])


def _fold(token: str) -> str:
    return token.casefold().strip(".,!?;:")


def _readable(text: str) -> str:
    """Curly apostrophes and title periods made extractor-friendly, keeping
    every character's offset (curly to straight apostrophe, "Dr. Chen" to
    "Dr  Chen")."""
    text = text.replace("’", "'")  # noqa: RUF001
    return re.sub(
        r"\b(Dr|Mr|Mrs|Ms|Mx|Prof|Sgt|Lt|Rev)\.(?=\s)", lambda m: m.group(1) + " ", text
    )


@dataclass(frozen=True)
class _Heard:
    name: str
    line: HeardLine
    start: int
    end: int


def _strip_punct(token: str) -> str:
    return token.rstrip(".,!?;:")


def _spoken_tokens(text: str, at: int, count: int) -> list[tuple[int, str]]:
    """The first ``count`` words of ``text`` from ``at``, with their offsets."""
    found: list[tuple[int, str]] = []
    for m in re.finditer(r"\S+", text[at:]):
        if len(found) == count:
            break
        found.append((at + m.start(), m.group()))
    return found


def _match_starts(mention: RawMention, text: str) -> list[list[tuple[int, str]]]:
    """Each place this mention's own trigger put its name, as the spoken words
    with their offsets in ``text`` (never a later repetition of the word)."""
    wanted = [_strip_punct(t) for t in mention.raw_span.split()]
    places: list[list[tuple[int, str]]] = []
    for m in _PATTERNS[mention.pattern_id].finditer(text):
        spoken = _spoken_tokens(text, m.start("name"), len(wanted))
        if [_strip_punct(t) for _, t in spoken] == wanted:
            places.append(spoken)
    return places


def _greeted(prefix: str) -> bool:
    return _GREETED_PREFIX.match(prefix) is not None


def _chip_name(mention: RawMention, text: str) -> tuple[str, int, int] | None:
    """The mention's name and its span in ``text`` if it passes the gate."""
    if mention.pattern_id not in _CHIP_PATTERNS:
        return None
    if mention.pattern_id == "self_this_is" and not _GREETING_THIS_IS.match(text):
        return None
    places = _match_starts(mention, text)
    if not places:
        return None
    # Token indexes kept: capitalised, titles and suffixes trimmed.
    raw = mention.raw_span.split()
    lo = 0
    hi = 0
    while hi < len(raw) and _capitalised(raw[hi]):
        hi += 1
    while lo < hi and _fold(raw[lo]) in _TITLES:
        lo += 1
    while hi > lo and _fold(raw[hi - 1]) in _SUFFIXES:
        hi -= 1
    if lo == hi:
        return None
    if any(_fold(token).endswith("'s") for token in raw[lo:hi]):
        return None
    greeted = False
    for spoken in places:
        # Every place this trigger said this name must pass, so a repeated
        # "I'm Priya" inside reported speech is never rescued by the other.
        sentence = text[: spoken[0][0]]
        boundary = max((m.end() for m in _SENTENCE_END.finditer(sentence)), default=0)
        clause = sentence[boundary:]
        if _REPORTED_SPEECH.search(clause):
            return None
        trigger = _TRIGGER_TAIL.search(clause)
        prefix = clause[: trigger.start()] if trigger else clause
        here_greeted = _greeted(prefix)
        if mention.pattern_id == "self_i_am" and not (
            here_greeted or _OPENER_PREFIX.match(prefix)
        ):
            # "So I went to the lab and I'm Priya": not opening its sentence.
            return None
        greeted = greeted or here_greeted or mention.pattern_id == "self_this_is"
    spoken = places[0]
    start = spoken[lo][0]
    end = spoken[hi - 1][0] + len(_strip_punct(spoken[hi - 1][1]))
    if mention.pattern_id == "self_this_is" and _THIRD_PERSON_AFTER.match(text[end:]):
        return None
    name = normalize_name(text[start:end])
    if name is None:
        return None
    tokens = name.split(" ")
    if len(tokens) > MAX_NAME_TOKENS:
        return None
    refused = REFUSED_WORDS | PREDICATE_STOPWORDS | GENERIC_NONNAMES
    if any(_fold(token) in refused for token in tokens):
        return None
    if mention.pattern_id != _STRONG_PATTERN and len(tokens) == 1:
        first = _fold(tokens[0])
        if first in STATE_WORDS or first in AMBIGUOUS_NAMES:
            return None
        # A bare "I'm Calling" / "I'm Exhausted"; a greeting ("Hi, I'm Jared")
        # or a surname ("I'm Jared Smith") is evidence enough for the name.
        bare = not greeted
        if (
            bare
            and len(first) >= 5
            and first.endswith(("ing", "ed"))
            and first not in _SUFFIX_NAMES
        ):
            return None
    return name, start, end


def _quote(text: str, start: int, end: int) -> tuple[str, str, str]:
    """The words before ``text[start:end]``, the name, and the words after, an
    ellipsis marking each clipped side."""
    lo = max(0, start - QUOTE_CONTEXT_CHARS)
    hi = min(len(text), end + QUOTE_CONTEXT_CHARS)
    while lo > 0 and not text[lo - 1].isspace():
        lo -= 1
    while hi < len(text) and not text[hi].isspace():
        hi += 1
    prefix = "\u2026 " if lo > 0 else ""
    suffix = " \u2026" if hi < len(text) else ""
    return (
        prefix + text[lo:start].lstrip(),
        text[start:end],
        text[end:hi].rstrip() + suffix,
    )


def _tokens(name: str) -> list[str]:
    return fold_name(name).split(" ")


def _compatible(a: str, b: str) -> bool:
    """One name is the other or its leading tokens ("Priya", "Priya Sharma")."""
    left, right = _tokens(a), _tokens(b)
    shorter, longer = (left, right) if len(left) <= len(right) else (right, left)
    return longer[: len(shorter)] == shorter


def heard_names(
    lines: Sequence[HeardLine],
    *,
    language: str | None,
    language_probability: float | None,
    language_known: bool = False,
) -> dict[str, HeardName]:
    """At most one suggested name per voice, keyed by diarization label.

    Every voice's lines are read, ruled or not, so a name claimed by two voices
    is caught; the caller decides which voices may show a suggestion.
    """
    if not language_allows(language, language_probability, known=language_known):
        return {}
    if not _mixed_case(line.text for line in lines):
        return {}
    by_label: dict[str, list[_Heard]] = {}
    for index, line in enumerate(lines):
        if line.suspect or not line.text.strip():
            continue
        text = _readable(line.text)
        for mention in extract_from_segment(
            text,
            segment_index=index,
            diarization_label=line.label,
            start_seconds=line.start_seconds,
        ):
            found = _chip_name(mention, text)
            if found is not None:
                name, start, end = found
                by_label.setdefault(line.label, []).append(_Heard(name, line, start, end))

    chosen: dict[str, _Heard] = {}
    for label, heard in by_label.items():
        longest = max(heard, key=lambda h: len(h.name.split(" ")))
        if all(_compatible(h.name, longest.name) for h in heard):
            # The first line that says the fullest form of the name.
            chosen[label] = next(
                h for h in heard if fold_name(h.name) == fold_name(longest.name)
            )

    clashing = {
        label
        for label, heard in chosen.items()
        for other, other_heard in chosen.items()
        if other != label and _compatible(heard.name, other_heard.name)
    }
    result: dict[str, HeardName] = {}
    for label, pick in chosen.items():
        if label in clashing:
            continue
        before, spoken, after = _quote(pick.line.text, pick.start, pick.end)
        result[label] = HeardName(
            label=label,
            name=pick.name,
            quote_before=before,
            quote_name=spoken,
            quote_after=after,
            start_seconds=pick.line.start_seconds,
            segment_id=pick.line.segment_id,
            word_start=pick.line.word_start,
            shown_text=pick.line.shown_text,
        )
    return result
