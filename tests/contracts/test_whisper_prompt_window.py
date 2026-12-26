"""Whisper vocabulary prompt bounded by the engine's prompt token window (#743).

faster-whisper keeps only the last ``max_length // 2 - 1`` prompt tokens, so the
service selects whole terms that fit both the 2000-char cap and that window,
measured with the engine's own tokenizer. Prompts that already fit must render
byte for byte as the pre-#743 app renderer did (numerics doctrine: model inputs
are contract); the golden fixture pins that.

The real-tokenizer tests need the large-v2 ``tokenizer.json`` (not in git, like
the model weights). Point ``VOXINT_WHISPER_TOKENIZER_JSON`` at it to run them;
they skip otherwise.
"""

import os
import random
import re
import sys
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from tests.contracts.conftest import SERVICES_DIR, load_fixture, load_service_module
from voxint.ingest import sidecar

prompt = load_service_module("whisper", "prompt")
whisper_schemas = load_service_module("whisper", "schemas")
transcription = load_service_module("whisper", "transcription")
whisper_ct2_legacy = load_service_module("whisper", "backends.ct2_legacy")
whisper_ct2 = load_service_module("whisper", "backends.ct2")

GOLDEN = load_fixture("whisper_prompt_golden.json")
FITS: list[dict[str, Any]] = GOLDEN["fits"]
BINDS: list[dict[str, Any]] = GOLDEN["window_binds"]["cases"]
LARGE_V2_WINDOW = 223
TOKENIZER_ENV = "VOXINT_WHISPER_TOKENIZER_JSON"


def _budget(count: Callable[[str], int], window: int) -> Any:
    return prompt.PromptBudget(count_tokens=count, token_window=window)


UNBOUNDED = _budget(lambda text: 0, 0)


def _utf8_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


# --- Frozen references -------------------------------------------------------
#
# Test-only copies, never imported by production code. ``_initial_prompt`` is
# verbatim the app renderer before #743 (src/voxint/pipeline/stages/
# transcribe.py on main), with its module constant. ``_greedy_without_stop`` is
# the token-aware selection as first written for #743, before the char-only
# early-out and the full-window stop, kept to prove neither changes an
# over-window result.

INITIAL_PROMPT_MAX_CHARS = 2000


def _initial_prompt(
    vocabulary: tuple[str, ...], reserved: tuple[str, ...] = ()
) -> str | None:
    """Render the run's vocabulary as a bounded whisper ``initial_prompt``.

    ``vocabulary`` is already deduped/ordered upstream; this joins terms with
    ", " up to the char cap (whole terms only) and returns None when empty. A
    single over-cap term is skipped rather than aborting the rest, so one
    pathological entry can't starve every later term.

    Reserve sidecar budget first, but render those terms last: the app cap
    keeps the head while faster-whisper keeps the last 223 prompt tokens.
    The general character cap versus engine window mismatch remains in #743.
    """
    if reserved:
        selected_reserved: list[str] = []
        selected_other: list[str] = []
        length = 0
        reserved_set = set(reserved)
        for terms, selected in (
            (reserved, selected_reserved),
            (tuple(t for t in vocabulary if t not in reserved_set), selected_other),
        ):
            for term in terms:
                addition = len(term) + (2 if selected_reserved or selected_other else 0)
                if length + addition > INITIAL_PROMPT_MAX_CHARS:
                    continue
                selected.append(term)
                length += addition
        combined = selected_other + selected_reserved
        return ", ".join(combined) if combined else None

    parts: list[str] = []
    length = 0
    for term in vocabulary:
        addition = len(term) + (2 if parts else 0)  # ", " separator between terms
        if length + addition > INITIAL_PROMPT_MAX_CHARS:
            continue  # this term doesn't fit; a shorter later term still might
        parts.append(term)
        length += addition
    return ", ".join(parts) if parts else None


def _greedy_without_stop(
    prompt_terms: Sequence[str], reserved_terms: Sequence[str], budget: Any
) -> str | None:
    reserved_set = set(reserved_terms)
    others = [term for term in prompt_terms if term not in reserved_set]
    selected_reserved: list[str] = []
    selected_other: list[str] = []
    length = 0
    for pool, selected in ((reserved_terms, selected_reserved), (others, selected_other)):
        for term in pool:
            addition = len(term) + (2 if selected_reserved or selected_other else 0)
            if length + addition > budget.max_chars:
                continue
            selected.append(term)
            candidate = ", ".join(selected_other + selected_reserved)
            if budget.count_tokens(candidate) > budget.token_window:
                selected.pop()
                continue
            length += addition
    combined = selected_other + selected_reserved
    return ", ".join(combined) if combined else None


_ALPHABETS = (
    "abcxyz",
    "abc ,xyz",  # ", " inside terms
    "東京大阪",
    "МосваФж",
    "नमस्ते",
    "e\u0301o\u0308",  # NFD combining marks
    "\U0001F469\u200d\U0001F52C\U0001F600",  # emoji with ZWJ
    "aé東\u041c ,\u0301",
)


def _random_term(rng: random.Random, alphabet: str) -> str:
    shape = rng.random()
    if shape < 0.05:
        return ""
    if shape < 0.10:
        # Long terms put the running length near the 2000-char cap.
        return "".join(rng.choice(alphabet) for _ in range(rng.randint(300, 2005)))
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40)))


def _random_vocabulary(rng: random.Random) -> tuple[list[str], list[str]]:
    alphabet = rng.choice(_ALPHABETS)
    terms = [_random_term(rng, alphabet) for _ in range(rng.randint(0, 60))]
    if terms and rng.random() < 0.3:
        terms += rng.choices(terms, k=rng.randint(1, 5))  # duplicates
        rng.shuffle(terms)
    if rng.random() < 0.15:
        # Land the rendered prompt exactly on, one under or one over the cap.
        target = INITIAL_PROMPT_MAX_CHARS + rng.choice((-1, 0, 1))
        head = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 30)))
        tail_len = target - len(head) - 2
        terms = [head, "y" * tail_len, *terms]
    reserved: list[str] = []
    if rng.random() < 0.6:
        reserved = rng.sample(terms, k=min(len(terms), rng.randint(0, 4)))
        reserved += [_random_term(rng, alphabet) for _ in range(rng.randint(0, 3))]
        if reserved and rng.random() < 0.2:
            reserved.append(rng.choice(reserved))  # duplicate reserved term
    return terms, reserved


def _pieces(text: str) -> int:
    """Word-and-punctuation count: strictly grows when ", term" is appended."""
    return len(re.findall(r"\w+|[^\w\s]", text))



def _real_encode() -> Callable[[str], Sequence[int]]:
    path = os.getenv(TOKENIZER_ENV)
    if not path:
        pytest.skip(
            f"{TOKENIZER_ENV} unset: the large-v2 tokenizer.json is not in git; "
            "point it at the baked file to run the real-tokenizer window tests"
        )
    import tokenizers

    tok = tokenizers.Tokenizer.from_file(path)

    # Identical to faster-whisper 1.2.1 Tokenizer.encode.
    def encode(text: str) -> Sequence[int]:
        ids: list[int] = tok.encode(text, add_special_tokens=False).ids
        return ids

    return encode


def _real_budget() -> Any:
    encode = _real_encode()
    return _budget(lambda text: prompt.engine_prompt_tokens(encode, text), LARGE_V2_WINDOW)


class TestGoldenRendering:
    @pytest.mark.parametrize("case", FITS, ids=[c["name"] for c in FITS])
    def test_fitting_prompt_is_byte_identical_to_pre_743_renderer(
        self, case: dict[str, Any]
    ) -> None:
        got = prompt.render_prompt(case["prompt_terms"], case["reserved_terms"], UNBOUNDED)
        assert got == case["expected"]
        if got is not None:
            assert got.encode("utf-8") == case["expected"].encode("utf-8")

    @pytest.mark.parametrize("case", BINDS, ids=[c["name"] for c in BINDS])
    def test_window_binds(self, case: dict[str, Any]) -> None:
        budget = _budget(_utf8_bytes, case["token_window"])
        got = prompt.render_prompt(case["prompt_terms"], case["reserved_terms"], budget)
        assert got == case["expected"]
        if got is not None:
            assert _utf8_bytes(got) <= case["token_window"]

    def test_golden_covers_the_required_shapes(self) -> None:
        names = {c["name"] for c in FITS}
        for required in (
            "empty",
            "cjk",
            "cyrillic",
            "devanagari",
            "combining_marks_nfd",
            "emoji_zwj",
            "embedded_comma_space",
            "duplicates_across_terms_reserved",
            "single_over_cap_term",
            "exact_2000_boundary",
            "reserved_rendered_last_in_order",
        ):
            assert required in names
        boundary = next(c for c in FITS if c["name"] == "exact_2000_boundary")
        assert len(boundary["expected"]) == prompt.INITIAL_PROMPT_MAX_CHARS

    def test_empty_inputs_render_no_prompt(self) -> None:
        assert prompt.render_prompt([], [], UNBOUNDED) is None
        assert prompt.render_prompt((), (), _budget(_utf8_bytes, 223)) is None

    def test_selection_never_exceeds_window_or_cap(self) -> None:
        """Whatever the inputs, the rendered prompt fits both bounds, and with
        an unbounded window the window path changes nothing."""
        rng = random.Random(743)
        alphabet = "abcxyz 東京Мф,é\u0301"
        for _ in range(300):
            terms = [
                "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
                for _ in range(rng.randint(0, 30))
            ]
            reserved = rng.sample(terms, k=min(len(terms), rng.randint(0, 3)))
            window = rng.randint(0, 400)
            got = prompt.render_prompt(terms, reserved, _budget(_utf8_bytes, window))
            if got is not None:
                assert _utf8_bytes(got) <= window
                assert len(got) <= prompt.INITIAL_PROMPT_MAX_CHARS
            wide = prompt.render_prompt(terms, reserved, _budget(_utf8_bytes, 10**9))
            assert wide == prompt.render_prompt(terms, reserved, UNBOUNDED)


class TestOldVersusNew:
    """CI-runnable proof of byte identity: a frozen copy of the pre-#743
    renderer against ``render_prompt`` with a budget that never binds."""

    CASES = 3000

    def test_seeded_vocabularies_render_as_before(self) -> None:
        rng = random.Random(74301)
        never_binds = _budget(_utf8_bytes, 10**9)
        shapes = {"empty": 0, "reserved": 0, "at_cap": 0, "dupes": 0, "unicode": 0}
        for _ in range(self.CASES):
            terms, reserved = _random_vocabulary(rng)
            expected = _initial_prompt(tuple(terms), tuple(reserved))
            for budget in (UNBOUNDED, never_binds):
                got = prompt.render_prompt(terms, reserved, budget)
                assert got == expected, (terms, reserved)
            shapes["empty"] += "" in terms or "" in reserved
            shapes["reserved"] += bool(reserved)
            shapes["at_cap"] += expected is not None and len(expected) == 2000
            shapes["dupes"] += len(set(terms)) < len(terms)
            shapes["unicode"] += any(not t.isascii() for t in terms)
        # The generator really produced every required shape.
        assert all(count >= 20 for count in shapes.values()), shapes


class TestSelectionStops:
    """The char-only early-out and the full-window stop change no result."""

    @pytest.mark.parametrize("counter", [_utf8_bytes, _pieces], ids=["utf8", "pieces"])
    def test_matches_the_loop_without_them(self, counter: Callable[[str], int]) -> None:
        rng = random.Random(74302)
        over_window = 0
        for _ in range(1500):
            terms, reserved = _random_vocabulary(rng)
            budget = _budget(counter, rng.randint(0, 400))
            got = prompt.render_prompt(terms, reserved, budget)
            legacy = _initial_prompt(tuple(terms), tuple(reserved))
            if legacy is not None and counter(legacy) > budget.token_window:
                over_window += 1
            assert got == _greedy_without_stop(terms, reserved, budget), (terms, reserved)
        assert over_window >= 500

    def test_stops_encoding_once_the_window_is_full(self) -> None:
        calls: list[str] = []

        def count(text: str) -> int:
            calls.append(text)
            return _utf8_bytes(text)

        terms = ["aaaa", "bbbb", *[f"t{i}" for i in range(500)]]
        got = prompt.render_prompt(terms, [], _budget(count, 10))
        assert got == "aaaa, bbbb"
        # One count for the char-only rendering, then "aaaa" and "aaaa, bbbb".
        assert len(calls) == 3


class TestFasterWhisperPin:
    def test_every_whisper_requirements_file_pins_the_verified_version(self) -> None:
        version = prompt.FASTER_WHISPER_VERIFIED_VERSION
        files = sorted((SERVICES_DIR / "whisper").glob("requirements*.txt"))
        assert len(files) >= 3, files
        for path in files:
            pins = re.findall(r"^faster-whisper==(\S+)\s*$", path.read_text(), re.M)
            assert pins == [version], (
                f"{path.name} pins faster-whisper {pins}, but services/whisper/app/"
                f"prompt.py was verified against {version}. Before moving the pin, "
                "re-verify in the new faster-whisper: WhisperModel.get_prompt's "
                "previous_tokens[-(max_length // 2 - 1):] slice, the batched path's "
                "tokenizer.encode(initial_prompt), and the sequential path's "
                'tokenizer.encode(" " + initial_prompt.strip()). Then update '
                "prompt_token_window / engine_prompt_tokens if they changed, move "
                "FASTER_WHISPER_VERIFIED_VERSION and the module docstring, and run "
                "the real-tokenizer tests (docs/release-process.md)."
            )

    def test_window_formula_cites_the_verified_version(self) -> None:
        doc = prompt.__doc__ or ""
        assert f"faster-whisper {prompt.FASTER_WHISPER_VERIFIED_VERSION} keeps" in doc
        assert "max_length // 2 - 1" in doc


class TestCharCapCarriedOver:
    """The pre-#743 app renderer's char-cap tests, moved with the renderer.
    The char path is unchanged, so they run with the window out of the way."""

    def test_skips_oversized_term_keeps_others(self) -> None:
        huge = "x" * (prompt.INITIAL_PROMPT_MAX_CHARS + 10)
        assert prompt.render_prompt([huge, "Foo", "Bar"], [], UNBOUNDED) == "Foo, Bar"

    def test_truncates_whole_terms_within_cap(self) -> None:
        vocab = [f"term{i:04d}" for i in range(400)]  # ~4000 chars unbounded
        got = prompt.render_prompt(vocab, [], UNBOUNDED)
        assert got is not None
        assert len(got) <= prompt.INITIAL_PROMPT_MAX_CHARS
        kept = got.split(", ")
        assert 0 < len(kept) < len(vocab)
        assert all(term in vocab for term in kept)

    @pytest.mark.parametrize("vocabulary, reserved, expected", [
        (("a", "b", "c"), ("b", "a"), "c, b, a"),
        (("a" * 1998, "b"), ("b",), "b"),
        (("a" * 1997, "b"), ("b",), "a" * 1997 + ", b"),
        (("a" * 1996, "b", "c"), ("b", "c"), "b, c"),
        (("a" * 2001, "fit", "b"), ("b",), "fit, b"),
        (("a",), ("r" * 2001, "b"), "a, b"),
        ((), ("r" * 2001,), None),
        (("pack",), ("r" * 1995, "skip", "b"), "r" * 1995 + ", b"),
        (("a",), ("r" * 2000,), "r" * 2000),
        (("x" * 2001, "alpha", "beta"), (), "alpha, beta"),
        (("x" * 2000, "alpha"), (), "x" * 2000),
        (("x" * 1997, "a", "b"), (), "x" * 1997 + ", a"),
    ])
    def test_reserved_prompt(
        self, vocabulary: tuple[str, ...], reserved: tuple[str, ...], expected: str | None,
    ) -> None:
        assert prompt.render_prompt(vocabulary, reserved, UNBOUNDED) == expected


class TestEngineBudget:
    def test_window_matches_faster_whisper_get_prompt(self) -> None:
        # get_prompt keeps previous_tokens[-(max_length // 2 - 1):].
        assert prompt.prompt_token_window(448) == LARGE_V2_WINDOW

    def test_token_count_is_the_longer_decode_path(self) -> None:
        # Batched path encodes the prompt as is; sequential encodes
        # " " + prompt.strip(). The bound must be the longer one.
        def leading_space_costs_two(text: str) -> list[int]:
            return [0] * (len(text.split()) + (2 if text.startswith(" ") else 0))

        assert prompt.engine_prompt_tokens(leading_space_costs_two, "a b") == 4

        def bare_costs_more(text: str) -> list[int]:
            return [0] * (5 if not text.startswith(" ") else 1)

        assert prompt.engine_prompt_tokens(bare_costs_more, "a b") == 5

    def test_sequential_encoding_strips_like_faster_whisper(self) -> None:
        seen: list[str] = []

        def record(text: str) -> list[int]:
            seen.append(text)
            return []

        prompt.engine_prompt_tokens(record, "  padded  ")
        assert seen == ["  padded  ", " padded"]

    def test_budget_from_model_uses_the_models_tokenizer_and_max_length(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        constructed: list[tuple[Any, ...]] = []

        class FakeTokenizer:
            def __init__(
                self, hf: Any, multilingual: bool, task: str, language: str | None
            ) -> None:
                constructed.append((hf, multilingual, task, language))

            def encode(self, text: str) -> list[int]:
                return [0] * len(text)

        fw = ModuleType("faster_whisper")
        fw_tok = ModuleType("faster_whisper.tokenizer")
        fw_tok.Tokenizer = FakeTokenizer  # type: ignore[attr-defined]
        fw.tokenizer = fw_tok  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "faster_whisper", fw)
        monkeypatch.setitem(sys.modules, "faster_whisper.tokenizer", fw_tok)
        hf = object()
        model = SimpleNamespace(
            hf_tokenizer=hf, max_length=448, model=SimpleNamespace(is_multilingual=True)
        )
        budget = prompt.budget_from_model(model)
        assert budget.token_window == LARGE_V2_WINDOW
        assert budget.max_chars == prompt.INITIAL_PROMPT_MAX_CHARS
        assert constructed == [(hf, True, "transcribe", "en")]
        # max(len("ab, c"), len(" ab, c")) with the char-per-token fake.
        assert budget.count_tokens("ab, c") == 6


class TestRealTokenizerWindow:
    """Large-v2 tokenizer: the boundary at exactly 222/223/224 tokens."""

    @pytest.mark.parametrize("case", FITS, ids=[c["name"] for c in FITS])
    def test_golden_fits_under_the_real_window(self, case: dict[str, Any]) -> None:
        got = prompt.render_prompt(case["prompt_terms"], case["reserved_terms"], _real_budget())
        assert got == case["expected"]

    @pytest.mark.parametrize("target", [222, 223, 224])
    def test_boundary(self, target: int) -> None:
        encode = _real_encode()
        budget = _real_budget()

        def count(terms: list[str]) -> int:
            return int(prompt.engine_prompt_tokens(encode, ", ".join(terms)))

        # Grow a base of single-token words, then find a final term landing the
        # rendered prompt on exactly ``target`` tokens.
        base: list[str] = []
        while count([*base, "information"]) <= target - 4:
            base.append("information")
        candidates = ["a", "ab", "information", "informational", "Okonkwo", "Bartholomew",
                      "Thiruvananthapuram", "Llanfairpwllgwyngyll", "x y", "x y z", "a b c d"]
        final = next((c for c in candidates if count([*base, c]) == target), None)
        assert final is not None, f"no candidate lands on {target} tokens"
        got = prompt.render_prompt([*base, final], [], budget)
        if target <= LARGE_V2_WINDOW:
            assert got == ", ".join([*base, final])
        else:
            assert got == ", ".join(base)
        assert got is not None and budget.count_tokens(got) <= LARGE_V2_WINDOW

    def test_reserved_terms_survive_an_over_window_vocabulary(self) -> None:
        budget = _real_budget()
        names = [f"Person{i} Surname{i}" for i in range(120)]
        got = prompt.render_prompt(names, ["Zed Okafor"], budget)
        assert got is not None
        assert got.endswith(", Zed Okafor")
        assert got.startswith("Person0 Surname0, ")
        assert budget.count_tokens(got) <= LARGE_V2_WINDOW


    def test_stops_and_early_out_match_the_loop_without_them(self) -> None:
        """Real tokenizer: an over-window vocabulary selects exactly what the
        loop without the stop selects, and a fitting one renders as before."""
        budget = _real_budget()
        rng = random.Random(74303)
        evidence = [(c["prompt_terms"], c["reserved_terms"]) for c in FITS + BINDS]
        evidence.append(([f"Person{i} Surname{i}" for i in range(120)], ["Zed Okafor"]))
        over_window = 0
        for terms, reserved in evidence + [_random_vocabulary(rng) for _ in range(300)]:
            got = prompt.render_prompt(terms, reserved, budget)
            legacy = _initial_prompt(tuple(terms), tuple(reserved))
            if legacy is None or budget.count_tokens(legacy) <= LARGE_V2_WINDOW:
                assert got == legacy
            else:
                over_window += 1
                assert got == _greedy_without_stop(terms, reserved, budget)
        assert over_window >= 50


class TestRequestContract:
    def test_terms_and_initial_prompt_are_mutually_exclusive(self) -> None:
        extras: list[dict[str, list[str]]] = [{"prompt_terms": ["a"]}, {"reserved_terms": []}]
        for extra in extras:
            with pytest.raises(ValidationError, match="mutually exclusive"):
                whisper_schemas.TranscribeRequest.model_validate(
                    {"path": "a.wav", "initial_prompt": "x", **extra}
                )

    def test_terms_accepted_without_initial_prompt(self) -> None:
        request = whisper_schemas.TranscribeRequest.model_validate(
            {"path": "a.wav", "prompt_terms": ["a", "b"], "reserved_terms": ["c"]}
        )
        assert request.prompt_terms == ["a", "b"]
        assert request.reserved_terms == ["c"]
        assert request.initial_prompt is None

    def test_legacy_request_unchanged(self) -> None:
        request = whisper_schemas.TranscribeRequest.model_validate(
            {"path": "a.wav", "initial_prompt": "Foo, Bar"}
        )
        assert request.initial_prompt == "Foo, Bar"
        assert request.prompt_terms is None and request.reserved_terms is None

    def test_non_string_term_rejected(self) -> None:
        with pytest.raises(ValidationError):
            whisper_schemas.TranscribeRequest.model_validate(
                {"path": "a.wav", "prompt_terms": [1]}
            )

    def test_response_always_carries_prompt_provenance(self) -> None:
        response = whisper_schemas.TranscribeResponse(
            language="en",
            duration_seconds=1.0,
            transcript="",
            confidence=0.8,
            segments=[],
            words=[],
        )
        dumped = response.model_dump()
        assert "initial_prompt_used" in dumped and dumped["initial_prompt_used"] is None
        assert "prompt_tokens" in dumped and dumped["prompt_tokens"] is None

    def test_char_caps_agree(self) -> None:
        field = whisper_schemas.TranscribeRequest.model_fields["initial_prompt"]
        max_lengths = [m.max_length for m in field.metadata if hasattr(m, "max_length")]
        assert max_lengths == [prompt.INITIAL_PROMPT_MAX_CHARS]
        assert sidecar.MAX_VOCABULARY_CHARS == prompt.INITIAL_PROMPT_MAX_CHARS


class _RecordingBackend:
    kind = "legacy_file"

    def __init__(self, budget: Any) -> None:
        self.prompt_budget = budget
        self.options: list[Any] = []

    def transcribe_file(self, audio_path: str, options: Any) -> Any:
        self.options.append(options)
        return transcription.assemble_transcription_output(
            [],
            language="en",
            duration_seconds=1.0,
            initial_prompt_used=options.initial_prompt or None,
        )


class TestFacade:
    def test_terms_are_rendered_into_the_window(self) -> None:
        backend = _RecordingBackend(_budget(_utf8_bytes, 10))
        facade = transcription.WhisperTranscriber(backend=backend)
        out = facade.transcribe(
            "x.wav", None, None, True, prompt_terms=["aaaa", "bbbb", "cccc"],
            reserved_terms=[],
        )
        assert backend.options[0].initial_prompt == "aaaa, bbbb"
        assert out.initial_prompt_used == "aaaa, bbbb"
        assert out.prompt_tokens == 10

    def test_empty_terms_send_no_prompt(self) -> None:
        backend = _RecordingBackend(_budget(_utf8_bytes, 10))
        facade = transcription.WhisperTranscriber(backend=backend)
        out = facade.transcribe("x.wav", None, None, True, prompt_terms=[], reserved_terms=[])
        assert backend.options[0].initial_prompt is None
        assert out.initial_prompt_used is None and out.prompt_tokens is None

    def test_legacy_string_passes_through_unbounded(self) -> None:
        """The legacy ``initial_prompt`` path is not re-rendered or trimmed,
        even past the window; only its token count is reported."""
        backend = _RecordingBackend(_budget(_utf8_bytes, 3))
        facade = transcription.WhisperTranscriber(backend=backend)
        out = facade.transcribe("x.wav", "en", "Foo, Bar", True)
        assert backend.options[0].initial_prompt == "Foo, Bar"
        assert out.initial_prompt_used == "Foo, Bar"
        assert out.prompt_tokens == 8

    def test_both_forms_rejected(self) -> None:
        facade = transcription.WhisperTranscriber(backend=_RecordingBackend(UNBOUNDED))
        with pytest.raises(ValueError, match="mutually exclusive"):
            facade.transcribe("x.wav", "en", "Foo", True, prompt_terms=["a"])

    def test_terms_need_a_loaded_budget(self) -> None:
        facade = transcription.WhisperTranscriber(backend=_RecordingBackend(None))
        with pytest.raises(RuntimeError, match="prompt budget unavailable"):
            facade.transcribe("x.wav", "en", None, True, prompt_terms=["a"])


@contextmanager
def _stub_av(monkeypatch: pytest.MonkeyPatch) -> Any:
    av = ModuleType("av")

    @contextmanager
    def _open(path: str):  # type: ignore[no-untyped-def]
        yield SimpleNamespace(streams=SimpleNamespace(audio=[object()]))

    av.open = _open  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "av", av)
    yield


class _FakeDecoder:
    def __init__(self) -> None:
        self.kwargs: list[dict[str, Any]] = []
        self.model = SimpleNamespace(is_multilingual=True)

    def transcribe(self, audio_path: str, **kwargs: Any) -> Any:
        self.kwargs.append(kwargs)
        return iter([]), SimpleNamespace(
            language="en", language_probability=1.0, duration=1.0
        )


class TestEngineCallSiteCapture:
    """``initial_prompt_used`` is read back from what the decode received."""

    @pytest.mark.parametrize("vad_filter", [True, False])
    @pytest.mark.parametrize("given, used", [("Foo, Bar", "Foo, Bar"), ("", None), (None, None)])
    def test_ct2_legacy(
        self, monkeypatch: pytest.MonkeyPatch, vad_filter: bool, given: str | None,
        used: str | None,
    ) -> None:
        backend = whisper_ct2_legacy.Ct2LegacyBackend(device="cpu")
        decoder = _FakeDecoder()
        backend.model = decoder
        backend.pipeline = decoder
        backend.is_initialized = True
        options = load_service_module("whisper", "backends").TranscribeOptions(
            language="en", initial_prompt=given, vad_filter=vad_filter
        )
        with _stub_av(monkeypatch):
            out = backend.transcribe_file("x.wav", options)
        assert out.initial_prompt_used == used
        assert decoder.kwargs[0].get("initial_prompt") == used

    @pytest.mark.parametrize("given, used", [("Foo, Bar", "Foo, Bar"), ("", None)])
    def test_ct2_raw(self, given: str, used: str | None) -> None:
        backend = whisper_ct2.Ct2Backend(device="cpu")
        decoder = _FakeDecoder()
        backend.model = decoder
        options = load_service_module("whisper", "backends").TranscribeOptions(
            language="en", initial_prompt=given, vad_filter=False
        )
        raw = backend.transcribe_raw("x.wav", options)
        assert raw.initial_prompt_used == used
        assert decoder.kwargs[0].get("initial_prompt") == used

    @pytest.mark.parametrize("given, used", [("Foo, Bar", "Foo, Bar"), ("", None), (None, None)])
    def test_ct2_batched(
        self, monkeypatch: pytest.MonkeyPatch, given: str | None, used: str | None
    ) -> None:
        """``decode_windows`` reports the ``initial_prompt`` its
        ``TranscriptionOptions`` carried into every ``pipeline.forward`` call."""
        import numpy as np

        fw = ModuleType("faster_whisper")
        fw_audio = ModuleType("faster_whisper.audio")
        fw_tok = ModuleType("faster_whisper.tokenizer")
        fw_transcribe = ModuleType("faster_whisper.transcribe")
        fw_audio.pad_or_trim = lambda feature: feature  # type: ignore[attr-defined]
        fw_tok.Tokenizer = lambda *args, **kwargs: SimpleNamespace()  # type: ignore[attr-defined]
        fw_transcribe.TranscriptionOptions = SimpleNamespace  # type: ignore[attr-defined]
        fw_transcribe.Segment = SimpleNamespace  # type: ignore[attr-defined]
        fw_transcribe.Word = SimpleNamespace  # type: ignore[attr-defined]
        fw_transcribe.get_suppressed_tokens = (  # type: ignore[attr-defined]
            lambda tokenizer, tokens: list(tokens)
        )
        for name, module in (
            ("faster_whisper", fw),
            ("faster_whisper.audio", fw_audio),
            ("faster_whisper.tokenizer", fw_tok),
            ("faster_whisper.transcribe", fw_transcribe),
        ):
            monkeypatch.setitem(sys.modules, name, module)

        forwarded: list[Any] = []

        def forward(features: Any, tokenizer: Any, metadata: Any, options: Any) -> Any:
            forwarded.append(options)
            return [[] for _ in metadata]

        backend = whisper_ct2.Ct2Backend(device="cpu", batch_size=2)
        backend.model = SimpleNamespace(
            feature_extractor=lambda audio: np.zeros((80, 11), dtype="float32"),
            model=SimpleNamespace(is_multilingual=True, n_mels=80),
            hf_tokenizer=object(),
        )
        backend.pipeline = SimpleNamespace(forward=forward, last_speech_timestamp=0.0)
        windows = [
            whisper_ct2.SpeechWindow(audio=np.zeros(160, dtype="float32")) for _ in range(3)
        ]
        options = load_service_module("whisper", "backends").TranscribeOptions(
            language="en", initial_prompt=given, vad_filter=True
        )
        raw = backend.decode_windows(windows, options)
        assert len(forwarded) == 2  # 3 windows in batches of 2
        assert [o.initial_prompt for o in forwarded] == [used, used]
        assert raw.initial_prompt_used == used

    def test_raw_result_defaults_none(self) -> None:
        assert whisper_ct2.RawResult().initial_prompt_used is None

    def test_backends_start_without_a_budget(self) -> None:
        assert whisper_ct2_legacy.Ct2LegacyBackend(device="cpu").prompt_budget is None
        assert whisper_ct2.Ct2Backend(device="cpu").prompt_budget is None

