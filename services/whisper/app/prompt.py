"""Vocabulary prompt rendering bounded by the engine's prompt token window (#743).

Pure and dependency-free (no faster-whisper, no torch, no ``app.*`` imports) so
the contract tests and the app's test fakes can load it from its file path.

faster-whisper 1.2.1 keeps only the LAST ``max_length // 2 - 1`` prompt tokens
(``WhisperModel.get_prompt``: ``previous_tokens[-(max_length // 2 - 1):]``),
223 for the large models. A prompt rendered under a character cap alone can run
past that window, and then its head terms are sent but never decoded. This
module selects whole terms so the rendered prompt stays inside BOTH the
character cap and the token window, which makes the prompt the service submits
the prompt the engine decodes with.

The rendering is the renderer the app used before #743 (``_initial_prompt``
in ``voxint.pipeline.stages.transcribe``): reserved terms get budget first,
then the other terms in the given order, whole terms only, a term that does not
fit is skipped (a later, shorter one may still fit), joined with ", ", other
terms first and reserved terms last. ``render_prompt`` computes that char-only
rendering first and returns it unchanged whenever it fits the token window, so
a fitting vocabulary renders byte for byte as before by construction. The
golden fixture ``tests/contracts/fixtures/whisper_prompt_golden.json`` and a
seeded old-vs-new test against a frozen copy of the old renderer pin it.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

# Whisper biases toward, and can hallucinate from, an over-long prompt, so the
# rendered prompt is also capped in characters. Same value as the legacy
# ``initial_prompt`` request field's max_length and the app's sidecar bound.
INITIAL_PROMPT_MAX_CHARS = 2000

# The faster-whisper release whose prompt handling this module was verified
# against: ``WhisperModel.get_prompt``'s ``previous_tokens[-(max_length // 2 -
# 1):]`` slice, the batched path's ``encode(initial_prompt)`` and the
# sequential path's ``encode(" " + initial_prompt.strip())``. A contract test
# pins every whisper requirements file to this version, so a bump fails until
# those three are re-verified and this constant is moved.
FASTER_WHISPER_VERIFIED_VERSION = "1.2.1"


def prompt_token_window(max_length: int) -> int:
    """How many trailing prompt tokens faster-whisper keeps for a model whose
    decoder ``max_length`` is ``max_length`` (448 -> 223)."""
    return max_length // 2 - 1


def engine_prompt_tokens(encode: Callable[[str], Sequence[int]], prompt: str) -> int:
    """Token count of ``prompt`` on whichever decode path tokenizes it longer.

    The batched (VAD) path encodes the prompt as given; the sequential
    (``vad_filter=false``) path encodes ``" " + prompt.strip()``. Bounding by
    the larger of the two keeps the prompt whole on both paths, so one rendered
    prompt is valid whichever path the request takes.
    """
    return max(len(encode(prompt)), len(encode(" " + prompt.strip())))


@dataclass(frozen=True)
class PromptBudget:
    """The loaded engine's prompt limits: a token counter and its window."""

    count_tokens: Callable[[str], int]
    token_window: int
    max_chars: int = INITIAL_PROMPT_MAX_CHARS


def budget_from_model(model: Any) -> PromptBudget:
    """Build the budget from a loaded faster-whisper ``WhisperModel``: its own
    tokenizer (``Tokenizer.encode``, the function both decode paths call) and
    its own ``max_length``. faster-whisper is imported lazily so this module
    stays importable without it."""
    from faster_whisper.tokenizer import Tokenizer

    multilingual = model.model.is_multilingual
    # encode() is language-independent; a multilingual Tokenizer only needs a
    # valid language code to construct.
    tokenizer = Tokenizer(
        model.hf_tokenizer,
        multilingual,
        task="transcribe",
        language="en" if multilingual else None,
    )

    def count(prompt: str) -> int:
        return engine_prompt_tokens(tokenizer.encode, prompt)

    return PromptBudget(
        count_tokens=count, token_window=prompt_token_window(model.max_length)
    )


def _select(
    prompt_terms: Sequence[str],
    reserved_terms: Sequence[str],
    max_chars: int,
    budget: PromptBudget | None,
) -> str | None:
    """Whole-term selection under the char cap and, when ``budget`` is given,
    its token window. With ``budget=None`` this is exactly the pre-#743 app
    renderer: reserved terms get budget first, then the other terms in order,
    a term that does not fit is skipped (a later, shorter one may still fit),
    joined with ", ", other terms first and reserved terms last."""
    reserved_set = set(reserved_terms)
    others = [term for term in prompt_terms if term not in reserved_set]
    selected_reserved: list[str] = []
    selected_other: list[str] = []
    length = 0
    for pool, selected in ((reserved_terms, selected_reserved), (others, selected_other)):
        for term in pool:
            addition = len(term) + (2 if selected_reserved or selected_other else 0)
            if length + addition > max_chars:
                continue
            selected.append(term)
            if budget is not None:
                tokens = budget.count_tokens(", ".join(selected_other + selected_reserved))
                if tokens > budget.token_window:
                    selected.pop()
                    continue
                if tokens == budget.token_window:
                    # The window is full. A further term lengthens the prompt
                    # by at least ", ", which adds at least one token, so it
                    # could only be rejected: stop instead of paying two
                    # encodes per remaining term. A test checks the stop
                    # against a loop without it.
                    combined = selected_other + selected_reserved
                    return ", ".join(combined)
            length += addition
    combined = selected_other + selected_reserved
    return ", ".join(combined) if combined else None


def render_prompt(
    prompt_terms: Sequence[str], reserved_terms: Sequence[str], budget: PromptBudget
) -> str | None:
    """Render the vocabulary as an ``initial_prompt`` that fits ``budget``.

    Returns None when no term is selected (including empty inputs). Reserved
    terms already present in ``reserved_terms`` are removed from
    ``prompt_terms``; duplicates within one list are kept, as before #743.

    Byte identity with the pre-#743 renderer holds by construction: the
    char-only rendering is computed first and returned unchanged whenever its
    engine token count fits the window. Only a vocabulary whose char-only
    rendering overruns the window goes through token-aware selection.
    """
    legacy = _select(prompt_terms, reserved_terms, budget.max_chars, None)
    if legacy is None or budget.count_tokens(legacy) <= budget.token_window:
        return legacy
    return _select(prompt_terms, reserved_terms, budget.max_chars, budget)
