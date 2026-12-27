"""Transcript download filenames (UX audit P9): distinct, human, header-safe."""

from urllib.parse import unquote

import pytest

from voxint.api.export_filenames import export_disposition, export_filename, recording_stem

UPLOAD = "incoming/3f9a/interview.wav"


def test_every_menu_download_has_its_own_name() -> None:
    names = [
        export_filename(UPLOAD, "txt", timestamps=False),
        export_filename(UPLOAD, "txt", timestamps=True),
        export_filename(UPLOAD, "md", timestamps=False),
        export_filename(UPLOAD, "md", timestamps=True),
        export_filename(UPLOAD, "srt"),
        export_filename(UPLOAD, "vtt"),
        export_filename(UPLOAD, "json"),
        export_filename(UPLOAD, "rttm"),
    ]
    assert names == [
        "interview - reading.txt",
        "interview - timed.txt",
        "interview - reading.md",
        "interview - timed.md",
        "interview.srt",
        "interview.vtt",
        "interview.json",
        "interview.rttm",
    ]
    assert len(set(names)) == len(names)


@pytest.mark.parametrize(
    "variant, lang, expected",
    [
        (None, None, "interview - reading.txt"),
        ("corrected", None, "interview - reading.txt"),
        ("enhanced", None, "interview - reading (enhanced).txt"),
        ("raw", None, "interview - reading (raw).txt"),
        ("cleaned", None, "interview - reading (cleaned).txt"),
        ("corrected", "fr", "interview - reading (fr).txt"),
    ],
)
def test_variant_and_translation_are_named(
    variant: str | None, lang: str | None, expected: str
) -> None:
    assert export_filename(UPLOAD, "txt", timestamps=False, variant=variant, lang=lang) == expected


@pytest.mark.parametrize(
    "source_path, expected",
    [
        ("media/Council meeting 2026-03.mp3", "Council meeting 2026-03"),
        ("media/a%20b.wav", "a b"),
        ('media/say "hi"\r\n.wav', "say hi"),
        ("media/a:b*c?d<e>f|g.wav", "a b c d e f g"),
        ("media/\u202eevil\u202c.wav", "evil"),
        ("media/.hidden", "hidden"),
        ("media/no-extension", "no-extension"),
        ("media/....wav", "transcript"),
    ],
)
def test_recording_stem_is_cleaned(source_path: str, expected: str) -> None:
    assert recording_stem(source_path) == expected


def test_recording_stem_is_capped() -> None:
    assert len(recording_stem("media/" + "x" * 500 + ".wav")) == 150


def test_recording_stem_cap_counts_utf8_bytes() -> None:
    stem = recording_stem("media/" + "会" * 200 + ".wav")
    assert len(stem.encode("utf-8")) <= 150
    assert stem == "会" * 50


@pytest.mark.parametrize("char", ["\uff02", "\uff3c", "\uff0f", "\ufe55"])
def test_ascii_fallback_drops_folded_fullwidth_punctuation(char: str) -> None:
    value = export_disposition(f"media/a{char}b{char}c.wav", "txt")
    fallback = value.split('filename="', 1)[1].split('"; filename*=', 1)[0]
    assert not set(fallback) & set('"\\/:')
    assert fallback == "a b c - timed.txt"
    assert unquote(value.split("''", 1)[1]) == f"a{char}b{char}c - timed.txt"


def test_disposition_has_ascii_fallback_and_utf8_name() -> None:
    value = export_disposition("media/Entrevista José.wav", "txt", timestamps=False)
    assert value.startswith('attachment; filename="Entrevista Jose - reading.txt"; ')
    encoded = value.split("filename*=UTF-8''", 1)[1]
    assert unquote(encoded) == "Entrevista José - reading.txt"
    assert value.isascii()


def test_disposition_for_a_name_with_no_ascii_letters() -> None:
    value = export_disposition("media/日本語.wav", "srt")
    assert 'filename="transcript.srt"' in value
    assert unquote(value.split("''", 1)[1]) == "日本語.srt"


def test_a_copy_without_fillers_says_so() -> None:
    """#880: a ``fillers=drop`` copy never shares a name with the one that keeps them."""
    assert export_filename("media/interview.wav", "txt", timestamps=False, no_fillers=True) == (
        "interview - reading, no fillers.txt"
    )
    assert export_filename(
        "media/interview.wav", "md", timestamps=True, variant="raw", no_fillers=True,
    ) == "interview - timed, no fillers (raw).md"
    # Only txt and md take the filter, so only they carry the words.
    assert export_filename("media/interview.wav", "srt", no_fillers=True) == "interview.srt"
    value = export_disposition(
        "media/Entrevista José.wav", "txt", timestamps=False, no_fillers=True,
    )
    assert value.startswith('attachment; filename="Entrevista Jose - reading, no fillers.txt"; ')
