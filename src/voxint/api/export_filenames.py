"""Download filenames for transcript exports (the ``Content-Disposition`` header).

Each export is named after the recording, with a word for which copy it is, so
two downloads from the same menu never overwrite each other: ``interview -
reading.txt`` and ``interview - timed.txt``, ``interview.srt``. A non-default
text variant or a translation is added in brackets (``interview - reading
(raw).txt``, ``interview - timed (fr).md``). A copy with the filler words left
out says so (``interview - reading, no fillers.txt``, #880), so it never shares
a name with the copy that keeps them.

The recording name is the file's basename with its extension dropped. It is
operator- or uploader-controlled, so it is cleaned before it reaches a header:
control and bidi characters, quotes, backslashes and the characters Windows
refuses in a filename are replaced, and the length is capped. The header carries
an ASCII ``filename=`` for old clients plus an RFC 5987 ``filename*`` with the
full UTF-8 name, which every current browser prefers.
"""

from __future__ import annotations

import re
import unicodedata
from urllib.parse import quote

from voxint.api.presentation import friendly_media_label

# Characters that break a quoted header value or that Windows will not accept
# in a filename, plus the control/bidi family the console strips elsewhere.
_UNSAFE = re.compile(
    '[\\x00-\\x1f\\x7f-\\x9f"\\\\/:*?<>|'
    "\\u200b-\\u200f\\u202a-\\u202e\\u2066-\\u2069\\ufeff]+"
)
_SPACES = re.compile(r"\s+")
# Long enough for any real recording name. Counted in UTF-8 bytes so that,
# with the suffix and extension added, the name stays under the 255-byte
# filename limit of common filesystems.
_MAX_STEM_BYTES = 150
_FALLBACK_STEM = "transcript"


def recording_stem(source_path: str) -> str:
    """The recording's filename without its extension, safe for a header.

    Falls back to "transcript" when nothing printable is left.
    """
    name = friendly_media_label(None, source_path)
    dot = name.rfind(".")
    if dot > 0:
        name = name[:dot]
    cleaned = _SPACES.sub(" ", _UNSAFE.sub(" ", name)).strip(" .")
    while len(cleaned.encode("utf-8")) > _MAX_STEM_BYTES:
        cleaned = cleaned[:-1]
    cleaned = cleaned.rstrip(" .")
    return cleaned or _FALLBACK_STEM


def _compose(
    stem: str, extension: str, *, timestamps: bool, variant: str | None, lang: str | None,
    no_fillers: bool = False,
) -> str:
    name = stem
    if extension in ("txt", "md"):
        name += " - timed" if timestamps else " - reading"
        if no_fillers:
            name += ", no fillers"
    # The variant is an enum value and the language code was validated by the
    # export, but both still pass through the same cleaning as the stem.
    raw_tags = (variant if variant != "corrected" else None, lang)
    tags = [_UNSAFE.sub("", t).strip() for t in raw_tags if t]
    tags = [t for t in tags if t]
    if tags:
        name += f" ({', '.join(tags)})"
    return f"{name}.{extension}"


def export_filename(
    source_path: str,
    extension: str,
    *,
    timestamps: bool = True,
    variant: str | None = None,
    lang: str | None = None,
    no_fillers: bool = False,
) -> str:
    """The download name for one export.

    ``extension`` is the route's format (``txt``, ``md``, ``srt``, ``vtt``,
    ``json`` or ``rttm``). Only txt and md come as a reading copy or a timed
    copy, so only they get the "reading"/"timed" word. ``variant`` is the text
    variant (``None`` or "corrected" adds nothing, since that is the default
    download), ``lang`` a translation's language code, and ``no_fillers`` marks
    a txt or md copy asked for with ``fillers=drop``.
    """
    return _compose(
        recording_stem(source_path), extension,
        timestamps=timestamps, variant=variant, lang=lang, no_fillers=no_fillers,
    )


def _ascii_stem(stem: str) -> str:
    """An ASCII-only spelling of a cleaned stem, for the legacy ``filename=``."""
    decomposed = unicodedata.normalize("NFKD", stem)
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii")
    # NFKD folds fullwidth punctuation (U+FF02, U+FF0F, U+FF3C, ...) into the
    # very characters the stem cleaning removed, so clean the ASCII form again.
    ascii_only = _SPACES.sub(" ", _UNSAFE.sub(" ", ascii_only)).strip(" .")
    return ascii_only or _FALLBACK_STEM


def export_disposition(
    source_path: str,
    extension: str,
    *,
    timestamps: bool = True,
    variant: str | None = None,
    lang: str | None = None,
    no_fillers: bool = False,
) -> str:
    """The ``Content-Disposition: attachment`` value for one export.

    ``filename=`` is the ASCII spelling (accents dropped, a name with no ASCII
    letters at all becomes "transcript"); ``filename*`` is the full UTF-8 name.
    """
    stem = recording_stem(source_path)
    utf8 = _compose(
        stem, extension, timestamps=timestamps, variant=variant, lang=lang,
        no_fillers=no_fillers,
    )
    fallback = _compose(
        _ascii_stem(stem), extension, timestamps=timestamps, variant=variant, lang=lang,
        no_fillers=no_fillers,
    )
    encoded = quote(utf8, safe="")
    return f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{encoded}"
