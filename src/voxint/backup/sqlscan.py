"""Read the SQL ``pg_restore`` writes, the way ``psql`` will, before running it.

A restore relays ``pg_restore --file=-`` into ``psql`` inside ONE transaction
that Voxint opens and commits. A dump that carries its own ``COMMIT`` (or
``ROLLBACK``, ``BEGIN``...) would break that promise half way, and a psql
backslash command (``\\!``) would run on this computer. ``pg_dump`` never
writes either, so restore reads the whole SQL first and refuses the file
before it changes anything.

The scanner splits statements at every semicolon outside quotes and comments.
psql splits at fewer places (never inside parentheses or a ``BEGIN ATOMIC``
body), so every statement psql runs starts where the scanner looks too. That
direction can only refuse a file, never miss a command. COPY data is skipped
line by line up to its ``\\.`` line, as psql does.

The scanner assumes ``standard_conforming_strings`` is on and the client
encoding is UTF-8, as every dump sets them, and refuses any statement that
mentions either setting in another form, since a change would make psql read
the rest of the file differently.
"""

import re
from collections.abc import Iterable

from voxint.backup.errors import Refused

#: Statements that start, end or split a transaction.
_TRANSACTION_WORDS = frozenset(
    {"BEGIN", "COMMIT", "END", "ROLLBACK", "ABORT", "START", "SAVEPOINT", "RELEASE", "PREPARE"}
)
#: The only psql commands a dump holds (PostgreSQL 17.6 and later).
_ALLOWED_META = re.compile(rb"\\(restrict|unrestrict) [A-Za-z0-9]+\s*")
_COPY_FROM_STDIN = re.compile(rb"\s*COPY\s+[^']+?\s+FROM\s+stdin\s*", re.IGNORECASE | re.DOTALL)
_WORD = re.compile(rb"[A-Za-z_]+")
#: Top-level statements pg_dump never writes, which would run code on their own.
_CODE_WORDS = frozenset({"DO", "CALL"})
#: The only top-level SELECTs pg_dump writes.
_ALLOWED_SELECT = re.compile(rb"\s*SELECT\s+pg_catalog\.(set_config|setval)\s*\(", re.IGNORECASE)
_SENSITIVE_SETTING = re.compile(rb"standard_conforming_strings|client_encoding", re.IGNORECASE)
_ALLOWED_SETTING = re.compile(
    rb"\s*SET\s+(standard_conforming_strings\s*(=|TO)\s*'?on'?"
    rb"|client_encoding\s*(=|TO)\s*'UTF-?8')\s*",
    re.IGNORECASE,
)
_IDENT_CHAR = re.compile(rb"[A-Za-z0-9_$\x80-\xff]")
_DOLLAR_TAG = re.compile(rb"\$([A-Za-z_\x80-\xff][A-Za-z0-9_\x80-\xff]*)?\$")
_NORMAL_SPECIAL = re.compile(rb"['\"$;\\]|--|/\*")
_COMMENT_EDGE = re.compile(rb"/\*|\*/")
_ESTRING_SPECIAL = re.compile(rb"\\.|'", re.DOTALL)
_QUOTE = re.compile(rb"'")
#: Statement text kept for the checks; a longer statement keeps its start.
_KEEP = 8192

_NOT_RESTORED = "It was not restored, and nothing was changed."


def _refuse(reason: str) -> Refused:
    return Refused(
        f"This backup's database part {reason}, which a Voxint backup never does. " + _NOT_RESTORED
    )


class _Scanner:
    def __init__(self) -> None:
        self.copy = False
        self.state = "normal"  # normal | single | estring | double | dollar | comment
        self.tag = b""
        self.depth = 0
        self.stmt = bytearray()
        #: The statement's first word, kept apart from the (capped) text.
        self.word: bytes | None = None
        self.overlong = False
        self.sensitive = False
        self.copy_pending = False

    # -- statement text ---------------------------------------------------- #
    def _keep(self, data: bytes) -> None:
        if _SENSITIVE_SETTING.search(data):
            self.sensitive = True
        if self.word is None:
            lead = data.lstrip()
            if lead:
                m = _WORD.match(lead)
                self.word = m.group().upper() if m else b""
        if len(self.stmt) + len(data) > _KEEP:
            self.overlong = True
        if len(self.stmt) < _KEEP:
            self.stmt += data[: _KEEP - len(self.stmt)]

    def _end_statement(self) -> None:
        stmt = bytes(self.stmt)
        word = (self.word or b"").decode()
        overlong = self.overlong
        sensitive = self.sensitive
        self.stmt.clear()
        self.word, self.overlong, self.sensitive = None, False, False
        if word in _TRANSACTION_WORDS:
            raise _refuse(f"contains its own transaction command ({word})")
        if word in _CODE_WORDS:
            raise _refuse(f"contains a {word} command")
        if sensitive and (overlong or not _ALLOWED_SETTING.fullmatch(stmt)):
            raise _refuse("changes a setting that decides how the rest of it is read")
        if word == "SELECT" and not _ALLOWED_SELECT.match(stmt):
            raise _refuse("contains a SELECT command")
        if word == "COPY":
            if overlong or not _COPY_FROM_STDIN.fullmatch(stmt):
                raise _refuse("contains a COPY command that reads or writes outside the backup")
            self.copy_pending = True

    # -- one line ---------------------------------------------------------- #
    def line(self, line: bytes) -> None:
        if self.copy:
            if line.rstrip(b"\r\n") == b"\\.":
                self.copy = False
            return
        if b"\0" in line:
            # psql stops reading a line at a NUL and joins the next one, so
            # it would run something other than what this scan sees.
            raise _refuse("contains a NUL byte outside its table data")
        pos = 0
        end = len(line)
        while pos < end:
            if self.state == "normal":
                m = _NORMAL_SPECIAL.search(line, pos)
                if m is None:
                    self._text(line[pos:])
                    break
                self._text(line[pos : m.start()])
                tok = m.group()
                pos = m.end()
                if tok == b";":
                    self._end_statement()
                    if self.copy_pending:
                        if line[pos:].strip():
                            raise _refuse(
                                "contains a COPY command that reads or writes outside the backup"
                            )
                        self.copy_pending = False
                        self.copy = True
                        return
                elif tok == b"--":
                    return
                elif tok == b"/*":
                    self.state, self.depth = "comment", 1
                elif tok == b"\\":
                    if self.word is not None or not _ALLOWED_META.fullmatch(line[m.start() :]):
                        raise _refuse("contains psql commands")
                    return
                elif tok == b"'":
                    before = line[m.start() - 1 : m.start()] if m.start() else b""
                    before2 = line[m.start() - 2 : m.start() - 1] if m.start() > 1 else b""
                    e_prefix = before in (b"E", b"e") and not _IDENT_CHAR.fullmatch(before2 or b" ")
                    self.state = "estring" if e_prefix else "single"
                    self._keep(tok)
                elif tok == b'"':
                    self.state = "double"
                    self._keep(tok)
                elif tok == b"$":
                    start = m.start()
                    prev = line[start - 1 : start] if start else b""
                    tag = _DOLLAR_TAG.match(line, start)
                    if tag is not None and not (prev and _IDENT_CHAR.fullmatch(prev)):
                        self.state, self.tag = "dollar", tag.group()
                        self._keep(tag.group())
                        pos = tag.end()
                    else:
                        self._keep(tok)
            elif self.state in ("single", "estring"):
                pos = self._string(line, pos)
            elif self.state == "double":
                close = line.find(b'"', pos)
                if close < 0:
                    self._keep(line[pos:])
                    break
                self._keep(line[pos : close + 1])
                pos = close + 1
                if line[pos : pos + 1] == b'"':  # "" inside an identifier
                    self._keep(b'"')
                    pos += 1
                else:
                    self.state = "normal"
            elif self.state == "dollar":
                close = line.find(self.tag, pos)
                if close < 0:
                    self._keep(line[pos:])
                    break
                self._keep(line[pos : close + len(self.tag)])
                pos = close + len(self.tag)
                self.state = "normal"
            else:  # nested block comment
                m = _COMMENT_EDGE.search(line, pos)
                if m is None:
                    break
                pos = m.end()
                self.depth += 1 if m.group() == b"/*" else -1
                if self.depth == 0:
                    self.state = "normal"
                    self._keep(b" ")

    def _text(self, data: bytes) -> None:
        if data:
            self._keep(data)

    def _string(self, line: bytes, pos: int) -> int:
        while True:
            if self.state == "estring":
                m = _ESTRING_SPECIAL.search(line, pos)
            else:
                m = _QUOTE.search(line, pos)
            if m is None:
                self._keep(line[pos:])
                return len(line)
            self._keep(line[pos : m.end()])
            pos = m.end()
            if m.group() != b"'":
                continue  # a backslash escape inside E'...'
            if line[pos : pos + 1] == b"'":  # '' inside a string
                self._keep(b"'")
                pos += 1
                continue
            self.state = "normal"
            return pos

    def finish(self) -> None:
        if self.copy or self.state != "normal" or self.word is not None:
            raise _refuse("does not end where a statement ends")


def scan_restore_sql(chunks: Iterable[bytes]) -> None:
    """Refuse the dump's SQL if it holds anything a Voxint backup never does."""
    scanner = _Scanner()
    pending = b""
    for chunk in chunks:
        pending += chunk
        start = 0
        while (nl := pending.find(b"\n", start)) >= 0:
            scanner.line(pending[start : nl + 1])
            start = nl + 1
        pending = pending[start:]
    if pending:
        scanner.line(pending)
    scanner.finish()


#: pg_restore's header turns lock waits off for the rest of the session; the
#: restore keeps its own limit instead, so a stuck lock rolls back.
_DUMP_LOCK_TIMEOUT = b"\nSET lock_timeout = 0;\n"
#: The header sits in the first few hundred bytes; only look there.
_HEADER_BYTES = 4096


def rewrite_lock_timeout(first_chunk: bytes, timeout: str = "10s") -> bytes:
    """Replace the header's ``SET lock_timeout = 0`` with Voxint's limit."""
    at = first_chunk.find(_DUMP_LOCK_TIMEOUT, 0, _HEADER_BYTES)
    if at < 0:
        return first_chunk
    replacement = f"\nSET lock_timeout = '{timeout}';\n".encode()
    return first_chunk[:at] + replacement + first_chunk[at + len(_DUMP_LOCK_TIMEOUT) :]
