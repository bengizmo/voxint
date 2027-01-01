"""Which console writes change a run's speakers, and the re-match precondition
they carry (#935 finding 2).

Speaker propagation can re-match a recording while it is open in an editor.
The run's ``rematch_seq`` moves whenever a re-match rewrote a label. Every
claim-gated route is marked, through ``openapi_extra``, as a speaker write or
not (a contract test walks the app and fails on an unmarked one). A speaker
write must post ``rematch_seen``, the sequence the editor last adopted:

- missing (a tab from before this check existed): 409
  ``X-Voxint-Conflict: reload``, nothing written;
- different from the run's: 409 ``X-Voxint-Conflict: rematched`` with the
  fresh labels body, nothing written.

The check runs after ``verify_claim(..., for_update=True)``, so a re-match
cannot commit between it and the write. A console write that loses a
deadlock or lock wait to a re-match is answered 409
``X-Voxint-Conflict: busy`` (:func:`busy_response`); the editor retries once
with the same nonce.
"""

from __future__ import annotations

from typing import Any, Final

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from sqlalchemy.exc import DBAPIError

# The ``openapi_extra`` key every claim-gated route carries.
SPEAKER_WRITE_KEY: Final = "x-voxint-speaker-write"
SPEAKER_WRITE: Final[dict[str, Any]] = {SPEAKER_WRITE_KEY: True}
NOT_SPEAKER_WRITE: Final[dict[str, Any]] = {SPEAKER_WRITE_KEY: False}

RELOAD_DETAIL: Final = "This page is out of date. Reload to keep working. Nothing was saved."
REMATCHED_DETAIL: Final = (
    "Voxint checked this recording again. Nothing was saved. Check the voice and try again."
)
BUSY_DETAIL: Final = "Voxint was updating this recording. Nothing was saved."

RELOAD_HEADERS: Final = {"X-Voxint-Conflict": "reload"}
REMATCHED_HEADERS: Final = {"X-Voxint-Conflict": "rematched"}
BUSY_HEADERS: Final = {"X-Voxint-Conflict": "busy"}

# Deadlock and lock-not-available: the two ways a console write loses to a
# re-match holding the run or a speaker row.
_BUSY_SQLSTATES: Final = frozenset({"40P01", "55P03"})


def reload_response() -> Response:
    return JSONResponse({"detail": RELOAD_DETAIL}, status_code=409, headers=RELOAD_HEADERS)


def is_busy_error(exc: BaseException) -> bool:
    return isinstance(exc, DBAPIError) and (
        getattr(exc.orig, "sqlstate", None) in _BUSY_SQLSTATES
    )


def is_console_write(request: Request) -> bool:
    """A write (not a GET) to a claim-gated route: one carrying the
    speaker-write marker either way."""
    if request.method in ("GET", "HEAD"):
        return False
    route = request.scope.get("route")
    extra = getattr(route, "openapi_extra", None) or {}
    return SPEAKER_WRITE_KEY in extra


def busy_response() -> Response:
    return JSONResponse({"detail": BUSY_DETAIL}, status_code=409, headers=BUSY_HEADERS)
