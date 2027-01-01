"""The Home area: the console landing page at ``/`` (Console 2.0 R1, #210).

Home answers "what needs my attention and how do I add a recording": the
needs-attention cards, the quick actions, the windowed activity counts, and a
recent-activity feed. Read-only; the queries live in
:mod:`voxint.api.home_query` and :mod:`voxint.api.stats_query` (the latter
shared with ``voxint stats``, so the two surfaces agree for the same window).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Final

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from sqlalchemy.orm import Session

from voxint.adjudication.resolver import adjudication_queue
from voxint.api.csrf import CSRF_TUTORIAL, mint_csrf_token
from voxint.api.home_query import group_activity, recent_activity
from voxint.api.routers.deps import (
    CurrentUserDep,
    SessionDep,
    require_onboarded,
    templates,
)
from voxint.api.routers.jobs import current_service_outage
from voxint.api.stats_query import run_status_counts, windowed_counts
from voxint.api.tutorial_view import tutorial_start_path
from voxint.app_settings import get_app_settings, ready_tutorial_run_id
from voxint.config import Settings
from voxint.db.models import RunStatus, UserRole
from voxint.speakers.matching import gates_from_settings
from voxint.tutorial.progress import TutorialVoiceSummary, tutorial_voice_summary
from voxint.tutorial.steps import STEP_COPY, TutorialStep

router = APIRouter(dependencies=[Depends(require_onboarded)])

_WINDOWS: Final[tuple[tuple[str, str, timedelta | None], ...]] = (
    ("hour", "1h", timedelta(hours=1)),
    ("day", "24h", timedelta(hours=24)),
    ("week", "7d", timedelta(days=7)),
    ("all", "All time", None),
)
_DEFAULT_WINDOW: Final[str] = "day"

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _date_summary(now: datetime) -> str:
    weekday = _WEEKDAYS[now.weekday()]
    return f"{weekday}, {now.strftime('%b')} {now.day} UTC"


def _tour_card(request: Request, session: Session, role: str) -> dict[str, str] | None:
    """The first-run "take the tour" card, or ``None`` when it should not show.

    Shown only while a tutorial run is available and the tour is neither finished
    nor closed (``tutorial_completed_at`` is unset; finishing the tour and the
    card's own Close button both stamp it), and only to an admin: the tour's
    Finish and the card's Close post to the admin-only Settings routes.
    """
    if role != UserRole.ADMIN.value:
        return None
    run_id = ready_tutorial_run_id(session)
    if run_id is None:
        return None
    row = get_app_settings(session)
    if row is not None and row.tutorial_completed_at is not None:
        return None
    return {
        "start_href": tutorial_start_path(request, session, run_id),
        "csrf_tutorial": mint_csrf_token(request.app.state.csrf_secret, CSRF_TUTORIAL),
    }


def _tour_finished(request: Request, session: Session) -> TutorialVoiceSummary | None:
    """What the tour's finish message reports, or ``None`` when it should not show.

    Finishing the tour lands here as ``/?tutorial=done`` (#893). The message
    shows only while the completion stamp is set and the tutorial run is still
    there, so a bookmarked or typed ``?tutorial=done`` on an untaken tour shows
    nothing. Hiding the Home card sets the same stamp, so that URL typed after
    hiding still shows it (as the old Settings banner did). The summary says
    what was actually done on the sample (#880).
    """
    if request.query_params.get("tutorial") != TutorialStep.DONE.value:
        return None
    run_id = ready_tutorial_run_id(session)
    if run_id is None:
        return None
    row = get_app_settings(session)
    if row is None or row.tutorial_completed_at is None:
        return None
    return tutorial_voice_summary(session, run_id)


# Outcome codes the tour card's Hide form can come back with (PRG from
# POST /settings/tutorial/dismiss). Read from a closed set, never echoed.
_TOUR_NOTICES: Final[dict[str, str]] = {
    "expired": (
        "The page had been open too long, so the tour card was not hidden. "
        "Click Hide this again."
    ),
    "unavailable": (
        "The tutorial sample is not set up any more, so there is no tour to hide. "
        "You can set it up again from Settings."
    ),
}


@router.get("/", name="home")
def home(
    request: Request,
    identity: CurrentUserDep,
    session: SessionDep,
    window: str | None = None,
) -> Response:
    now = datetime.now(UTC)
    known = {value for value, _, _ in _WINDOWS}
    window_invalid = window is not None and window not in known
    selected = window if window in known else _DEFAULT_WINDOW
    span = next(s for value, _, s in _WINDOWS if value == selected)
    since = None if span is None else now - span

    settings: Settings = request.app.state.settings
    queue = adjudication_queue(session, gates=gates_from_settings(settings))
    status_counts = run_status_counts(session)

    context = {
        "request": request,
        "active_nav": "home",
        "now": now,
        "date_iso": now.isoformat(),
        "date_summary": _date_summary(now),
        "window": selected,
        "window_invalid": window_invalid,
        "windows": [(value, label) for value, label, _ in _WINDOWS],
        "counts": windowed_counts(session, since=since),
        "review_backlog": len(queue),
        "unresolved_voices": sum(entry.unresolved_labels for entry in queue),
        "failed_runs": status_counts.get(RunStatus.FAILED.value, 0),
        # #893: the same model-service banner the Runs page shows.
        "service_outage": current_service_outage(session, settings),
        # The folder manager lives on the Media tab when the tabbed settings are
        # on, and on the single legacy page otherwise.
        "folders_href": (
            "/settings/media#folders" if settings.console_settings_enabled else "/settings#folders"
        ),
        "tour_card": _tour_card(request, session, identity.role),
        "tour_finished": _tour_finished(request, session),
        "tour_done_copy": STEP_COPY[TutorialStep.DONE],
        "tour_notice": _TOUR_NOTICES.get(request.query_params.get("tour") or ""),
        "activity": group_activity(
            recent_activity(
                session,
                limit=30,
                gates=gates_from_settings(settings),
                activity=settings.console_activity_enabled,
            )
        )[:10],
    }
    return templates.TemplateResponse(request, "home/home.html", context)
