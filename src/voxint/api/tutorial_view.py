"""The guided-tutorial banner context shared by the run and editor pages.

Moved verbatim from ``api/app.py`` in the P0b router decomposition (#151),
then remapped in #158 to target the media editor instead of the retired
review pages.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import Request
from sqlalchemy.orm import Session

from voxint.api.csrf import CSRF_CLAIM, CSRF_TUTORIAL, mint_csrf_token
from voxint.app_settings import get_app_settings, ready_tutorial_run_id
from voxint.db.models import PipelineRun, UserRole
from voxint.tutorial.steps import (
    FIRST_STEP,
    LEGACY_START_TOKEN,
    PAGE_ROUTE_NAME,
    REVIEW_CLAIM_NOTE_MULTI_USER,
    RUN_BODY_NON_ADMIN,
    STEP_COPY,
    STEP_PAGE,
    WALKTHROUGH_TOTAL,
    TutorialPage,
    TutorialStep,
    parse_tutorial_step,
    walkthrough_number,
)

logger = logging.getLogger(__name__)

# Each editor step before export: the step its continue link opens, and the
# link's words.
_EDITOR_NEXT: dict[TutorialStep, tuple[TutorialStep, str]] = {
    TutorialStep.REVIEW: (TutorialStep.ADJUDICATE, "Continue to naming the voices \u2192"),
    TutorialStep.ADJUDICATE: (TutorialStep.CHECK_WORDS, "Continue to checking the words \u2192"),
    TutorialStep.CHECK_WORDS: (TutorialStep.EXPORT, "I've checked the words \u2192"),
}


def _tutorial_media_id(session: Session, run_id: uuid.UUID) -> uuid.UUID | None:
    """Look up the media_item_id for a tutorial run (editor path resolution)."""
    run = session.get(PipelineRun, run_id)
    return run.media_item_id if run is not None else None


def _step_path(
    request: Request,
    step: TutorialStep,
    session: Session | None = None,
    tutorial_run_id: uuid.UUID | None = None,
    **path_params: object,
) -> str:
    """The URL path of the page a step renders on, resolved from the route table.

    Goes through ``STEP_PAGE`` + ``PAGE_ROUTE_NAME`` (issue #152) so the banner's
    continue-links follow a page wherever a later phase moves it — remap the step
    in ``voxint.tutorial.steps`` and every derived link updates with it.

    For editor-bound steps (``TutorialPage.EDITOR``), the route requires a
    ``media_id`` path parameter. When ``session`` and ``tutorial_run_id`` are
    provided, the media_id is resolved from the run's ``media_item_id``.
    """
    page = STEP_PAGE[step]
    name = PAGE_ROUTE_NAME[page]
    params = {k: str(v) for k, v in path_params.items()}

    if (
        page == TutorialPage.EDITOR
        and "media_id" not in params
        and session is not None
        and tutorial_run_id is not None
    ):
        media_id = _tutorial_media_id(session, tutorial_run_id)
        if media_id is not None:
            params["media_id"] = str(media_id)

    return str(request.app.url_path_for(name, **params))


def tutorial_start_path(
    request: Request, session: Session, tutorial_run_id: uuid.UUID
) -> str:
    """The URL that launches the guided tour: its first step, in the editor.

    Every entry point (the Home card, the Settings link, and the seed, replay and
    setup-finish redirects) goes through here, so the tour's starting page is
    defined once, by :data:`voxint.tutorial.steps.FIRST_STEP`.
    """
    path = _step_path(request, FIRST_STEP, session=session, tutorial_run_id=tutorial_run_id)
    return f"{path}?run={tutorial_run_id}&tutorial={FIRST_STEP.value}"


def _active_tutorial_run_id(session: Session) -> uuid.UUID | None:
    """The tutorial run id while the tour is live: available and not finished.

    Finishing the tour and closing its Home card both stamp
    ``tutorial_completed_at``; after that no banner renders (so the run page's
    Manage card is back even with a stale ``?tutorial=`` in the URL) until
    Replay clears the stamp.
    """
    run_id = ready_tutorial_run_id(session)
    if run_id is None:
        return None
    row = get_app_settings(session)
    if row is not None and row.tutorial_completed_at is not None:
        return None
    return run_id


def is_admin(request: Request) -> bool:
    """Whether the request's identity may finish or close the tour (admin role).

    The tour's lifecycle routes sit on the admin-only Settings router, so their
    controls render only for an admin.
    """
    user = getattr(request.state, "current_user", None)
    return user is not None and user.role == UserRole.ADMIN.value


def legacy_start_redirect(
    request: Request, session: Session, run_id: uuid.UUID
) -> str | None:
    """Where an old ``/runs/<tutorial run>?tutorial=run`` link should go, if anywhere.

    Before #833 P4 that URL was the tour's first step. It now goes to the tour's
    start while the tour is live, and is otherwise ignored (``None``: render the
    run page as usual).
    """
    if request.query_params.get("tutorial") != LEGACY_START_TOKEN:
        return None
    tutorial_run_id = _active_tutorial_run_id(session)
    if tutorial_run_id is None or tutorial_run_id != run_id:
        return None
    return tutorial_start_path(request, session, tutorial_run_id)


def _tutorial_banner(
    request: Request,
    session: Session,
    *,
    page: TutorialPage,
    run_id: uuid.UUID | None = None,
    token: uuid.UUID | None = None,
) -> dict[str, Any] | None:
    """Resolve the guided-tutorial banner context for a page, or ``None``.

    Renders nothing unless ALL hold: the ``?tutorial=`` value parses to a step
    (an absent/unknown value is a quiet no-banner, never a 422); that step's bound
    page (:data:`STEP_PAGE`) is THIS page; a tutorial run is configured AND still
    present (``ready_tutorial_run_id``) and the tour is not finished or closed
    (``tutorial_completed_at`` unset); and — for the run-scoped pages — the
    route's ``run_id`` is exactly that tutorial run. So a ``?tutorial=`` spoofed
    onto any other run, or onto the wrong page, shows nothing. Read-only: it never
    creates the ``app_settings`` row and never mutates.

    The returned dict is a flat bag the banner partial reads; each step populates
    only the action fields it needs (a next-link, a claim form, or the export +
    finish controls).
    """
    step = parse_tutorial_step(request.query_params.get("tutorial"))
    if step is None or STEP_PAGE[step] is not page:
        return None
    tutorial_run_id = _active_tutorial_run_id(session)
    if tutorial_run_id is None:
        return None
    if (
        page in (TutorialPage.RUN_DETAIL, TutorialPage.EDITOR)
        and run_id != tutorial_run_id
    ):
        return None

    copy = STEP_COPY[step]
    secret = request.app.state.csrf_secret
    tutorial_media_id = _tutorial_media_id(session, tutorial_run_id)
    banner: dict[str, Any] = {
        "step": step.value,
        "n": walkthrough_number(step),
        "total": WALKTHROUGH_TOTAL,
        "title": copy.title,
        "body": copy.body,
        "next_href": None,
        "next_label": None,
        "claim_run_id": None,
        "claim_media_id": str(tutorial_media_id) if tutorial_media_id else None,
        "claim_label": "Claim the tutorial run →",
        "csrf_claim": None,
        "export_href": None,
        "csrf_tutorial": None,
        # Admin-only: the Finish control, and the run page hiding its Manage card
        # on the last step. A non-admin gets plain words and keeps Manage.
        "admin": is_admin(request),
    }
    if step is TutorialStep.RUN:
        # The last numbered step: the run page, described in plain words, with
        # the explicit Finish control for an admin.
        if banner["admin"]:
            banner["csrf_tutorial"] = mint_csrf_token(secret, CSRF_TUTORIAL)
        else:
            banner["body"] = RUN_BODY_NON_ADMIN
    elif step in _EDITOR_NEXT:
        # REVIEW, ADJUDICATE and CHECK_WORDS: the editor steps before export.
        # A single operator's editor claims the run by itself when it loads
        # (#893), so the banner never asks them to claim it, and its continue
        # link needs no token: the next page claims again. With several users
        # the editor waits for a claim, so without a live one the banner offers
        # the claim instead of a continue link.
        multi_user = request.app.state.settings.voxint_multi_user
        nxt, label = _EDITOR_NEXT[step]
        if token is not None or not multi_user:
            token_qs = f"&token={token}" if token is not None else ""
            banner["next_href"] = (
                f"{request.url.path}?run={tutorial_run_id}{token_qs}&tutorial={nxt.value}"
            )
            banner["next_label"] = label
        else:
            banner["claim_run_id"] = tutorial_run_id
            banner["csrf_claim"] = mint_csrf_token(secret, CSRF_CLAIM)
            if step is TutorialStep.REVIEW:
                banner["body"] = f"{copy.body} {REVIEW_CLAIM_NOTE_MULTI_USER}"
    elif step is TutorialStep.EXPORT:
        banner["export_href"] = f"/review/{tutorial_run_id}/export.txt"
        run_path = _step_path(request, TutorialStep.RUN, run_id=tutorial_run_id)
        banner["next_href"] = f"{run_path}?tutorial={TutorialStep.RUN.value}"
        banner["next_label"] = "Continue to the last step →"
    return banner
