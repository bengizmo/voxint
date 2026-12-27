"""What the operator actually did on the tutorial run, in plain words (#880).

The tour's finish message reads this rather than assuming every step was done:
an operator can click straight through the five banners without naming anyone,
and the message must then say so instead of congratulating them on a full run.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session

from voxint.adjudication.resolver import Resolution, label_states

_DECIDED = frozenset(
    {Resolution.HUMAN_ASSIGN, Resolution.HUMAN_EXCLUDE, Resolution.HUMAN_UNKNOWN}
)


@dataclass(frozen=True)
class TutorialVoiceSummary:
    """How many of the tutorial run's voices are settled, and by whom."""

    total: int
    decided: int  # voices the operator ruled on
    matched: int  # voices Voxint matched by itself
    open: int  # voices still waiting for a decision

    @property
    def text(self) -> str:
        """One or two sentences for the finish message."""
        voices = "voice" if self.total == 1 else "voices"
        if self.decided == 0:
            done = f"You have not decided on any of the {self.total} {voices} yet."
        else:
            done = f"You decided on {self.decided} of the {self.total} {voices}."
        if self.matched:
            done += (
                " Voxint matched 1 by itself."
                if self.matched == 1
                else f" Voxint matched {self.matched} by itself."
            )
        if self.open == 0:
            return f"{done} Every voice in the sample is settled."
        rest = "1 still needs you" if self.open == 1 else f"{self.open} still need you"
        return f"{done} {rest}, and you can finish the sample any time from Media."


def tutorial_voice_summary(session: Session, run_id: uuid.UUID) -> TutorialVoiceSummary:
    """Count the tutorial run's voices by how they were settled."""
    states = label_states(session, run_id)
    return TutorialVoiceSummary(
        total=len(states),
        decided=sum(1 for s in states if s.resolution in _DECIDED),
        matched=sum(
            1
            for s in states
            if s.resolution in (Resolution.GROUNDED_COSINE, Resolution.AUTO_ENROLL)
        ),
        open=sum(1 for s in states if s.resolution is Resolution.UNRESOLVED),
    )
