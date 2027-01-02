"""No console undo restores match state (#935, High review).

Match state is the matcher's output: ``match_candidates`` and
``speaker_assignments``. An undo reverses a human ruling; it must never write
the matcher's rows back. Each case performs a real forward operation through
the console, then captures every SQL statement the undo request runs and
fails on any INSERT or UPDATE into either table, any DELETE from
``match_candidates``, and any DELETE of ``speaker_assignments`` rows for a run
whose ``rematch_seq`` did not move in the same request.

The one legitimate delete: undoing an enrollment (or a merge into a new
person) archives the person it created, which deletes that person's
assignments in other recordings and bumps their counters so their editors
adopt the change. The enroll and merge cases ground another recording to the
new person first, so that path is exercised, not just permitted.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from tests.contracts.test_route_inventory import _iter_api_routes
from tests.integration.conftest import seed_onboarded
from tests.integration.test_auto_enroll import _unit
from tests.integration.test_claimed_rematch_enabled import _recording, _speaker
from tests.integration.test_review_api import _CSRF_KEY, CREDS, claim_token, seed_run
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_CLAIM, CSRF_ROSTER_RENAME, mint_csrf_token
from voxint.config import Settings
from voxint.db.models import (
    MatchCandidate,
    PipelineRun,
    Speaker,
    SpeakerAssignment,
    TranscriptSegment,
)
from voxint.speakers.matching import MatchingGates
from voxint.speakers.propagation import propagate_tick

JSON = {"accept": "application/json"}
SPACE = "titanet-large-v2"

_WRITE = re.compile(
    r"\b(INSERT\s+INTO|UPDATE|DELETE\s+FROM)\s+\"?(match_candidates|speaker_assignments)\b",
    re.IGNORECASE,
)

AssignmentRow = tuple[Any, ...]


# ---- world ------------------------------------------------------------------


@dataclass
class World:
    client: TestClient
    factory: sessionmaker[Session]
    run_id: uuid.UUID
    token: str
    known_id: uuid.UUID
    segments: list[uuid.UUID]
    grounded_elsewhere: list[uuid.UUID] = field(default_factory=list)

    def csrf(self) -> str:
        return mint_csrf_token(_CSRF_KEY, CSRF_CLAIM)

    def seen(self, run_id: uuid.UUID | None = None) -> str:
        with self.factory() as s:
            value = s.scalar(
                select(PipelineRun.rematch_seq).where(PipelineRun.id == (run_id or self.run_id))
            )
        assert value is not None
        return str(value)


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        review_claim_ttl_seconds=600,
        csrf_secret=_CSRF_KEY,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _seed_world(
    client: TestClient, factory: sessionmaker[Session], media_root: Path
) -> World:
    """``seed_run`` (S0 grounded to Known Voice, S1 an LLM hint), plus word
    timings on every line and a match-candidate row per label, so both match
    tables are non-empty before the forward operation."""
    with factory() as s:
        run_id = seed_run(s, media_root)
        known_id = s.scalars(select(Speaker.id).where(Speaker.display_name == "Known Voice")).one()
        segments = list(
            s.scalars(
                select(TranscriptSegment)
                .where(TranscriptSegment.pipeline_run_id == run_id)
                .order_by(TranscriptSegment.segment_index)
            )
        )
        for seg in segments:
            words = seg.raw_text.split()
            step = (seg.end_seconds - seg.start_seconds) / len(words)
            seg.words = [
                {
                    "word": (" " if i else "") + word,
                    "start": seg.start_seconds + i * step,
                    "end": seg.start_seconds + (i + 1) * step - 0.05,
                }
                for i, word in enumerate(words)
            ]
        s.add_all(
            [
                MatchCandidate(
                    pipeline_run_id=run_id,
                    diarization_label="S0",
                    decision="accepted",
                    reason="accepted",
                    embedding_space=SPACE,
                    top_speaker_id=known_id,
                    similarity=0.92,
                    margin=None,
                    vote_agreement=1.0,
                    grounded=True,
                    eligible_turns=2,
                    eligible_seconds=16.0,
                    roster_size=1,
                ),
                MatchCandidate(
                    pipeline_run_id=run_id,
                    diarization_label="S1",
                    decision="ineligible",
                    reason="too_little_speech",
                    eligible_turns=0,
                    eligible_seconds=0.0,
                ),
            ]
        )
        s.commit()
        segment_ids = [seg.id for seg in segments]
    token = claim_token(client, run_id)
    return World(client, factory, run_id, token, known_id, segment_ids)


def _another_voice_and_recording(world: World) -> None:
    """Another completed recording whose S0 sounds like this run's S0, plus a
    second roster voice (Carol) so the margin gate applies."""
    with world.factory() as s:
        _speaker(s, "Carol", _unit(5))
        s.commit()
    world.grounded_elsewhere.append(_recording(world.factory))


def _ground_elsewhere_to(world: World, name: str) -> None:
    """Run speaker propagation and check the other recording is now grounded
    to ``name``, so undoing the person's creation must drop that assignment."""
    propagate_tick(world.factory, MatchingGates(), multi_user=False)
    with world.factory() as s:
        for run_id in world.grounded_elsewhere:
            names = s.scalars(
                select(Speaker.display_name)
                .join(SpeakerAssignment, SpeakerAssignment.speaker_id == Speaker.id)
                .where(SpeakerAssignment.pipeline_run_id == run_id)
            ).all()
            assert name in names, f"precondition: {run_id} not grounded to {name}: {names}"


# ---- forward operations, each returning the undo request -------------------


@dataclass(frozen=True)
class UndoRequest:
    url: str
    data: dict[str, str]


def _ok(resp: Any) -> dict[str, Any]:
    assert resp.status_code == 200, resp.text
    body: dict[str, Any] = resp.json()
    return body


def _split(world: World, seg: uuid.UUID, at: int) -> dict[str, Any]:
    return _ok(
        world.client.post(
            f"/review/{world.run_id}/segments/{seg}/split",
            data={"token": world.token, "word_index": str(at)},
            headers=JSON,
        )
    )


def _join_request(
    world: World, seg: uuid.UUID, revision: str, pieces_token: str
) -> UndoRequest:
    return UndoRequest(
        f"/review/{world.run_id}/undo/split",
        {
            "token": world.token,
            "csrf_token": world.csrf(),
            "segment_id": str(seg),
            "revision": revision,
            "pieces_token": pieces_token,
            "nonce": f"join:{revision}"[:64],
        },
    )


def forward_split(world: World) -> UndoRequest:
    seg = world.segments[2]
    undo = _split(world, seg, 1)["undo"]
    return _join_request(world, seg, undo["revision"], undo["piecesToken"])


def forward_join(world: World) -> UndoRequest:
    seg = world.segments[2]
    split_undo = _split(world, seg, 1)["undo"]
    join = _join_request(world, seg, split_undo["revision"], split_undo["piecesToken"])
    undo = _ok(world.client.post(join.url, data=join.data, headers=JSON))["undo"]
    return UndoRequest(
        f"/review/{world.run_id}/undo/join",
        {
            "token": world.token,
            "csrf_token": world.csrf(),
            "segment_id": undo["segmentId"],
            "join_key": undo["joinKey"],
            "revision": undo["revision"],
            "restore_verified": "true" if undo["restoreVerified"] else "false",
        },
    )


def forward_word_mark(world: World) -> UndoRequest:
    body = _ok(
        world.client.post(
            f"/review/{world.run_id}/segments/{world.segments[0]}/word-marks",
            data={
                "token": world.token,
                "nonce": uuid.uuid4().hex,
                "action": "omit",
                "start": "0",
                "end": "1",
            },
            headers=JSON,
        )
    )
    return UndoRequest(
        f"/review/{world.run_id}/undo/word-mark",
        {
            "token": world.token,
            "csrf_token": world.csrf(),
            "mark_id": body["undo"]["markId"],
            "nonce": uuid.uuid4().hex,
        },
    )


def forward_name(world: World) -> UndoRequest:
    """Rename the person S0 is grounded to from the transcript popover."""
    body = _ok(
        world.client.post(
            f"/review/{world.run_id}/speakers/{world.known_id}/rename",
            data={
                "token": world.token,
                "csrf_token": world.csrf(),
                "nonce": uuid.uuid4().hex,
                "rematch_seen": world.seen(),
                "display_name": "Known Person",
            },
            headers=JSON,
        )
    )
    assert body["undo"]["kind"] == "name", body["undo"]
    return UndoRequest(
        f"/review/{world.run_id}/undo/name",
        {
            "token": world.token,
            "csrf_token": world.csrf(),
            "event_id": body["undo"]["eventId"],
            "nonce": uuid.uuid4().hex,
        },
    )


def forward_enroll(world: World) -> UndoRequest:
    _another_voice_and_recording(world)
    body = _ok(
        world.client.post(
            f"/review/{world.run_id}/labels/S0/enroll",
            data={
                "token": world.token,
                "nonce": uuid.uuid4().hex,
                "rematch_seen": world.seen(),
                "display_name": "Alice",
            },
            headers=JSON,
        )
    )
    _ground_elsewhere_to(world, "Alice")
    return UndoRequest(
        f"/review/{world.run_id}/undo/enroll",
        {
            "token": world.token,
            "csrf_token": world.csrf(),
            "decision_id": body["undo"]["decisionId"],
            "nonce": uuid.uuid4().hex,
        },
    )


def forward_merge(world: World) -> UndoRequest:
    _another_voice_and_recording(world)
    preview = _ok(
        world.client.post(
            f"/review/{world.run_id}/merge/preview",
            data={
                "token": world.token,
                "rematch_seen": world.seen(),
                "labels": ["S0", "S1"],
                "target": "new",
                "new_name": "Merged Person",
            },
            headers=JSON,
        )
    )
    nonce = uuid.uuid4().hex
    applied = _ok(
        world.client.post(
            f"/review/{world.run_id}/merge",
            data={
                "token": world.token,
                "nonce": nonce,
                "rematch_seen": world.seen(),
                "labels": preview["labels"],
                "expected": json.dumps(preview["expected"]),
                "display_name": preview["speakerName"],
            },
            headers=JSON,
        )
    )
    assert applied["undo"]["kind"] == "merge", applied["undo"]
    _ground_elsewhere_to(world, "Merged Person")
    return UndoRequest(
        f"/review/{world.run_id}/undo/merge",
        {
            "token": world.token,
            "csrf_token": world.csrf(),
            "merge_nonce": nonce,
            "nonce": f"undo:{nonce}",
        },
    )


def forward_decide(world: World) -> UndoRequest:
    body = _ok(
        world.client.post(
            f"/review/{world.run_id}/labels/S1/decision",
            data={
                "token": world.token,
                "nonce": uuid.uuid4().hex,
                "action": "assign",
                "speaker_id": str(world.known_id),
                "rematch_seen": world.seen(),
            },
            headers=JSON,
        )
    )
    return UndoRequest(
        f"/review/{world.run_id}/undo/decide",
        {
            "token": world.token,
            "csrf_token": world.csrf(),
            "decision_id": body["undo"]["decisionId"],
            "nonce": f"undo:{body['undo']['decisionId']}",
        },
    )


def forward_relabel(world: World) -> UndoRequest:
    body = _ok(
        world.client.post(
            f"/review/{world.run_id}/segments/{world.segments[1]}/relabel",
            data={
                "token": world.token,
                "nonce": uuid.uuid4().hex,
                "action": "assign",
                "speaker_id": str(world.known_id),
                "rematch_seen": world.seen(),
            },
            headers=JSON,
        )
    )
    assert body["undo"]["kind"] == "relabel", body["undo"]
    return UndoRequest(
        f"/review/{world.run_id}/undo/relabel",
        {
            "token": world.token,
            "csrf_token": world.csrf(),
            "decision_id": body["undo"]["decisionId"],
            "nonce": f"undo:{body['undo']['decisionId']}",
        },
    )


def forward_speakers_page_rename(world: World) -> UndoRequest:
    csrf = mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_RENAME)
    body = _ok(
        world.client.post(
            f"/speakers/{world.known_id}/rename",
            data={"display_name": "Known Person", "csrf_token": csrf, "nonce": uuid.uuid4().hex},
            headers=JSON,
        )
    )
    assert body["eventId"], body
    return UndoRequest(f"/speakers/name-events/{body['eventId']}/undo", {"csrf_token": csrf})


CASES: dict[str, tuple[str, Callable[[World], UndoRequest]]] = {
    "split": ("/review/{run_id}/undo/split", forward_split),
    "join": ("/review/{run_id}/undo/join", forward_join),
    "word-mark": ("/review/{run_id}/undo/word-mark", forward_word_mark),
    "name": ("/review/{run_id}/undo/name", forward_name),
    "enroll": ("/review/{run_id}/undo/enroll", forward_enroll),
    "merge": ("/review/{run_id}/undo/merge", forward_merge),
    "decide": ("/review/{run_id}/undo/decide", forward_decide),
    "relabel": ("/review/{run_id}/undo/relabel", forward_relabel),
    "speakers-page-rename": (
        "/speakers/name-events/{event_id}/undo",
        forward_speakers_page_rename,
    ),
}


# ---- capture ----------------------------------------------------------------


@contextmanager
def _captured_sql(engine: Engine) -> Iterator[list[str]]:
    statements: list[str] = []

    def record(
        conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: bool
    ) -> None:
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(engine, "before_cursor_execute", record)


def _assignments(factory: sessionmaker[Session]) -> set[AssignmentRow]:
    with factory() as s:
        rows = s.execute(
            select(
                SpeakerAssignment.id,
                SpeakerAssignment.pipeline_run_id,
                SpeakerAssignment.diarization_label,
                SpeakerAssignment.speaker_id,
                SpeakerAssignment.method,
                SpeakerAssignment.confidence,
                SpeakerAssignment.proposed_name,
                SpeakerAssignment.grounded,
            )
        ).all()
    return {tuple(row) for row in rows}


def _candidates(factory: sessionmaker[Session]) -> set[AssignmentRow]:
    with factory() as s:
        rows = s.execute(
            select(
                MatchCandidate.id,
                MatchCandidate.pipeline_run_id,
                MatchCandidate.diarization_label,
                MatchCandidate.decision,
                MatchCandidate.reason,
                MatchCandidate.top_speaker_id,
                MatchCandidate.similarity,
                MatchCandidate.margin,
                MatchCandidate.vote_agreement,
                MatchCandidate.grounded,
                MatchCandidate.eligible_turns,
                MatchCandidate.eligible_seconds,
                MatchCandidate.roster_size,
            )
        ).all()
    return {tuple(row) for row in rows}


def _seqs(factory: sessionmaker[Session]) -> dict[uuid.UUID, int]:
    with factory() as s:
        rows = s.execute(select(PipelineRun.id, PipelineRun.rematch_seq))
        return {run_id: seq for run_id, seq in rows}


# ---- the tests --------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(CASES))
def test_no_undo_restores_match_state(
    case: str,
    client: TestClient,
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    world = _seed_world(client, session_factory, tmp_path)
    request = CASES[case][1](world)

    assignments_before = _assignments(session_factory)
    candidates_before = _candidates(session_factory)
    seqs_before = _seqs(session_factory)
    assert assignments_before and candidates_before, "precondition: match state is seeded"

    engine: Engine = session_factory.kw["bind"]
    with _captured_sql(engine) as statements:
        resp = client.post(request.url, data=request.data, headers=JSON, follow_redirects=False)
    assert resp.status_code in (200, 303), f"{case} undo: {resp.status_code} {resp.text[:300]}"

    assignments_after = _assignments(session_factory)
    candidates_after = _candidates(session_factory)
    seqs_after = _seqs(session_factory)

    # Nothing added back or changed: every assignment row after is one from before.
    assert assignments_after <= assignments_before, (
        f"{case} undo wrote assignments: {assignments_after - assignments_before}"
    )
    assert candidates_after == candidates_before, f"{case} undo changed match_candidates"

    # Runs that lost assignment rows must have had their counter moved.
    lost_runs = {row[1] for row in assignments_before - assignments_after}
    unmoved = {run for run in lost_runs if seqs_after[run] <= seqs_before[run]}
    assert not unmoved, f"{case} undo deleted assignments without a rematch_seq bump: {unmoved}"

    writes = [(m.group(1).upper(), m.group(2).lower(), stmt) for stmt in statements
              for m in [_WRITE.search(stmt)] if m]
    violations = [
        stmt
        for verb, table, stmt in writes
        if not (verb.startswith("DELETE") and table == "speaker_assignments")
    ]
    assert not violations, f"{case} undo wrote match state:\n" + "\n".join(violations)
    assignment_deletes = [stmt for verb, table, stmt in writes if table == "speaker_assignments"]
    if case in ("enroll", "merge"):
        # The archive path ran: the other recording lost its grounding and
        # was told about it.
        assert set(world.grounded_elsewhere) <= lost_runs, (case, lost_runs)
        assert assignment_deletes, f"{case}: expected the archive path's delete"


def test_every_undo_route_is_covered() -> None:
    undo_routes = {
        route.path
        for route in _iter_api_routes(create_app().routes)
        if "POST" in (route.methods or set()) and "/undo" in route.path
    }
    assert undo_routes == {path for path, _ in CASES.values()}
