"""Inline speaker merge (issue #54, Phase A) end to end.

Real Postgres, real templates. Exercises the preview -> confirm -> apply
contract: server-computed impact, optimistic-concurrency 409, idempotent replay,
run-local semantics (no roster merge_speakers), and the enroll-new path.
"""

import html as html_lib
import json
import re
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_review_api import (
    CREDS,
    SPACE,
    claim_token,
    seed_run,
    unit,
)
from voxint.api.app import create_app
from voxint.config import Settings
from voxint.db.models import (
    AdjudicationDecision,
    DiarizationTurn,
    Speaker,
    SpeakerEmbedding,
    TranscriptSegment,
)

_CSRF_KEY = "review-api-test-csrf-key"


@pytest.fixture()
def media_root(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture()
def client(session_factory: sessionmaker[Session], media_root: Path) -> TestClient:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=media_root,
        review_claim_ttl_seconds=600,
        csrf_secret=_CSRF_KEY,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def hidden_fields(body: str) -> dict[str, object]:
    """Build merge-apply form data from a preview response.

    Handles both the legacy HTML confirm fragment (hidden inputs) and the
    current JSON response.
    """
    try:
        data = json.loads(body)
        fields: dict[str, object] = {}
        if data.get("labels"):
            fields["labels"] = data["labels"]
        if data.get("speakerId"):
            fields["speaker_id"] = data["speakerId"]
        if data.get("speakerName") and not data.get("speakerId"):
            fields["display_name"] = data["speakerName"]
        if "expected" in data:
            fields["expected"] = json.dumps(data["expected"])
        fields["rematch_seen"] = 0
        return fields
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    fields = {}
    labels: list[str] = []
    for match in re.finditer(r'<input type="hidden" name="(\w+)" value="([^"]*)"', body):
        name, value = match.group(1), html_lib.unescape(match.group(2))
        if name == "labels":
            labels.append(value)
        else:
            fields[name] = value
    if labels:
        fields["labels"] = labels
    return fields


HX = {"HX-Request": "true"}


def test_merge_preview_reports_server_computed_impact(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, media_root)
        known_id = session.execute(select(Speaker.id)).scalars().one()

    token = claim_token(client, run_id)
    resp = client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": ["S0", "S1"], "target": str(known_id)},
        headers=HX,
    )
    assert resp.status_code == 200
    data = resp.json()
    # Seed: S0 has 2 turns / 2 segments, S1 has 2 turns / 1 segment.
    assert data["turnsMoved"] == 4
    # #872: S0 already resolves to Known Voice (a grounded match), so only
    # S1's one line changes speaker.
    assert data["linesMoved"] == 1
    assert data["speakerName"] == "Known Voice"
    assert data["labels"] == ["S0", "S1"]
    assert data["speakerId"] == str(known_id)
    # The optimistic-concurrency token: S0/S1 have no ledger ruling yet -> null.
    assert data["expected"] == {"S0": None, "S1": None}


def test_merge_applies_run_local_no_roster_merge(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, media_root)
        known_id = session.execute(select(Speaker.id)).scalars().one()

    token = claim_token(client, run_id)
    preview = client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": ["S0", "S1"], "target": str(known_id)},
        headers=HX,
    )
    fields = hidden_fields(preview.text)
    fields["token"] = token
    fields["nonce"] = uuid.uuid4().hex
    apply = client.post(f"/review/{run_id}/merge", data=fields, headers=HX)
    assert apply.status_code == 200
    # Both labels now attribute to the survivor, in this run.
    apply_labels = apply.json()["labels"]
    assigned = [
        lb for lb in apply_labels
        if lb["resolution"] == "human_assign"
        and lb["speakerName"] == "Known Voice"
    ]
    assert len(assigned) == 2
    export = client.get(f"/review/{run_id}/export.txt").text
    assert "Norma" not in export  # S1's old llm-hint name is gone
    with session_factory() as session:
        # Run-local: exactly two assign rulings, NO roster merge, NO new speaker.
        rows = session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run_id
            )
        ).scalars().all()
        assert len(rows) == 2
        assert all(r.speaker_id == known_id and r.decision == "assign" for r in rows)
        speakers = session.execute(select(Speaker)).scalars().all()
        assert len(speakers) == 1  # only "Known Voice"; nothing merged or created
        assert speakers[0].merged_into_id is None
        # Merged into an existing person: each merged voice teaches their
        # voiceprint (speaker-matching plan, slice 2), tied to no decision.
        learned = session.execute(select(SpeakerEmbedding)).scalars().all()
        assert {row.source_diarization_label for row in learned} == {"S0", "S1"}
        assert all(
            row.speaker_id == known_id and row.source_adjudication_decision_id is None
            for row in learned
        )


def test_merge_enrolls_new_speaker_and_assigns_all(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, media_root)

    token = claim_token(client, run_id)
    preview = client.post(
        f"/review/{run_id}/merge/preview",
        data={
            "rematch_seen": 0,
            "token": token,
            "labels": ["S0", "S1"],
            "target": "new",
            "new_name": "Merged Person",
        },
        headers=HX,
    )
    assert preview.status_code == 200
    pdata = preview.json()
    assert pdata["speakerName"] == "Merged Person"
    fields = hidden_fields(preview.text)
    fields["token"] = token
    assert fields.get("display_name") == "Merged Person"
    fields["nonce"] = uuid.uuid4().hex
    apply = client.post(f"/review/{run_id}/merge", data=fields, headers=HX)
    assert apply.status_code == 200
    apply_labels = apply.json()["labels"]
    assigned = [
        lb for lb in apply_labels
        if lb["resolution"] == "human_assign"
        and lb["speakerName"] == "Merged Person"
    ]
    assert len(assigned) == 2
    with session_factory() as session:
        person = session.execute(
            select(Speaker).where(Speaker.display_name == "Merged Person")
        ).scalars().one()
        rows = session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run_id
            )
        ).scalars().all()
        assert len(rows) == 2
        assert all(r.speaker_id == person.id for r in rows)
        # Exactly one enrollment centroid, minted from the primary label only.
        embeddings = session.execute(select(SpeakerEmbedding)).scalars().all()
        assert len(embeddings) == 1
        assert embeddings[0].speaker_id == person.id


def test_merge_rejects_stale_preview_with_409(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, media_root)
        known_id = session.execute(select(Speaker.id)).scalars().one()

    token = claim_token(client, run_id)
    preview = client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": ["S0", "S1"], "target": str(known_id)},
        headers=HX,
    )
    fields = hidden_fields(preview.text)
    fields["token"] = token
    # A ruling lands on S1 AFTER the operator previewed — the confirm is now stale.
    client.post(
        f"/review/{run_id}/labels/S1/decision",
        data={"rematch_seen": 0, "token": token, "nonce": uuid.uuid4().hex, "action": "exclude"},
        headers=HX,
    )
    fields["nonce"] = uuid.uuid4().hex
    stale = client.post(f"/review/{run_id}/merge", data=fields, headers=HX)
    assert stale.status_code == 409
    # Drift is not a lost claim: unmarked, so the rail keeps the claim (#728).
    assert "x-voxint-conflict" not in stale.headers
    with session_factory() as session:
        # The stale merge wrote nothing; S1 is still the exclude it drifted to.
        rows = session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run_id
            )
        ).scalars().all()
        assert len(rows) == 1
        assert rows[0].diarization_label == "S1" and rows[0].decision == "exclude"


def test_merge_replay_is_idempotent(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, media_root)
        known_id = session.execute(select(Speaker.id)).scalars().one()

    token = claim_token(client, run_id)
    preview = client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": ["S0", "S1"], "target": str(known_id)},
        headers=HX,
    )
    fields = hidden_fields(preview.text)
    fields["token"] = token
    fields["nonce"] = uuid.uuid4().hex
    first = client.post(f"/review/{run_id}/merge", data=fields, headers=HX)
    assert first.status_code == 200
    # Replaying the exact confirm (same nonce + now-stale expected) must NOT 409:
    # the replay guard sees the child keys already exist and returns the original
    # outcome instead of re-checking the drifted expected-state.
    replay = client.post(f"/review/{run_id}/merge", data=fields, headers=HX)
    assert replay.status_code == 200
    with session_factory() as session:
        count = session.execute(
            select(func.count())
            .select_from(AdjudicationDecision)
            .where(AdjudicationDecision.pipeline_run_id == run_id)
        ).scalar_one()
        assert count == 2  # no duplicate rulings from the replay


def test_merge_shows_distinct_roster_note(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, media_root)
        known_id = session.execute(select(Speaker.id)).scalars().one()

    token = claim_token(client, run_id)
    # Give S1 its own distinct roster identity, so the two labels map to two people.
    client.post(
        f"/review/{run_id}/labels/S1/enroll",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": uuid.uuid4().hex,
            "display_name": "Second Person",
        },
        headers=HX,
    )
    # And pin S0 to Known Voice with a human ruling.
    client.post(
        f"/review/{run_id}/labels/S0/decision",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": uuid.uuid4().hex,
            "action": "assign",
            "speaker_id": str(known_id),
        },
        headers=HX,
    )
    preview = client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": ["S0", "S1"], "target": str(known_id)},
        headers=HX,
    )
    assert preview.status_code == 200
    pdata = preview.json()
    assert pdata["labels"] == ["S0", "S1"]
    assert pdata["speakerId"] == str(known_id)


def test_merge_partial_expected_is_rejected(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """A confirm whose expected-state omits a merged label must not slip through.

    Dropping the drifted label from `expected` was the optimistic-concurrency
    bypass: only-supplied-entries were checked. The set-equality guard rejects it.
    """
    import json

    with session_factory() as session:
        run_id = seed_run(session, media_root)
        known_id = session.execute(select(Speaker.id)).scalars().one()

    token = claim_token(client, run_id)
    preview = client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": ["S0", "S1"], "target": str(known_id)},
        headers=HX,
    )
    fields = hidden_fields(preview.text)
    fields["token"] = token
    # Drift S1, then try to sneak the confirm past by omitting S1 from expected.
    client.post(
        f"/review/{run_id}/labels/S1/decision",
        data={"rematch_seen": 0, "token": token, "nonce": uuid.uuid4().hex, "action": "exclude"},
        headers=HX,
    )
    exp = json.loads(str(fields["expected"]))
    del exp["S1"]
    fields["expected"] = json.dumps(exp)
    fields["nonce"] = uuid.uuid4().hex
    resp = client.post(f"/review/{run_id}/merge", data=fields, headers=HX)
    assert resp.status_code == 409
    with session_factory() as session:
        rows = session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run_id
            )
        ).scalars().all()
        # Only the S1 exclude — the stale merge wrote nothing.
        assert len(rows) == 1 and rows[0].decision == "exclude"


def test_single_colliding_child_row_does_not_skip_drift_check(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """One pre-existing child row must NOT classify a fresh merge as a replay.

    The replay guard requires ALL child keys to exist; a single matching row
    (here planted through the bare-nonce decide route at the merge's namespaced
    child key) leaves the drift check armed, so a stale label is still caught.
    """
    import json

    from voxint.adjudication import merge as merge_mod

    with session_factory() as session:
        run_id = seed_run(session, media_root)
        known_id = session.execute(select(Speaker.id)).scalars().one()

    token = claim_token(client, run_id)
    nonce = "mergenonce1"
    ck_s0 = merge_mod._child_key(nonce, ["S0", "S1"], "S0")
    # Plant exactly one of the merge's child rows via the decide route.
    planted = client.post(
        f"/review/{run_id}/labels/S0/decision",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": ck_s0,
            "action": "assign",
            "speaker_id": str(known_id),
        },
        headers=HX,
    )
    assert planted.status_code == 200
    with session_factory() as session:
        s0_row_id = session.execute(
            select(AdjudicationDecision.id).where(
                AdjudicationDecision.idempotency_key == ck_s0
            )
        ).scalars().one()
    # S1 drifts to exclude AFTER the operator's notional preview (which saw None).
    client.post(
        f"/review/{run_id}/labels/S1/decision",
        data={"rematch_seen": 0, "token": token, "nonce": uuid.uuid4().hex, "action": "exclude"},
        headers=HX,
    )
    resp = client.post(
        f"/review/{run_id}/merge",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": nonce,
            "labels": ["S0", "S1"],
            "speaker_id": str(known_id),
            "expected": json.dumps({"S0": str(s0_row_id), "S1": None}),
        },
        headers=HX,
    )
    assert resp.status_code == 409  # drift on S1 caught despite S0's child row existing
    with session_factory() as session:
        s1_rows = session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run_id,
                AdjudicationDecision.diarization_label == "S1",
            )
        ).scalars().all()
        # S1 was never reassigned by the merge; only its exclude stands.
        assert [r.decision for r in s1_rows] == ["exclude"]


def test_merge_enroll_new_skips_ineligible_primary(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """Enroll-new picks a label with embeddable turns, not merely the largest.

    A high-turn but embedding-less label must not 400 a merge another selected
    label could enroll from.
    """
    from voxint.db.models import DiarizationTurn, TranscriptSegment

    with session_factory() as session:
        run_id = seed_run(session, media_root)
        # S2: MORE turns than S1, but all skipped (no embeddings) -> ineligible.
        for i in range(5):
            session.add(
                DiarizationTurn(
                    pipeline_run_id=run_id,
                    turn_index=100 + i,
                    start_seconds=float(200 + i * 5),
                    end_seconds=float(200 + i * 5 + 4),
                    label="S2",
                    embedding=None,
                    skip_reason="too_short",
                )
            )
        session.add(
            TranscriptSegment(
                pipeline_run_id=run_id,
                segment_index=100,
                start_seconds=200.0,
                end_seconds=204.0,
                raw_text="mumble",
                diarization_label="S2",
            )
        )
        session.commit()

    token = claim_token(client, run_id)
    preview = client.post(
        f"/review/{run_id}/merge/preview",
        data={
            "rematch_seen": 0,
            "token": token,
            "labels": ["S1", "S2"],
            "target": "new",
            "new_name": "Eligible Pick",
        },
        headers=HX,
    )
    assert preview.status_code == 200
    fields = hidden_fields(preview.text)
    fields["token"] = token
    fields["nonce"] = uuid.uuid4().hex
    apply = client.post(f"/review/{run_id}/merge", data=fields, headers=HX)
    assert apply.status_code == 200
    apply_labels = apply.json()["labels"]
    assigned = [
        lb for lb in apply_labels
        if lb["resolution"] == "human_assign"
        and lb["speakerName"] == "Eligible Pick"
    ]
    assert len(assigned) == 2
    with session_factory() as session:
        person = session.execute(
            select(Speaker).where(Speaker.display_name == "Eligible Pick")
        ).scalars().one()
        embeddings = session.execute(select(SpeakerEmbedding)).scalars().all()
        # Exactly one centroid, minted from S1 (the eligible label), not S2.
        assert len(embeddings) == 1
        assert embeddings[0].speaker_id == person.id
        assert embeddings[0].source_diarization_label == "S1"


def test_merge_enroll_new_all_ineligible_is_400(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    from voxint.db.models import DiarizationTurn, TranscriptSegment

    with session_factory() as session:
        run_id = seed_run(session, media_root)
        for j, label in enumerate(["X0", "X1"]):
            session.add(
                DiarizationTurn(
                    pipeline_run_id=run_id,
                    turn_index=200 + j,
                    start_seconds=float(300 + j * 5),
                    end_seconds=float(300 + j * 5 + 4),
                    label=label,
                    embedding=None,
                    skip_reason="too_short",
                )
            )
            session.add(
                TranscriptSegment(
                    pipeline_run_id=run_id,
                    segment_index=200 + j,
                    start_seconds=float(300 + j * 5),
                    end_seconds=float(300 + j * 5 + 4),
                    raw_text="mm",
                    diarization_label=label,
                )
            )
        session.commit()

    token = claim_token(client, run_id)
    plain = (
        "None of these voices has a voice sample Voxint can save as a new person. "
        "Choose someone already named under \u201cWho are they?\u201d instead."
    )
    # The preview runs the apply's check (#880): it refuses before Confirm,
    # in plain words, and creates no one.
    preview = client.post(
        f"/review/{run_id}/merge/preview",
        data={
            "rematch_seen": 0,
            "token": token,
            "labels": ["X0", "X1"],
            "target": "new",
            "new_name": "Nope",
        },
        headers=HX,
    )
    assert preview.status_code == 400
    assert preview.json()["detail"] == plain
    # A confirm posted anyway (a stale tab) gets the same words from the apply.
    with session_factory() as session:
        before = session.scalar(select(func.count()).select_from(Speaker))
    resp = client.post(
        f"/review/{run_id}/merge",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": uuid.uuid4().hex,
            "labels": ["X0", "X1"],
            "display_name": "Nope",
            "expected": json.dumps({"X0": None, "X1": None}),
        },
        headers=HX,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == plain
    assert "label" not in resp.text and "identity" not in resp.text
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Speaker)) == before


def test_merge_apply_rejects_archived_survivor(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    import datetime as _dt

    with session_factory() as session:
        run_id = seed_run(session, media_root)
        known_id = session.execute(select(Speaker.id)).scalars().one()

    token = claim_token(client, run_id)
    preview = client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": ["S0", "S1"], "target": str(known_id)},
        headers=HX,
    )
    fields = hidden_fields(preview.text)
    fields["token"] = token
    fields["nonce"] = uuid.uuid4().hex
    # The survivor is archived AFTER the preview — the confirm must not resurrect it.
    with session_factory() as session:
        speaker = session.get(Speaker, known_id)
        assert speaker is not None
        speaker.deleted_at = _dt.datetime.now(tz=_dt.UTC)
        session.commit()
    resp = client.post(f"/review/{run_id}/merge", data=fields, headers=HX)
    assert resp.status_code == 400
    assert "was archived or merged into another speaker" in resp.text
    with session_factory() as session:
        assert session.execute(
            select(func.count())
            .select_from(AdjudicationDecision)
            .where(AdjudicationDecision.pipeline_run_id == run_id)
        ).scalar_one() == 0


def test_merge_enroll_new_name_collision_is_400(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, media_root)  # seeds an active "Known Voice"

    token = claim_token(client, run_id)
    preview = client.post(
        f"/review/{run_id}/merge/preview",
        data={
            "rematch_seen": 0,
            "token": token,
            "labels": ["S0", "S1"],
            "target": "new",
            "new_name": "Known Voice",
        },
        headers=HX,
    )
    assert preview.status_code == 200  # preview never enrolls
    fields = hidden_fields(preview.text)
    fields["token"] = token
    fields["nonce"] = uuid.uuid4().hex
    resp = client.post(f"/review/{run_id}/merge", data=fields, headers=HX)
    assert resp.status_code == 400
    assert "already exists" in resp.text


def test_merge_validation_and_auth(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, media_root)
        known_id = session.execute(select(Speaker.id)).scalars().one()

    token = claim_token(client, run_id)
    # Fewer than two labels.
    assert client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": ["S0"], "target": str(known_id)},
        headers=HX,
    ).status_code == 400
    # Unknown label.
    assert client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": ["S0", "NOPE"], "target": str(known_id)},
        headers=HX,
    ).status_code == 400
    # Enroll-new with an empty name.
    assert client.post(
        f"/review/{run_id}/merge/preview",
        data={
            "rematch_seen": 0,
            "token": token,
            "labels": ["S0", "S1"],
            "target": "new",
            "new_name": "  ",
        },
        headers=HX,
    ).status_code == 400
    # A stale claim token is refused before any read.
    fresh = claim_token(client, run_id)
    assert fresh != token
    assert client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": ["S0", "S1"], "target": str(known_id)},
        headers=HX,
    ).status_code == 409


_ANY_ID = "00000000-0000-0000-0000-000000000001"

# The review router's label, merge, segment, enrichment and undo writes, with
# just enough form data to pass validation and reach the claim check (issue
# #728). The annotation layer pins its own claim marker in test_annotations_api.
_CLAIM_GATED_WRITES: list[tuple[str, dict[str, object]]] = [
    ("labels/S0/decision", {"nonce": uuid.uuid4().hex, "action": "exclude"}),
    ("labels/S0/enroll", {"nonce": uuid.uuid4().hex, "display_name": "New Voice"}),
    ("merge/preview", {"labels": ["S0", "S1"], "target": "new", "new_name": "New Voice"}),
    ("merge", {"nonce": uuid.uuid4().hex, "labels": ["S0", "S1"], "expected": "{}"}),
    (f"segments/{_ANY_ID}/verify", {}),
    (f"segments/{_ANY_ID}/text", {"text": "edited"}),
    ("enrich/names", {}),
    (f"candidates/{_ANY_ID}/decision", {"nonce": uuid.uuid4().hex, "verdict": "accept"}),
    (f"segments/{_ANY_ID}/relabel", {"nonce": uuid.uuid4().hex, "action": "inherit"}),
    (f"segments/{_ANY_ID}/split", {"word_index": "1"}),
    ("undo/enroll", {"csrf_token": "x", "decision_id": _ANY_ID, "nonce": uuid.uuid4().hex}),
    ("undo/decide", {"csrf_token": "x", "decision_id": _ANY_ID, "nonce": uuid.uuid4().hex}),
    ("undo/relabel", {"csrf_token": "x", "decision_id": _ANY_ID, "nonce": uuid.uuid4().hex}),
    (
        "undo/merge",
        {"csrf_token": "x", "merge_nonce": uuid.uuid4().hex, "nonce": uuid.uuid4().hex},
    ),
]


@pytest.mark.parametrize(
    ("path", "data"), _CLAIM_GATED_WRITES, ids=[p for p, _ in _CLAIM_GATED_WRITES]
)
def test_claim_gated_writes_mark_a_lost_claim(
    client: TestClient,
    session_factory: sessionmaker[Session],
    media_root: Path,
    path: str,
    data: dict[str, object],
) -> None:
    """A stale claim token gets a 409 marked ``X-Voxint-Conflict: claim``, so
    the console can tell a lost claim from the other 409s these routes raise."""
    with session_factory() as session:
        run_id = seed_run(session, media_root)
    stale = claim_token(client, run_id)
    assert claim_token(client, run_id) != stale  # the re-claim rotated the token
    resp = client.post(f"/review/{run_id}/{path}", data={"token": stale, **data}, headers=HX)
    assert resp.status_code == 409, resp.text
    assert resp.headers.get("X-Voxint-Conflict") == "claim"


def test_decision_conflicting_replay_409_is_not_a_claim_loss(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """The label decision route's other 409, a nonce reused for a different
    ruling, stays unmarked: the claim is still good (issue #728)."""
    with session_factory() as session:
        run_id = seed_run(session, media_root)
    token = claim_token(client, run_id)
    nonce = uuid.uuid4().hex
    first = client.post(
        f"/review/{run_id}/labels/S0/decision",
        data={"rematch_seen": 0, "token": token, "nonce": nonce, "action": "exclude"},
        headers=HX,
    )
    assert first.status_code == 200, first.text
    replay = client.post(
        f"/review/{run_id}/labels/S0/decision",
        data={"rematch_seen": 0, "token": token, "nonce": nonce, "action": "unknown"},
        headers=HX,
    )
    assert replay.status_code == 409, replay.text
    assert "x-voxint-conflict" not in replay.headers


def test_merge_preview_into_a_new_name_moves_every_line(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, media_root)

    token = claim_token(client, run_id)
    resp = client.post(
        f"/review/{run_id}/merge/preview",
        data={
            "rematch_seen": 0,
            "token": token,
            "labels": ["S0", "S1"],
            "target": "new",
            "new_name": "Ada",
        },
        headers=HX,
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["turnsMoved"] == 4
    assert data["linesMoved"] == 3


# ---- linesMoved counts each line's own speaker (#872) -------------------------


def _segment_id(session_factory: sessionmaker[Session], run_id: uuid.UUID, index: int) -> uuid.UUID:
    with session_factory() as session:
        return session.execute(
            select(TranscriptSegment.id).where(
                TranscriptSegment.pipeline_run_id == run_id,
                TranscriptSegment.segment_index == index,
            )
        ).scalar_one()


def _add_speaker(session_factory: sessionmaker[Session], name: str) -> uuid.UUID:
    with session_factory() as session:
        speaker = Speaker(display_name=name)
        session.add(speaker)
        session.commit()
        return speaker.id


def _relabel(
    client: TestClient,
    run_id: uuid.UUID,
    seg_id: uuid.UUID,
    token: str,
    speaker_id: uuid.UUID,
    **word_range: int,
) -> None:
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/relabel",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": uuid.uuid4().hex,
            "action": "assign",
            "speaker_id": str(speaker_id),
            **{key: str(value) for key, value in word_range.items()},
        },
        headers=HX,
    )
    assert resp.status_code == 200, resp.text


def _lines_moved(client: TestClient, run_id: uuid.UUID, token: str, target: str) -> int:
    data = {"token": token, "labels": ["S0", "S1"], "target": target, "rematch_seen": "0"}
    if target == "new":
        data["new_name"] = "Ada"
    resp = client.post(f"/review/{run_id}/merge/preview", data=data, headers=HX)
    assert resp.status_code == 200, resp.text
    return int(resp.json()["linesMoved"])


def test_lines_moved_skips_a_line_with_its_own_speaker(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """A "Just this line" choice outranks the label ruling the merge writes,
    so that line keeps its speaker and is not counted."""
    with session_factory() as session:
        run_id = seed_run(session, media_root)
    other = _add_speaker(session_factory, "Other Person")
    token = claim_token(client, run_id)
    _relabel(client, run_id, _segment_id(session_factory, run_id, 0), token, other)

    # Three lines; the overridden S0 line stays with Other Person.
    assert _lines_moved(client, run_id, token, "new") == 2


def test_lines_moved_counts_each_split_piece(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """A split line shows as separate pieces in the editor, so each piece is
    a line; a piece with its own speaker stays put."""
    with session_factory() as session:
        run_id = seed_run(session, media_root)
        known_id = session.execute(select(Speaker.id)).scalars().one()
        seg = session.execute(
            select(TranscriptSegment).where(
                TranscriptSegment.pipeline_run_id == run_id,
                TranscriptSegment.segment_index == 1,
            )
        ).scalar_one()
        seg.words = [
            {"start": 10.0, "end": 10.4, "word": "hi", "confidence": 0.9},
            {"start": 10.5, "end": 10.9, "word": " back", "confidence": 0.9},
        ]
        seg_id = seg.id
        # The seeded turn under this S1 line is S0's; a split piece follows
        # the voice of its own words (#935), so give the line's words to S1.
        turn = session.execute(
            select(DiarizationTurn).where(
                DiarizationTurn.pipeline_run_id == run_id, DiarizationTurn.turn_index == 1
            )
        ).scalar_one()
        turn.label = "S1"
        session.commit()
    token = claim_token(client, run_id)
    split = client.post(
        f"/review/{run_id}/segments/{seg_id}/split", data={"token": token, "word_index": 1}
    )
    assert split.status_code == 200, split.text

    # S0's two lines already resolve to Known Voice; S1's one line is now two pieces.
    assert _lines_moved(client, run_id, token, str(known_id)) == 2

    other = _add_speaker(session_factory, "Other Person")
    _relabel(
        client, run_id, seg_id, token, other, start_word_index=1, end_word_index=2
    )
    assert _lines_moved(client, run_id, token, str(known_id)) == 1


# ---- passagesMoved counts words inside other lines (#901) ---------------------


def _voice_inside_a_line(
    session_factory: sessionmaker[Session], media_root: Path, *, whole_line: bool = False
) -> uuid.UUID:
    """The seeded run plus a third voice, S2, with no line of its own: its one
    turn covers the word "there" inside S0's line "hello there", so the
    word-level projection gives that word to S2. With ``whole_line`` the turn
    covers both words, so the turn layouts give S2 the whole line."""
    with session_factory() as session:
        run_id = seed_run(session, media_root)
        turns = session.scalars(
            select(DiarizationTurn)
            .where(DiarizationTurn.pipeline_run_id == run_id)
            .order_by(DiarizationTurn.turn_index.desc())
        ).all()
        # Renumber from the end so the unique turn index never collides, then
        # put S2 between S0's first turn (cut short) and its second.
        for turn in turns:
            turn.turn_index = turn.turn_index * 2
            session.flush()
        first = next(t for t in turns if t.turn_index == 0)
        cut = 0.4 if whole_line else 5.0
        first.end_seconds = cut
        session.add(
            DiarizationTurn(
                pipeline_run_id=run_id,
                turn_index=1,
                start_seconds=cut,
                end_seconds=8.0,
                label="S2",
                embedding=unit(2),
                embedding_space=SPACE,
            )
        )
        seg = session.execute(
            select(TranscriptSegment).where(
                TranscriptSegment.pipeline_run_id == run_id,
                TranscriptSegment.segment_index == 0,
            )
        ).scalar_one()
        seg.words = [
            {"start": 0.5, "end": 1.0, "word": "hello", "confidence": 0.9},
            {"start": 6.0, "end": 7.0, "word": " there", "confidence": 0.9},
        ]
        session.commit()
    return run_id


def _moves(
    client: TestClient, run_id: uuid.UUID, token: str, labels: list[str], target: str
) -> tuple[int, int]:
    resp = client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": labels, "target": target},
        headers=HX,
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    return int(data["linesMoved"]), int(data["passagesMoved"])


def test_passages_moved_counts_a_voice_inside_another_line(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """The audit's case: a voice with no line of its own still has words in
    another voice's line, and the downloads move them, so the preview says so."""
    run_id = _voice_inside_a_line(session_factory, media_root)
    with session_factory() as session:
        known_id = session.execute(select(Speaker.id)).scalars().one()
    token = claim_token(client, run_id)

    # S1's one line moves; S2's word "there" inside S0's line is one passage.
    assert _moves(client, run_id, token, ["S1", "S2"], str(known_id)) == (1, 1)
    # A brand-new person takes S0's two lines, and S2's word sits in a moved line.
    resp = client.post(
        f"/review/{run_id}/merge/preview",
        data={
            "rematch_seen": 0,
            "token": token,
            "labels": ["S0", "S2"],
            "target": "new",
            "new_name": "Ada",
        },
        headers=HX,
    )
    assert resp.status_code == 200, resp.text
    assert (resp.json()["linesMoved"], resp.json()["passagesMoved"]) == (2, 0)


def test_passages_moved_skips_a_piece_with_its_own_speaker(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """A piece ruling outranks the label ruling the merge writes: the piece
    holding S2's word keeps its speaker, so nothing moves inside a line."""
    run_id = _voice_inside_a_line(session_factory, media_root)
    with session_factory() as session:
        known_id = session.execute(select(Speaker.id)).scalars().one()
    seg_id = _segment_id(session_factory, run_id, 0)
    token = claim_token(client, run_id)
    split = client.post(
        f"/review/{run_id}/segments/{seg_id}/split", data={"token": token, "word_index": 1}
    )
    assert split.status_code == 200, split.text
    # Unruled, the piece "there" is S2's words, so the piece is S2's own line
    # (#935): the merge moves it as a line, not as a passage inside S0's.
    assert _moves(client, run_id, token, ["S1", "S2"], str(known_id)) == (2, 0)

    other = _add_speaker(session_factory, "Other Person")
    _relabel(client, run_id, seg_id, token, other, start_word_index=1, end_word_index=2)
    assert _moves(client, run_id, token, ["S1", "S2"], str(known_id)) == (1, 0)
    # S0 already resolves to Known Voice and S2's only word is ruled: both zero.
    assert _moves(client, run_id, token, ["S0", "S2"], str(known_id)) == (0, 0)


def test_passages_moved_skips_a_whole_line_only_the_turn_layouts_move(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """Review M1: every word of S0's line falls in S2's turn. The turn layouts
    give S2 the whole line, but the segment downloads (srt, json) keep it
    under S0, undivided, so the merge changes nothing there inside a line."""
    run_id = _voice_inside_a_line(session_factory, media_root, whole_line=True)
    with session_factory() as session:
        known_id = session.execute(select(Speaker.id)).scalars().one()
    token = claim_token(client, run_id)
    assert _moves(client, run_id, token, ["S1", "S2"], str(known_id)) == (1, 0)


def test_passages_moved_is_zero_when_the_voice_already_has_the_target(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """S2 already resolves to Known Voice: its word keeps its speaker."""
    run_id = _voice_inside_a_line(session_factory, media_root)
    with session_factory() as session:
        known_id = session.execute(select(Speaker.id)).scalars().one()
    token = claim_token(client, run_id)
    ruled = client.post(
        f"/review/{run_id}/labels/S2/decision",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": uuid.uuid4().hex,
            "action": "assign",
            "speaker_id": str(known_id),
        },
        headers=HX,
    )
    assert ruled.status_code == 200, ruled.text
    assert _moves(client, run_id, token, ["S1", "S2"], str(known_id)) == (1, 0)


def _json_download(client: TestClient, run_id: uuid.UUID) -> list[dict[str, object]]:
    resp = client.get(f"/review/{run_id}/export.json")
    assert resp.status_code == 200, resp.text
    segments: list[dict[str, object]] = resp.json()
    return segments


def test_the_preview_counts_match_the_json_download_after_apply(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """The preview's counts are what the download then shows: one segment
    changes speaker and one keeps its speaker but changes inside."""
    run_id = _voice_inside_a_line(session_factory, media_root)
    with session_factory() as session:
        known_id = session.execute(select(Speaker.id)).scalars().one()
    token = claim_token(client, run_id)
    preview = client.post(
        f"/review/{run_id}/merge/preview",
        data={"rematch_seen": 0, "token": token, "labels": ["S1", "S2"], "target": str(known_id)},
        headers=HX,
    )
    assert preview.status_code == 200, preview.text
    data = preview.json()
    assert (data["linesMoved"], data["passagesMoved"]) == (1, 1)

    before = _json_download(client, run_id)
    applied = client.post(
        f"/review/{run_id}/merge",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": uuid.uuid4().hex,
            **hidden_fields(preview.text),
        },
        headers=HX,
    )
    assert applied.status_code == 200, applied.text
    after = _json_download(client, run_id)

    assert len(before) == len(after)
    speaker_changed = [
        b for b, a in zip(before, after, strict=True) if b["speaker"] != a["speaker"]
    ]
    inside_changed = [
        b for b, a in zip(before, after, strict=True)
        if b["speaker"] == a["speaker"] and b.get("voices") != a.get("voices")
    ]
    assert len(speaker_changed) == data["linesMoved"]
    assert len(inside_changed) == data["passagesMoved"]
    # The passage is S2's "there" inside S0's line, now Known Voice's.
    assert inside_changed[0]["text"] == "hello there"
    assert [v["speaker"] for v in inside_changed[0]["voices"]] == ["Known Voice", "S2"]
    assert "voices" not in after[0] and after[0]["speaker"] == "Known Voice"


def test_a_piece_the_merged_voices_win_together_is_a_moved_line(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """#935 review: S1's line "hi back to you" is cut after "hi". Its second
    piece's words are S0's for 45% of their time, S2's for 30% and S3's for
    25%, so it shows S0's Known Voice. Merging S2 and S3 into Other Person
    pools 55%: the merge moves that piece to Other Person, and the preview
    counts it as a moved line, not as a passage."""
    with session_factory() as session:
        run_id = seed_run(session, media_root)
        first = session.execute(
            select(DiarizationTurn).where(
                DiarizationTurn.pipeline_run_id == run_id, DiarizationTurn.turn_index == 1
            )
        ).scalar_one()
        first.end_seconds = 13.25  # S0 holds "hi" and "back" (2.25 s of the piece)
        for index, (label, start, end) in enumerate(
            [("S2", 13.25, 14.75), ("S3", 14.75, 16.0)], start=4
        ):
            session.add(DiarizationTurn(
                pipeline_run_id=run_id, turn_index=index, start_seconds=start,
                end_seconds=end, label=label, embedding=unit(index), embedding_space=SPACE,
            ))
        seg = session.execute(
            select(TranscriptSegment).where(
                TranscriptSegment.pipeline_run_id == run_id,
                TranscriptSegment.segment_index == 1,
            )
        ).scalar_one()
        seg.raw_text = "hi back to you"
        seg.words = [
            {"start": 10.0, "end": 11.0, "word": "hi", "confidence": 0.9},
            {"start": 11.0, "end": 13.25, "word": " back", "confidence": 0.9},
            {"start": 13.25, "end": 14.75, "word": " to", "confidence": 0.9},
            {"start": 14.75, "end": 16.0, "word": " you", "confidence": 0.9},
        ]
        seg_id = seg.id
        session.commit()
    other = _add_speaker(session_factory, "Other Person")
    token = claim_token(client, run_id)
    split = client.post(
        f"/review/{run_id}/segments/{seg_id}/split", data={"token": token, "word_index": 1}
    )
    assert split.status_code == 200, split.text
    pieces = [s for s in split.json()["segments"] if s["sourceSegmentId"] == str(seg_id)]
    assert [p["label"] for p in pieces] == ["S0", "S0"]
    assert _moves(client, run_id, token, ["S2", "S3"], str(other)) == (1, 0)


def test_a_piece_the_survivor_wins_under_an_unmerged_label_is_a_moved_line(
    client: TestClient, session_factory: sessionmaker[Session], media_root: Path
) -> None:
    """#935 delta review: the second piece of S1's cut line is S0's for 48% of
    its words' time, S4's for 37% (S4 is already Other Person's), and S2's
    and S3's for 7% each. Merging S2 and S3 into Other Person gives Other
    Person 52%, won under S4, a label the merge does not touch: the piece
    still moves from Known Voice to Other Person, so it counts."""
    from voxint.adjudication.ledger import record_decision
    from voxint.db.models import Decision

    other = _add_speaker(session_factory, "Other Person")
    with session_factory() as session:
        run_id = seed_run(session, media_root)
        first = session.execute(
            select(DiarizationTurn).where(
                DiarizationTurn.pipeline_run_id == run_id, DiarizationTurn.turn_index == 1
            )
        ).scalar_one()
        first.end_seconds = 15.0  # S0 holds "hi" and "xray"
        for index, (label, start, end) in enumerate(
            [("S4", 15.0, 18.5), ("S2", 18.5, 19.2), ("S3", 19.2, 19.9)], start=4
        ):
            session.add(DiarizationTurn(
                pipeline_run_id=run_id, turn_index=index, start_seconds=start,
                end_seconds=end, label=label, embedding=unit(index), embedding_space=SPACE,
            ))
        record_decision(session, pipeline_run_id=run_id, diarization_label="S4",
                        decision=Decision.ASSIGN, speaker_id=other, operator="test",
                        idempotency_key=str(uuid.uuid4()))
        seg = session.execute(
            select(TranscriptSegment).where(
                TranscriptSegment.pipeline_run_id == run_id,
                TranscriptSegment.segment_index == 1,
            )
        ).scalar_one()
        seg.end_seconds = 19.9
        seg.raw_text = "hi xray yankee alpha bravo"
        seg.words = [
            {"start": 10.0, "end": 10.5, "word": "hi", "confidence": 0.9},
            {"start": 10.5, "end": 15.0, "word": " xray", "confidence": 0.9},
            {"start": 15.0, "end": 18.5, "word": " yankee", "confidence": 0.9},
            {"start": 18.5, "end": 19.2, "word": " alpha", "confidence": 0.9},
            {"start": 19.2, "end": 19.9, "word": " bravo", "confidence": 0.9},
        ]
        seg_id = seg.id
        session.commit()
    token = claim_token(client, run_id)
    split = client.post(
        f"/review/{run_id}/segments/{seg_id}/split", data={"token": token, "word_index": 1}
    )
    assert split.status_code == 200, split.text
    pieces = [s for s in split.json()["segments"] if s["sourceSegmentId"] == str(seg_id)]
    assert [p["label"] for p in pieces] == ["S0", "S0"]
    assert _moves(client, run_id, token, ["S2", "S3"], str(other))[0] == 1
