"""The Console 2.0 speakers overview (issue #159) end to end.

/speakers is a LIVE page, so ``console_speakers_enabled`` branches content
rather than gating access: off must keep the legacy roster exactly as
shipped; on renders the new overview with resolver-backed numbers. These pin
the flag matrix, the sort allowlist's honest degrade, sort/view
cross-preservation (toggles and post-action re-renders), both views, the
empty state, and the verified badge / tier chip wiring.
"""

import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.auto_saved import renamed_before_the_reservation, store_auto_save
from tests.integration.conftest import seed_onboarded
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.naming import (
    UndoWindows,
    is_placeholder,
    plan_rename,
    rename_speaker_recorded,
    undo_naming,
)
from voxint.api.app import create_app
from voxint.api.speakers_query import is_unused_voice, speakers_overview
from voxint.config import Settings
from voxint.db.models import (
    EMBEDDING_DIM,
    AutoEnrollEvidence,
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    SpeakerAssignment,
    SpeakerEmbedding,
    TranscriptSegment,
)
from voxint.speakers.auto_enroll import auto_enroll_key
from voxint.speakers.matching import gates_from_settings

CREDS = ("reviewer", "s3cret")
SPACE = "titanet-large-v2"
BASE = datetime(2026, 1, 1, tzinfo=UTC)


def _make_client(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    *,
    speakers_enabled: bool,
) -> TestClient:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        console_speakers_enabled=speakers_enabled,
    )
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    client.auth = CREDS
    seed_onboarded(session_factory)
    return client


def _seed_speaker_with_activity(
    session: Session, name: str, *, minutes_rank: int, human: bool
) -> uuid.UUID:
    """One speaker attributed in one completed run; more segments = more rank."""
    speaker = Speaker(display_name=name)
    session.add(speaker)
    session.flush()
    media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
    session.add(media)
    session.flush()
    media.created_at = BASE + timedelta(days=minutes_rank)
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    session.add(run)
    session.flush()
    for i in range(minutes_rank):
        vector = [0.0] * EMBEDDING_DIM
        vector[i % EMBEDDING_DIM] = 1.0
        session.add(
            DiarizationTurn(
                pipeline_run_id=run.id,
                turn_index=i,
                start_seconds=float(i * 10),
                end_seconds=float(i * 10 + 8),
                label="S0",
                embedding=vector,
                embedding_space=SPACE,
            )
        )
        session.add(
            TranscriptSegment(
                pipeline_run_id=run.id,
                segment_index=i,
                start_seconds=float(i * 10),
                end_seconds=float(i * 10 + 8),
                raw_text="hello there",
                diarization_label="S0",
            )
        )
    if human:
        record_decision(
            session,
            pipeline_run_id=run.id,
            diarization_label="S0",
            decision=Decision.ASSIGN,
            operator="op",
            idempotency_key=f"k-{uuid.uuid4()}",
            speaker_id=speaker.id,
        )
    else:
        session.add(
            SpeakerAssignment(
                pipeline_run_id=run.id,
                diarization_label="S0",
                speaker_id=speaker.id,
                method="cosine",
                confidence=0.9,
                grounded=True,
            )
        )
    session.flush()
    return speaker.id


def test_speakers_enabled_default_is_true() -> None:
    """Tripwire: the default flipped to True at P4 activation (#159)."""
    default_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        csrf_secret="speakers-test-csrf-key",
    )
    assert default_settings.console_speakers_enabled is True


def test_explicit_false_restores_legacy_roster(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Rollback: explicit False restores the legacy roster."""
    client = _make_client(session_factory, tmp_path, speakers_enabled=False)
    with session_factory() as session:
        _seed_speaker_with_activity(session, "Alice", minutes_rank=1, human=True)
        session.commit()
    page = client.get("/speakers")
    assert page.status_code == 200
    assert "roster-card" in page.text
    assert 'class="lib-toolbar"' not in page.text


def test_flag_off_renders_legacy_roster(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=False)
    with session_factory() as session:
        _seed_speaker_with_activity(session, "Alice", minutes_rank=1, human=True)
        session.commit()
    page = client.get("/speakers")
    assert page.status_code == 200
    # Legacy markers present, new-kit markers absent.
    assert "roster-card" in page.text
    assert 'class="lib-toolbar"' not in page.text
    assert 'class="view-toggle"' not in page.text


def test_flag_on_renders_overview_with_numbers(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        _seed_speaker_with_activity(session, "Alice", minutes_rank=2, human=True)
        _seed_speaker_with_activity(session, "Bob", minutes_rank=1, human=False)
        session.commit()
    page = client.get("/speakers")
    assert page.status_code == 200
    assert 'class="lib-toolbar"' in page.text
    assert "2 people" in page.text
    assert "1 verified by you" in page.text
    # Alice (human assign) carries the verified chip; Bob (grounded, no
    # diagnostics row) reads as the editor files him (#893), never "weak" and
    # never "Needs review", which is kept for voices Voxint saved by itself.
    assert "verified" in page.text
    assert "Matched automatically" in page.text
    assert "Needs review" not in page.text
    # Unnamed voices listed first: Bob (unverified) before Alice (verified).
    assert page.text.index("Bob") < page.text.index("Alice")


def test_status_chips_use_the_editors_words(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """#893: a person with no lines reads "Not heard yet", never "Unknown"; a
    voice Voxint saved by itself still reads "Needs review" (the editor's
    "Needs you"), while a voice match alone reads "Matched automatically"."""
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        session.add(Speaker(display_name="Quiet Person"))
        saved_id = _seed_speaker_with_activity(session, "Voice 3", minutes_rank=1, human=False)
        run_id = session.execute(
            select(SpeakerAssignment.pipeline_run_id).where(
                SpeakerAssignment.speaker_id == saved_id
            )
        ).scalar_one()
        store_auto_save(
            session,
            record_decision(
                session,
                pipeline_run_id=run_id,
                diarization_label="S0",
                speaker_id=saved_id,
                decision=Decision.AUTO_ENROLL,
                operator="system:auto_enroll",
                idempotency_key=f"auto_enroll:{run_id}:S0",
            ),
        )
        _seed_speaker_with_activity(session, "Matched Person", minutes_rank=2, human=False)
        session.commit()
    for view in ("table", "cards"):
        page = client.get(f"/speakers?view={view}").text
        assert page.count(">Not heard yet</span>") == 1
        assert page.count(">Needs review</span>") == 1
        assert page.count(">Matched automatically</span>") == 1
        assert ">Unknown</span>" not in page
        assert "never heard" not in page


def test_sorts_apply_and_unknown_degrades(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        _seed_speaker_with_activity(session, "Zed", minutes_rank=3, human=False)
        _seed_speaker_with_activity(session, "Amy", minutes_rank=1, human=False)
        session.commit()
    by_name = client.get("/speakers", params={"sort": "name"})
    assert by_name.text.index("Amy") < by_name.text.index("Zed")
    by_minutes = client.get("/speakers", params={"sort": "minutes"})
    assert by_minutes.text.index("Zed") < by_minutes.text.index("Amy")
    degraded = client.get("/speakers", params={"sort": "nope", "view": "bogus"})
    assert degraded.status_code == 200
    # Degrades to the defaults: minutes ordering, cards view.
    assert degraded.text.index("Zed") < degraded.text.index("Amy")
    assert 'class="lib-cards"' in degraded.text


def test_view_toggle_and_cross_preservation(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        _seed_speaker_with_activity(session, "Alice", minutes_rank=1, human=True)
        session.commit()
    table = client.get("/speakers", params={"sort": "name", "view": "table"})
    assert 'class="grid-table' in table.text
    # Each toggle's links carry the other control's current value.
    assert "/speakers?sort=name&view=cards" in table.text  # view links keep sort
    assert "/speakers?sort=minutes&view=table" in table.text  # sort links keep view
    cards = client.get("/speakers", params={"sort": "name", "view": "cards"})
    assert 'class="lib-cards"' in cards.text


def _csrf(client: TestClient, marker: str) -> str:
    """Scrape a minted token out of the rendered page by data-csrf-{marker}."""
    import re

    page = client.get("/speakers")
    match = re.search(
        rf'name="csrf_token" value="([^"]+)"\s*data-csrf-{re.escape(marker)}',
        page.text,
    )
    if match:
        return match.group(1)
    fields = re.findall(r'name="csrf_token" value="([^"]+)"', page.text)
    assert fields, "no csrf token rendered"
    return fields[0]


def test_actions_preserve_sort_view_and_rerender_overview(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(
            session, "Alice", minutes_rank=1, human=True
        )
        session.commit()
    token = _csrf(client, "rename")
    # Plain POST: 303 back to the page with sort/view preserved.
    plain = client.post(
        f"/speakers/{speaker_id}/rename?sort=name&view=table",
        data={"display_name": "Alicia", "csrf_token": token},
        follow_redirects=False,
    )
    assert plain.status_code == 303
    assert plain.headers["location"] == "/speakers?sort=name&view=table"
    # htmx POST: the overview fragment, not the legacy roster fragment.
    fragment = client.post(
        f"/speakers/{speaker_id}/rename?sort=name&view=table",
        data={"display_name": "Alicia B", "csrf_token": token},
        headers={"HX-Request": "true"},
    )
    assert fragment.status_code == 200
    assert 'class="lib-toolbar"' in fragment.text
    assert "Alicia B" in fragment.text
    assert "roster-card" not in fragment.text
    # An operator refusal re-renders the overview inline (duplicate name 409-free).
    with session_factory() as session:
        _seed_speaker_with_activity(session, "Taken", minutes_rank=1, human=True)
        session.commit()
    refused = client.post(
        f"/speakers/{speaker_id}/rename?sort=name&view=table",
        data={"display_name": "Taken", "csrf_token": token},
        headers={"HX-Request": "true"},
    )
    assert refused.status_code == 200
    assert 'class="error"' in refused.text


def test_flag_off_post_paths_unchanged(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=False)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(
            session, "Alice", minutes_rank=1, human=True
        )
        session.commit()
    token = _csrf(client, "rename")
    plain = client.post(
        f"/speakers/{speaker_id}/rename",
        data={"display_name": "Alicia", "csrf_token": token},
        follow_redirects=False,
    )
    assert plain.status_code == 303
    assert plain.headers["location"] == "/speakers"
    fragment = client.post(
        f"/speakers/{speaker_id}/rename",
        data={"display_name": "Alicia B", "csrf_token": token},
        headers={"HX-Request": "true"},
    )
    assert "roster-card" in fragment.text
    assert 'class="lib-toolbar"' not in fragment.text


def test_empty_state_and_restore_section(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    empty = client.get("/speakers")
    assert empty.status_code == 200
    assert "No speakers yet" in empty.text
    with session_factory() as session:
        speaker = Speaker(display_name="Gone")
        session.add(speaker)
        session.flush()
        speaker.deleted_at = BASE
        session.commit()
    page = client.get("/speakers")
    assert "Former speakers (1)" in page.text
    assert "Restore" in page.text


# ---- Profile page (#159): dark routes, stats, edits, OOB refresh -----------


def _seed_candidate(
    session: Session, speaker_id: uuid.UUID, field: str, value: str
) -> uuid.UUID:
    """One proposed research draft for the speaker (test_speaker_profile idiom)."""
    from voxint.db.models import EnrichmentCandidate, EnrichmentProducerRun

    now = datetime.now(UTC)
    run = EnrichmentProducerRun(
        producer="test-producer",
        producer_version="1",
        target_kind="speaker",
        speaker_id=speaker_id,
        covered_fields=[field],
        generation=1,
        outcome="found",
        idempotency_key=f"prod-{uuid.uuid4()}",
        started_at=now,
        completed_at=now,
    )
    session.add(run)
    session.flush()
    cand = EnrichmentCandidate(
        producer_run_id=run.id,
        target_kind="speaker",
        speaker_id=speaker_id,
        field=field,
        value=value,
    )
    session.add(cand)
    session.flush()
    return cand.id


def _profile_edit_token(page_text: str) -> str:
    """The CSRF token inside a profile-panel edit form (it is the hidden input
    immediately followed by the ``field`` input)."""
    import re

    match = re.search(
        r'name="csrf_token" value="([^"]+)">\s*<input type="hidden" name="field"',
        page_text,
    )
    assert match, "no profile edit form on the page"
    return match.group(1)


def _decision_token(page_text: str) -> str:
    """The CSRF token inside a research decision form (followed by the nonce)."""
    import re

    match = re.search(
        r'name="csrf_token" value="([^"]+)">\s*<input type="hidden" name="nonce"',
        page_text,
    )
    assert match, "no decision form on the page"
    return match.group(1)


def test_profile_routes_dark_when_flag_off(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=False)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(
            session, "Alice", minutes_rank=1, human=True
        )
        session.commit()
    assert client.get(f"/speakers/{speaker_id}").status_code == 404
    assert (
        client.post(
            f"/speakers/{speaker_id}/profile", data={"field": "bio", "value": "x"}
        ).status_code
        == 404
    )


def test_profile_page_renders_stats_research_and_recordings(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(
            session, "Alice", minutes_rank=2, human=True
        )
        session.commit()
    page = client.get(f"/speakers/{speaker_id}")
    assert page.status_code == 200
    assert "Alice" in page.text
    assert "verified" in page.text
    # Stats tiles in plain words (#880): lines, not segments; the match tile
    # says it is the best one, never an average.
    assert "FIRST HEARD" in page.text
    assert re.search(r'tile-label">LINES?</div>', page.text)
    assert "SEGMENTS" not in page.text
    assert "AVG MATCH" not in page.text
    assert "BEST VOICE MATCH" in page.text
    # Profile panel with edit forms, research block, recordings table.
    assert 'id="profile-panel"' in page.text
    assert "not set" in page.text
    assert f'id="research-{speaker_id}"' in page.text
    # Heard In rows open the run in the editor (#682: the media area is always on).
    assert "/editor?run=" in page.text
    assert 'href="/runs/' not in page.text
    assert "verified" in page.text  # the human-assign chip on the appearance
    # The "..." overflow menu carries the Archive action with its own CSRF token.
    assert f'action="/speakers/{speaker_id}/archive' in page.text
    assert "Archive speaker" in page.text


def test_profile_heard_in_links_open_the_editor(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(session, "Alice", minutes_rank=2, human=True)
        session.commit()
    page = client.get(f"/speakers/{speaker_id}")
    assert page.status_code == 200
    hrefs = re.findall(r'href="(/media/[0-9a-f-]+/editor\?run=[0-9a-f-]+)"', page.text)
    assert hrefs, "Heard In rows should link to the editor"
    assert 'href="/runs/' not in page.text
    # The link actually resolves.
    editor = client.get(hrefs[0])
    assert editor.status_code == 200


def test_profile_overflow_archive_posts_with_its_own_csrf_token(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(session, "Alice", minutes_rank=2, human=True)
        session.commit()
    page = client.get(f"/speakers/{speaker_id}")
    match = re.search(
        rf'action="(/speakers/{speaker_id}/archive[^"]*)"[^>]*>\s*'
        r'<input type="hidden" name="csrf_token" value="([^"]+)"',
        page.text,
        re.S,
    )
    assert match, "overflow menu should carry an archive form with a CSRF token"
    action, token = match.group(1).replace("&amp;", "&"), match.group(2)
    # A token minted for another scope is refused.
    wrong = client.post(action, data={"csrf_token": "not-a-token"}, follow_redirects=False)
    assert wrong.status_code == 403
    done = client.post(action, data={"csrf_token": token}, follow_redirects=False)
    assert done.status_code == 303
    assert done.headers["location"].startswith("/speakers")
    with session_factory() as session:
        assert session.get(Speaker, speaker_id).deleted_at is not None


def test_profile_tombstone_redirects_and_archived_reads_only(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    from voxint.speakers.roster import merge_speakers as do_merge

    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        source = _seed_speaker_with_activity(session, "Dupe", minutes_rank=1, human=True)
        target = _seed_speaker_with_activity(session, "Keep", minutes_rank=1, human=True)
        do_merge(session, source, target)
        archived = _seed_speaker_with_activity(
            session, "Old voice", minutes_rank=1, human=True
        )
        session.commit()
    moved = client.get(f"/speakers/{source}", follow_redirects=False)
    assert moved.status_code == 303
    assert moved.headers["location"] == f"/speakers/{target}"
    with session_factory() as session:
        session.get(Speaker, archived).deleted_at = BASE
        session.commit()
    page = client.get(f"/speakers/{archived}")
    assert page.status_code == 200
    assert "archived" in page.text
    assert 'name="field"' not in page.text  # no edit forms
    assert f'id="research-{archived}"' not in page.text  # research off
    refused = client.post(
        f"/speakers/{archived}/profile",
        data={"field": "bio", "value": "x", "csrf_token": "bogus"},
    )
    assert refused.status_code == 403  # CSRF refuses before the archived check


def test_profile_manual_edit_set_clear_and_refusals(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(
            session, "Alice", minutes_rank=1, human=True
        )
        session.commit()
    token = _profile_edit_token(client.get(f"/speakers/{speaker_id}").text)
    # Plain POST: 303 back to the page; the value persists with manual provenance.
    plain = client.post(
        f"/speakers/{speaker_id}/profile",
        data={"field": "bio", "value": "Ornithologist.", "csrf_token": token},
        follow_redirects=False,
    )
    assert plain.status_code == 303
    assert plain.headers["location"] == f"/speakers/{speaker_id}"
    page = client.get(f"/speakers/{speaker_id}")
    assert "Ornithologist." in page.text
    assert "Entered by hand" in page.text
    # htmx POST: the refreshed panel fragment only.
    fragment = client.post(
        f"/speakers/{speaker_id}/profile",
        data={"field": "affiliation", "value": "Birds Inc", "csrf_token": token},
        headers={"HX-Request": "true"},
    )
    assert fragment.status_code == 200
    assert 'id="profile-panel"' in fragment.text
    assert "Birds Inc" in fragment.text
    assert "<h1>" not in fragment.text
    # Clear removes the field.
    cleared = client.post(
        f"/speakers/{speaker_id}/profile",
        data={"field": "bio", "action": "clear", "csrf_token": token},
        headers={"HX-Request": "true"},
    )
    assert "Ornithologist." not in cleared.text
    # Missing CSRF: uniform 403 before any write.
    assert (
        client.post(
            f"/speakers/{speaker_id}/profile", data={"field": "bio", "value": "x"}
        ).status_code
        == 403
    )
    # Unknown field: operator error rendered inline, nothing stored.
    bad = client.post(
        f"/speakers/{speaker_id}/profile",
        data={"field": "name", "value": "x", "csrf_token": token},
        headers={"HX-Request": "true"},
    )
    assert bad.status_code == 200
    assert 'class="error"' in bad.text


def test_profile_decision_refreshes_panel_out_of_band(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(
            session, "Alice", minutes_rank=1, human=True
        )
        cand = _seed_candidate(session, speaker_id, "bio", "Wrote the book on birds.")
        reject_me = _seed_candidate(session, speaker_id, "affiliation", "Birds Inc")
        session.commit()
    page = client.get(f"/speakers/{speaker_id}")
    assert "Wrote the book on birds." in page.text  # proposed draft visible
    assert "?page=profile" in page.text  # research URLs carry the page context
    token = _decision_token(page.text)
    # htmx accept from the profile page: research fragment PLUS the profile
    # panel out-of-band, already showing the materialized value.
    resp = client.post(
        f"/speakers/{speaker_id}/research/candidates/{cand}/decision?page=profile",
        data={"csrf_token": token, "nonce": uuid.uuid4().hex, "verdict": "accept"},
        headers={"HX-Request": "true"},
    )
    assert resp.status_code == 200
    assert f'id="research-{speaker_id}"' in resp.text
    assert 'hx-swap-oob="true"' in resp.text
    assert 'id="profile-panel"' in resp.text
    assert "Filled in by web research" in resp.text
    assert "Wrote the book on birds." in resp.text
    # No-JS decision from the profile page: a full-page 303, never a bare fragment.
    nojs = client.post(
        f"/speakers/{speaker_id}/research/candidates/{reject_me}/decision?page=profile",
        data={"csrf_token": token, "nonce": uuid.uuid4().hex, "verdict": "reject"},
        follow_redirects=False,
    )
    assert nojs.status_code == 303
    assert nojs.headers["location"] == f"/speakers/{speaker_id}"
    # Off the profile page the decision response stays the plain fragment.
    third = _seed_candidate_committed(session_factory, speaker_id)
    fragment = client.post(
        f"/speakers/{speaker_id}/research/candidates/{third}/decision",
        data={"csrf_token": token, "nonce": uuid.uuid4().hex, "verdict": "reject"},
        headers={"HX-Request": "true"},
    )
    assert fragment.status_code == 200
    assert 'hx-swap-oob="true"' not in fragment.text


def _seed_candidate_committed(
    session_factory: sessionmaker[Session], speaker_id: uuid.UUID
) -> uuid.UUID:
    with session_factory() as session:
        cand = _seed_candidate(session, speaker_id, "link", "https://example.org/x")
        session.commit()
    return cand


def test_overview_names_link_to_profiles(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(
            session, "Alice", minutes_rank=1, human=True
        )
        session.commit()
    page = client.get("/speakers")
    assert f'href="/speakers/{speaker_id}"' in page.text


# ---- Overview reminders (#159): pending names + unverified high-activity ---


def _seed_name_candidate(
    session: Session, run_id: uuid.UUID, label: str, value: str
) -> uuid.UUID:
    """One proposed speaker-name draft on a run's diarization label."""
    from voxint.db.models import EnrichmentCandidate, EnrichmentProducerRun

    now = datetime.now(UTC)
    producer = EnrichmentProducerRun(
        producer="test-producer",
        producer_version="1",
        target_kind="run_label",
        pipeline_run_id=run_id,
        diarization_label=label,
        covered_fields=["name"],
        generation=1,
        outcome="found",
        idempotency_key=f"prod-{uuid.uuid4()}",
        started_at=now,
        completed_at=now,
    )
    session.add(producer)
    session.flush()
    cand = EnrichmentCandidate(
        producer_run_id=producer.id,
        target_kind="run_label",
        pipeline_run_id=run_id,
        diarization_label=label,
        field="name",
        value=value,
    )
    session.add(cand)
    session.flush()
    return cand.id


def test_reminders_unverified_high_activity_and_no_draft_name_reminder(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        # 40 segments x 8s = 320s > the 5-minute floor, no human ruling.
        _seed_speaker_with_activity(
            session, "Loud stranger", minutes_rank=40, human=False
        )
        # Below the floor: never in the strip (#159), but listed in its section.
        _seed_speaker_with_activity(session, "Quiet voice", minutes_rank=1, human=False)
        # Verified: never a reminder however active.
        _seed_speaker_with_activity(session, "Known voice", minutes_rank=40, human=True)
        run_id = session.execute(
            select(PipelineRun.id).limit(1)
        ).scalar_one()
        _seed_name_candidate(session, run_id, "S0", "Dr. Example")
        _seed_name_candidate(session, run_id, "S1", "Someone Else")
        session.commit()
    page = client.get("/speakers")
    assert page.status_code == 200
    # Stored name drafts have no review surface in the editor, so the page no
    # longer points at them (#833): the editor's voice cards suggest heard
    # names on their own.
    assert "name suggestion" not in page.text
    start = page.text.index('aria-label="Action reminders"')
    strip = page.text[start : page.text.index("</div>", start)]
    assert "1 voice to check first:" in strip
    assert "Loud stranger</a>" in strip
    assert "Quiet voice" not in strip
    # Both are unverified with real names, so the section lists both.
    assert re.search(r"Named, not yet confirmed <span[^>]*>\(2\)", page.text)
    assert "TO DO" in page.text


def test_reminders_absent_when_no_work_waits(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        _seed_speaker_with_activity(session, "Alice", minutes_rank=1, human=True)
        session.commit()
    page = client.get("/speakers")
    assert "TO DO" not in page.text


def test_archived_speaker_refuses_research_mutations(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Archived = read-only at the mutation boundary too (#159 review): a
    stale form must not start research or decide drafts for an archived
    speaker, whatever the page promised before archival."""
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(
            session, "Shelved", minutes_rank=1, human=True
        )
        cand = _seed_candidate(session, speaker_id, "bio", "A draft.")
        session.commit()
    page = client.get(f"/speakers/{speaker_id}")
    decision_token = _decision_token(page.text)
    with session_factory() as session:
        session.get(Speaker, speaker_id).deleted_at = BASE
        session.commit()
    refused = client.post(
        f"/speakers/{speaker_id}/research/candidates/{cand}/decision",
        data={
            "csrf_token": decision_token,
            "nonce": uuid.uuid4().hex,
            "verdict": "accept",
        },
    )
    assert refused.status_code == 409
    # No decision was recorded and nothing materialized.
    from voxint.db.models import ProfileReviewDecision, SpeakerProfile

    with session_factory() as session:
        assert session.query(ProfileReviewDecision).count() == 0
        assert session.query(SpeakerProfile).count() == 0


def test_flag_off_legacy_research_stays_single_id(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Alias-aware draft gathering is a Console 2.0 behavior: with the flag
    off, the legacy roster renders exactly the drafts it always did (a merged
    source's drafts do NOT appear), while the flag-on profile page shows them."""
    from voxint.speakers.roster import merge_speakers as do_merge

    with session_factory() as session:
        source = _seed_speaker_with_activity(session, "Src", minutes_rank=1, human=True)
        target = _seed_speaker_with_activity(session, "Tgt", minutes_rank=1, human=True)
        _seed_candidate(session, source, "bio", "Draft recorded under the source.")
        do_merge(session, source, target)
        session.commit()
    legacy = _make_client(session_factory, tmp_path, speakers_enabled=False)
    page = legacy.get("/speakers")
    assert page.status_code == 200
    assert "Draft recorded under the source." not in page.text
    modern = _make_client(session_factory, tmp_path, speakers_enabled=True)
    profile = modern.get(f"/speakers/{target}")
    assert "Draft recorded under the source." in profile.text


# ---------------------------------------- #181 possible-duplicates reminder card


def _seed_speaker_with_embedding(
    session: Session, name: str, vector: list[float]
) -> uuid.UUID:
    """A speaker with one enrollment centroid and no activity."""
    speaker = Speaker(display_name=name)
    session.add(speaker)
    session.flush()
    session.add(
        SpeakerEmbedding(
            speaker_id=speaker.id,
            embedding_space=SPACE,
            embedding=vector,
        )
    )
    session.flush()
    return speaker.id


def _unit_vector(*components: tuple[int, float]) -> list[float]:
    import math as _m

    vector = [0.0] * EMBEDDING_DIM
    for dim, value in components:
        vector[dim] = value
    norm = _m.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector]


def test_possible_duplicates_card_shown(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """When two speakers have near-identical centroids, the reminder card appears."""
    vec_a = _unit_vector((0, 1.0), (1, 0.1))
    vec_b = _unit_vector((0, 1.0), (1, 0.15))
    with session_factory() as session:
        _seed_speaker_with_embedding(session, "NearAlice", vec_a)
        _seed_speaker_with_embedding(session, "NearBob", vec_b)
        seed_onboarded(session_factory)
        session.commit()
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    page = client.get("/speakers")
    assert page.status_code == 200
    assert "sound alike" in page.text
    assert "NearAlice" in page.text
    assert "NearBob" in page.text


def test_possible_duplicates_card_absent_when_no_pairs(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Orthogonal centroids produce no duplicate card."""
    vec_a = _unit_vector((0, 1.0))
    vec_b = _unit_vector((1, 1.0))
    with session_factory() as session:
        _seed_speaker_with_embedding(session, "FarAlice", vec_a)
        _seed_speaker_with_embedding(session, "FarBob", vec_b)
        seed_onboarded(session_factory)
        session.commit()
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    page = client.get("/speakers")
    assert page.status_code == 200
    assert "sound alike" not in page.text


# ---- #245 Speaker creation from overview ------------------------------------


def _csrf_create(client: TestClient) -> str:
    """Scrape the create-speaker CSRF token from the rendered overview page."""
    import re

    page = client.get("/speakers")
    pattern = r'class="spk-create-form".*?name="csrf_token" value="([^"]+)"'
    match = re.search(pattern, page.text, re.S)
    assert match, "no create-speaker csrf token rendered"
    return match.group(1)


def test_create_speaker_success(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    token = _csrf_create(client)
    resp = client.post(
        "/speakers",
        data={"display_name": "New Person", "csrf_token": token},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert "/speakers/" in resp.headers["location"]
    with session_factory() as session:
        speaker = session.execute(
            select(Speaker).where(Speaker.display_name == "New Person")
        ).scalar_one()
        assert speaker is not None


def test_create_speaker_empty_name_rejected(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    token = _csrf_create(client)
    resp = client.post(
        "/speakers",
        data={"display_name": "   ", "csrf_token": token},
    )
    assert resp.status_code == 200
    assert "A name must be 1 to 120 characters long." in resp.text


def test_create_speaker_duplicate_name_409(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        session.add(Speaker(display_name="Existing"))
        session.commit()
    token = _csrf_create(client)
    resp = client.post(
        "/speakers",
        data={"display_name": "Existing", "csrf_token": token},
    )
    assert resp.status_code == 200
    assert "already exists" in resp.text


# ---- #245 Verified / unverified grouping ------------------------------------


def test_overview_groups_verified_and_unverified(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        _seed_speaker_with_activity(session, "VerifiedAlice", minutes_rank=2, human=True)
        _seed_speaker_with_activity(session, "UnverifiedBob", minutes_rank=1, human=False)
        session.commit()
    page = client.get("/speakers?view=table")
    assert page.status_code == 200
    assert "Known speakers" in page.text
    # A named but unverified voice is not "unnamed" (UX audit B1).
    assert "Unnamed voices" not in page.text
    assert "Named, not yet confirmed" in page.text
    known_pos = page.text.index("Known speakers")
    unnamed_pos = page.text.index("Named, not yet confirmed")
    assert unnamed_pos < known_pos
    assert "UnverifiedBob" in page.text[unnamed_pos:known_pos]
    assert "VerifiedAlice" in page.text[known_pos:]


# ---- #245 Heard-name annotation ---------------------------------------------


def test_heard_name_annotation_shown(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(
            session, "Unknown voice 1", minutes_rank=1, human=False
        )
        run_id = session.execute(
            select(SpeakerAssignment.pipeline_run_id).where(
                SpeakerAssignment.speaker_id == speaker_id
            )
        ).scalar_one()
        session.add(
            SpeakerAssignment(
                pipeline_run_id=run_id,
                diarization_label="S0",
                method="llm_hint",
                proposed_name="Sam",
            )
        )
        session.commit()
    page = client.get("/speakers?view=table")
    assert page.status_code == 200
    assert '"Sam?" heard name' in page.text
    assert "Review →" in page.text


def test_create_speaker_requires_csrf(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    resp = client.post("/speakers", data={"display_name": "No Token"})
    assert resp.status_code == 403


def test_rename_json_requires_csrf_and_reports_errors(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        speaker_id = _seed_speaker_with_activity(
            session, "Alice", minutes_rank=1, human=True
        )
        _seed_speaker_with_activity(session, "Taken", minutes_rank=1, human=True)
        session.commit()
    url = f"/speakers/{speaker_id}/rename"
    headers = {"accept": "application/json"}
    denied = client.post(url, data={"display_name": "Alicia"}, headers=headers)
    assert denied.status_code == 403
    token = _csrf(client, "rename")
    renamed = client.post(
        url, data={"display_name": " Alicia ", "csrf_token": token}, headers=headers
    )
    assert renamed.status_code == 200
    body = renamed.json()
    assert {k: body[k] for k in ("id", "displayName")} == {
        "id": str(speaker_id),
        "displayName": "Alicia",
    }
    # Every rename is recorded and can be undone until its stamped deadline.
    assert body["eventId"] and body["undoExpiresAt"]
    refused = client.post(
        url, data={"display_name": "Taken", "csrf_token": token}, headers=headers
    )
    assert refused.status_code == 400
    assert refused.json()["detail"]
    with session_factory() as session:
        assert session.get(Speaker, speaker_id).display_name == "Alicia"


# ---- UX audit P12: unused placeholder voices --------------------------------


def _auto_enrolled_placeholder(session: Session, name: str) -> uuid.UUID:
    """A speaker auto-enrollment created on a run a re-run has since replaced:
    the ledger keeps its provenance, but no current recording uses it."""
    speaker = Speaker(display_name=name)
    session.add(speaker)
    media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
    session.add(media)
    session.flush()
    old_run = PipelineRun(
        media_item_id=media.id, status=RunStatus.COMPLETED.value, created_at=BASE
    )
    session.add(old_run)
    session.flush()
    store_auto_save(
        session,
        record_decision(
            session,
            pipeline_run_id=old_run.id,
            diarization_label="S0",
            speaker_id=speaker.id,
            decision=Decision.AUTO_ENROLL,
            operator="system:auto_enroll",
            idempotency_key=auto_enroll_key(old_run.id, "S0", 1),
        ),
    )
    session.add(
        AutoEnrollEvidence(
            pipeline_run_id=old_run.id,
            diarization_label="S0",
            decision="created",
            reason="synthetic",
        )
    )
    session.add(
        PipelineRun(
            media_item_id=media.id,
            status=RunStatus.COMPLETED.value,
            created_at=BASE + timedelta(days=1),
        )
    )
    session.flush()
    return speaker.id


def test_unused_placeholder_voices_hide_behind_a_toggle(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """A "Voice N" with no current recording and no name is hidden by default,
    counted, and shown again with ?unused=1. Nothing is deleted."""
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        _seed_speaker_with_activity(session, "Voice 1", minutes_rank=1, human=False)
        orphan_id = _auto_enrolled_placeholder(session, "Voice 2")
        named_empty = Speaker(display_name="Dana Lopez")
        # Added by hand and given a placeholder-shaped name: never hidden.
        hand_made = Speaker(display_name="Voice 3")
        session.add_all([named_empty, hand_made])
        session.commit()
        hand_made_id = hand_made.id

    page = client.get("/speakers?view=cards")
    assert page.status_code == 200
    assert f'href="/speakers/{orphan_id}"' not in page.text
    assert "Voice 1" in page.text  # still used by a recording
    assert "Dana Lopez" in page.text  # has a real name, so it stays
    assert f'href="/speakers/{hand_made_id}"' in page.text
    assert 'data-unused-voices="1"' in page.text
    assert "1 unused voice hidden" in page.text
    assert 'href="/speakers?sort=minutes&view=cards&unused=1">Show unused voices</a>' in page.text

    shown = client.get("/speakers?view=cards&unused=1")
    assert f'href="/speakers/{orphan_id}"' in shown.text
    assert "Hide unused voices" in shown.text
    # Sort links keep the toggle.
    assert "&view=cards&unused=1" in shown.text

    with session_factory() as session:
        assert session.get(Speaker, orphan_id) is not None


def test_only_unused_voices_does_not_claim_no_speakers(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        _auto_enrolled_placeholder(session, "Voice 7")
        session.commit()
    page = client.get("/speakers")
    assert "No speakers yet" not in page.text
    assert 'data-unused-voices="1"' in page.text


def test_duplicate_reminder_marks_a_hidden_voice(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Review of UX batch 2: a possible-duplicate pair may name a voice hidden as
    unused; the reminder says so instead of naming a card that isn't there."""
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    vector = [0.0] * EMBEDDING_DIM
    vector[0] = 1.0
    with session_factory() as session:
        kept_id = _seed_speaker_with_activity(session, "Dana Lopez", minutes_rank=1, human=True)
        hidden_id = _auto_enrolled_placeholder(session, "Voice 4")
        for sid in (kept_id, hidden_id):
            session.add(
                SpeakerEmbedding(
                    speaker_id=sid, embedding=vector, embedding_space=SPACE
                )
            )
        session.commit()
    page = client.get("/speakers?view=cards")
    assert "pair of voices sound alike" in page.text
    assert f'href="/speakers/{hidden_id}">Voice 4</a> <span class="oc-muted"' in page.text
    assert "(unused, hidden below)" in page.text
    shown = client.get("/speakers?view=cards&unused=1")
    assert "(unused, hidden below)" not in shown.text


# ---- #861: one rule for "unnamed voice" --------------------------------------

_WINDOWS = UndoWindows(grace_seconds=300, cross_recording_seconds=3600)


def _rename_by_person(session: Session, speaker_id: uuid.UUID, new_name: str) -> uuid.UUID:
    """Rename through the shared naming service from the Speakers page (no
    recording), as a person would; returns the rename event's id."""
    plan = plan_rename(session, speaker_id, new_name)
    outcome = rename_speaker_recorded(
        session,
        speaker_id,
        new_name,
        run_id=None,
        operator="ben",
        user_id=None,
        idempotency_key=uuid.uuid4().hex,
        expected=plan.fingerprint,
        windows=_WINDOWS,
    )
    return outcome.event_id


def _groups(
    session_factory: sessionmaker[Session], speaker_id: uuid.UUID
) -> tuple[bool, bool, bool]:
    """(in Unnamed, in Named-not-confirmed, hidden as unused) for one speaker."""
    with session_factory() as session:
        overview = speakers_overview(session, gates_from_settings(Settings()))
    (row,) = [r for r in overview.rows if r.entry.speaker.id == speaker_id]
    return row in overview.unnamed, row in overview.named_unconfirmed, is_unused_voice(row)


def _unnamed_heading_ids(page_text: str) -> str:
    """The HTML of the "Waiting for a name" group alone."""
    start = page_text.index('id="unnamed-voices"')
    end = page_text.find('id="named-unconfirmed"', start)
    return page_text[start:] if end == -1 else page_text[start:end]


def test_auto_created_voice_never_renamed_is_unnamed(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        voice_id = _auto_enrolled_placeholder(session, "Voice 7")
        session.commit()
    assert _groups(session_factory, voice_id) == (True, False, True)
    page = client.get("/speakers?view=cards&unused=1")
    assert f'href="/speakers/{voice_id}"' in _unnamed_heading_ids(page.text)


def test_voice_a_person_renamed_to_a_placeholder_shape_is_named(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """A person chose "Voice 40": the editor treats it as named, so the
    Speakers page does too, and it is not hidden as an unused voice."""
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        voice_id = _auto_enrolled_placeholder(session, "Voice 2")
        session.commit()
        # Before #935 reserved the shape, a person could choose "Voice 40".
        renamed_before_the_reservation(session, voice_id, "Voice 40")
        session.commit()
        speaker = session.get(Speaker, voice_id)
        assert speaker is not None and speaker.display_name == "Voice 40"
        assert not is_placeholder(session, speaker)
    assert _groups(session_factory, voice_id) == (False, True, False)
    page = client.get("/speakers?view=cards")
    assert f'href="/speakers/{voice_id}"' in page.text
    assert 'id="unnamed-voices"' not in page.text


def test_hand_created_placeholder_shaped_voice_is_named(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        hand_made = Speaker(display_name="Voice 3")
        session.add(hand_made)
        session.commit()
        voice_id = hand_made.id
    assert _groups(session_factory, voice_id) == (False, True, False)
    page = client.get("/speakers?view=cards")
    assert f'href="/speakers/{voice_id}"' in page.text
    assert 'id="unnamed-voices"' not in page.text


def test_hand_created_voice_heard_only_in_the_trash_hides_but_stays_named(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """A hand-made "Voice N" heard only on a trashed recording is out of review
    (hidden as unused), and shown on request under the named group."""
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        voice_id = _seed_speaker_with_activity(
            session, "Voice 6", minutes_rank=1, human=False
        )
        media = session.scalars(
            select(MediaItem)
            .join(PipelineRun, PipelineRun.media_item_id == MediaItem.id)
            .join(SpeakerAssignment, SpeakerAssignment.pipeline_run_id == PipelineRun.id)
            .where(SpeakerAssignment.speaker_id == voice_id)
        ).one()
        media.trashed_at = BASE + timedelta(days=30)
        session.commit()
    assert _groups(session_factory, voice_id) == (False, True, True)
    default = client.get("/speakers?view=cards")
    assert f'href="/speakers/{voice_id}"' not in default.text
    assert "1 unused voice hidden: no current recording uses it." in default.text
    shown = client.get("/speakers?view=cards&unused=1").text
    assert 'id="unnamed-voices"' not in shown
    named = shown[shown.index('id="named-unconfirmed"') :]
    assert f'href="/speakers/{voice_id}"' in named


def test_undone_rename_puts_the_voice_back_under_unnamed(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _make_client(session_factory, tmp_path, speakers_enabled=True)
    with session_factory() as session:
        voice_id = _auto_enrolled_placeholder(session, "Voice 5")
        session.commit()
        # Before #935 reserved the shape, a person could choose "Voice 41".
        event_id = renamed_before_the_reservation(session, voice_id, "Voice 41")
        session.commit()
    assert _groups(session_factory, voice_id) == (False, True, False)
    with session_factory() as session:
        undo_naming(
            session,
            event_id,
            operator="ben",
            user_id=None,
            idempotency_key=f"undo:{uuid.uuid4().hex}",
            run_id=None,
            allow_decision=True,
        )
        session.commit()
        speaker = session.get(Speaker, voice_id)
        assert speaker is not None and speaker.display_name == "Voice 5"
    assert _groups(session_factory, voice_id) == (True, False, True)
    page = client.get("/speakers?view=cards&unused=1")
    assert f'href="/speakers/{voice_id}"' in _unnamed_heading_ids(page.text)
