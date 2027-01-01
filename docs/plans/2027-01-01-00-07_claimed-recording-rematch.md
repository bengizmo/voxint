# Plan: carry-over reaches claimed recordings (#935 finding 2)

**Status:** done
**Tier:** High. It changes who may write under a live review claim, defines a lock order, and adds a migration.
**Base:** `main` at b0567c34 (0.56.0 + slice 0). Order: after voice-cuts slice 1, before the placeholder-voice lifecycle plan.

## Goal

Naming a voice in one recording settles the same voice in every other shown recording, including one open in an editor or opened in the last 30 minutes. The open editor picks up the change by itself and says what changed. A speaker write made against the old state is refused, never applied to a voice that moved under it.

## Assumptions and constraints

- Ben's decision (direction check, 2026-12-31): re-match claimed recordings too, under the claim lock; the open editor refetches and tells the user what changed. Releasing the claim when the tab is hidden was not chosen, so the heartbeat and the single-operator no-release rule (`frontend/src/components/MediaEditor.tsx:380-405`, #722) stay.
- Multi-user mode keeps today's skip: a run under a live claim is not re-matched while `voxint_multi_user` is on (coordinator ruling on the consult). The system cannot tell which operator's change a tick carries, so in multi-user mode every live claim is skipped, the operator's own included.
- "The claim lock" is the run row. Propagation locks it `FOR UPDATE` (`src/voxint/speakers/propagation.py:201-206`), and every console write takes it through `verify_claim(..., for_update=True)` (`src/voxint/adjudication/slots.py:125-149`).
- A re-match only re-derives unresolved and auto-saved labels, plus a grounded one whose person was archived (`propagation.py:226-253`). It writes no ruling and no sample, so it never overturns an operator ruling.
- The claim `revision` CAS (`slots.py:86-99`) must not move on a re-match, so the change signal is its own column.
- `_stamp` sets `matched_roster_at` on every finished attempt against a new fingerprint, no-op and tutorial included, and on a failure with the `failed:` prefix (`propagation.py:217-222`, `:265`, `:269-281`, `:290-297`). "Last checked" therefore reads `matched_roster_at` only when the fingerprint is not a failed one.
- The stale-piece checks of voice-cuts slice 4 reuse the precondition defined here.
- The tutorial run stays exempt.

## Proposed approach

### Lock order (binding for every writer)

`[auto-enroll advisory LOCK_KEY]` → run row `FOR UPDATE` → media row `FOR SHARE` → speaker rows in id order → child rows. Propagation try-locks the advisory lock and takes the run row with `lock_timeout = 5s` (`propagation.py:196-206`). Auto-enroll takes the advisory lock, then the run (`auto_enroll.py:589-590`). Console writes take the run row first and never the advisory lock. Speakers-page writes that move or delete a speaker's machine assignments (archive, merge, sample removal), and the console undos that archive the person they made, lock the runs grounded to that speaker first, in id order, then the speaker, and bump those runs' `rematch_seq` with the assignments. Under the speaker lock they re-read the run set: a run that gained an assignment since is locked NOWAIT, and if it is held the write is refused (Speakers page: an inline message; console: `busy`), never waited for while holding the speaker. The console undos lock both the runs and the speaker NOWAIT, since they already hold their own run. Other Speakers-page writes (rename) take speaker rows and never a run row afterwards. A docstring in `propagation.py` and a test pin this order. A console write that still loses a deadlock or lock wait (SQLSTATE 40P01 or 55P03) returns 409 with `X-Voxint-Conflict: busy` and "Voxint was updating this recording. Nothing was saved." The editor refetches and retries once with the same nonce (the writes are nonce-idempotent; verify is an upsert). A second failure shows the message.

### Steps

1. **Counter.** Migration adds `pipeline_runs.rematch_seq INTEGER NOT NULL DEFAULT 0`. `propagate_run` bumps it in the same transaction when `refresh_run_matches` rewrote at least one label (`changed` non-empty, `propagation.py:255-266`), keeping `updated_at` as `_stamp` does. A no-op re-match does not bump it.
2. **Fresh reads under locks.** `verify_claim` adds `.execution_options(populate_existing=True)` (`slots.py:141-143`), so a session that loaded the run before waiting on the lock sees the committed row. `refresh_run_claim` becomes `UPDATE … RETURNING rematch_seq` (`slots.py:152-190`), and `editor_refresh` (`src/voxint/api/routers/editor.py:582-612`) returns that value and does not trust its preloaded `session.get`. Unlocked snapshots (the editor's initial payload, `GET /review/{run}/labels` at `adjudication_api.py:3828`) read `rematch_seq` before and after assembling labels and lines and retry, at most three times, if it moved. A write response built while the row lock is held needs no bracket, since the counter cannot move under that lock.
3. **Sequence in every payload.** `_labels_response` (`adjudication_api.py:518`), the initial editor payload, the heartbeat, and the name-plan and merge-preview responses (`:1884`, `:834`) carry `rematchSeq`. `matchedRosterAt` is sent when the stamp is not a failure.
4. **Route classification.** A route marker (`speaker_write=True|False`, a small decorator or `openapi_extra` flag in `adjudication_api.py`) classifies every claim-gated route. Speaker writes require `rematch_seen`: label decision (`:722`), name-plan and name (`:1884`, `:1937`), rename-plan and rename from the editor (`:1908`, `:1998`), enroll (`:1768`), clear (`:3734`), merge preview and merge (`:834`, `:941`), segment relabel (`:1060`), segment verify (`:1236`; verifying confirms the line's speaker too). Not speaker writes: text, split, join, word marks, enrich names, and the undo routes (they revoke ledger rows and re-read; slice 2 checks that none restores a match-candidate snapshot, and any that does becomes a speaker write). A contract test in `tests/contracts/` walks the app's routes and fails on any claim-gated route without a marker, with a pinned list as a second check.
5. **Mandatory precondition.** A speaker write without `rematch_seen` gets 409 `X-Voxint-Conflict: reload`: "This page is out of date. Reload to keep working. Nothing was saved." A stale value gets 409 `rematched` with the fresh labels body. The check runs after `verify_claim(for_update=True)`. The CLI (`require_unclaimed`) is unaffected.
6. **Editor handling.**
   - Every response is bound to the token and an editor generation counter that moves on each claim, re-claim and whole-run adoption. A response started under another token or generation is dropped; a late heartbeat 409 for an old token does not set `claimLost` on a new claim.
   - After a re-claim, the editor fetches labels and adopts them before it re-enables writes.
   - Heartbeat: on a newer `rematchSeq` it runs the whole-run refetch through the write guard, as `refetchAfterUndoConflict` does (`MediaEditor.tsx:911-934`). If a write is in flight it waits for the next beat.
   - Background adoption preserves undo (`keepUndo`), the text draft and a merge suggestion whose labels did not move (`onLabelsChanged`, `:865-903`, today clears both).
   - Write responses adopt their `rematchSeq`. Every adoption whose sequence is newer than the last one diffs old and new label states and shows the notice, whatever the source.
   - A name or merge confirm keeps the `rematchSeq` of its preview and posts it. If a newer sequence is adopted while the confirm is open, the confirm closes with the notice and the typed name stays in its box.
7. **Notice.** A pure helper `frontend/src/lib/rematch-notice.ts` builds one polite live-region line, for example "Voxint checked this recording again after you named a voice: Voice 3 is now Carla Audit6." A suggestion reads "Voice 3 may be Bruno Audit6. Check it in the rail." A diagnostics-only change announces nothing. The 409 `rematched` path adds "Nothing was saved. Check the voice and try again."
8. **Activity.** `ActivityKind.SPEAKER_RECOGNISED`: one row per label whose effective speaker moved from none to a grounded person in a re-match, from `label_states` before and after inside `propagate_run`. Title "<name> recognised in <recording>", href the editor. Occurrence key `rematch:` + sha256 hex of `(run, label, speaker, fingerprint)`, 71 characters, under the 200 limit. Written only when `console_activity_enabled`. Home reads it: `home_query.recent_activity` (`src/voxint/api/home_query.py:232-251`) gains a fifth source that queries `activity_events` of this kind, and `home/home.html` renders it. The activity poller treats the new kind like `speaker_identified`. A new suggestion gets no activity row.
9. **Migration shape.** The `activity_events_kind_check` widening drops the constraint and adds it back in one step. It holds a short exclusive lock on `activity_events`, which is acceptable for a single-operator install: in one transaction, `NOT VALID` plus `VALIDATE` would gain nothing (slice 1 review). Downgrade deletes `speaker_recognised` rows first (as 0043 did), restores the old CHECK and drops the column.
10. **Skip rule.** `propagate_tick` and `stale_run_ids` take `multi_user: bool`, passed from `worker/tasks.py:730` (`get_settings().voxint_multi_user`). With multi-user off, the live-claim clause goes from the selection (`propagation.py:146-150`) and the locked recheck (`:207-213`). With it on, both stay, so claimed runs do not take up the batch.
11. **Copy.** "Why no match?" opens with "When Voxint last checked (10:07)" when a re-match has run (`frontend/src/lib/speaker-bands.ts:538-558`). Runs hides the "claimed · admin" pill when multi-user is off (`src/voxint/api/templates/legacy_runs/_run_row.html:34`).
12. **Deterministic trigger.** `voxint speakers propagate --once` runs one `propagate_tick` in the foreground and prints the summary, for the browser lane and for operators.

### Alternatives rejected

- Release the claim when hidden: not chosen by Ben; reopens the #722 reload race.
- Shorten `review_claim_ttl_seconds` (`config.py:117`): the heartbeat keeps an open tab's claim live anyway.
- Re-match on the next claim only: misses the open editor.
- `revision` as the signal: it is the claim CAS.
- `matched_roster_at` as the signal (GLM): no column, but every no-op re-match would force a refetch and open a spurious 409 window.
- SSE push: new infrastructure for under a minute of latency.
- An optional `rematch_seen`: an old tab could write against a moved voice forever.

## Acceptance criteria

**Requirement: claimed recordings are re-matched in single-operator mode.**
- Scenario: WHEN multi-user is off AND recording A is open with a live claim AND the operator names A's unresolved voice in recording B THEN the next tick re-matches A and its label resolves to the named person.
- Scenario: WHEN the re-match changes no label THEN `rematch_seq` is unchanged and the editor shows nothing.
- Scenario: WHEN A is the tutorial run THEN it is stamped and left unchanged.

**Requirement: multi-user keeps the skip.**
- Scenario: WHEN multi-user is on AND another operator holds a live claim on A THEN the tick skips A, as today, and A is not counted against the batch.

**Requirement: the open editor refetches and says what changed.**
- Scenario: WHEN A's `rematch_seq` moved THEN within one heartbeat A's rail shows the new resolution, the card is highlighted and a notice names the voice and the person; the undo toast and any draft survive.
- Scenario: WHEN a write response carries a newer sequence THEN it is adopted and the notice shows.
- Scenario: WHEN the operator names a second voice in B after the first naming re-matched B THEN the stale write is refused with the notice (expected, not a bug).

**Requirement: writes against the old state are refused.**
- Scenario: WHEN a speaker write posts an older `rematch_seen` THEN 409 `rematched` with fresh labels, nothing written, typed name kept.
- Scenario: WHEN a speaker write has no `rematch_seen` (a pre-upgrade tab) THEN 409 `reload` and nothing is written.
- Scenario: WHEN a confirm opened at sequence 4 is submitted after 5 was adopted THEN the confirm closed first and no write was sent.
- Scenario: WHEN a text edit is posted after a re-match THEN it is saved.
- Scenario: WHEN a console write loses a deadlock to a re-match THEN it is retried once with the same nonce and lands once.

**Requirement: responses cannot cross claims.**
- Scenario: WHEN a heartbeat started under token T1 returns 409 after a re-claim gave T2 THEN the editor stays writable.
- Scenario: WHEN the editor re-claims THEN labels are refetched before writes are enabled.

**Requirement: the change is visible outside the editor.**
- Scenario: WHEN a re-match grounds a voice to Carla THEN Home lists "Carla Audit6 recognised in design-meeting-part1.wav" once, however many ticks run, and not at all with activity disabled.
- Scenario: WHEN "Why no match?" is opened after a re-match THEN it gives the time of the latest check, and not a failed attempt's time.

**Requirement: single-operator Runs show no claim pill.**

## Spec deltas

None (no living spec declared). Contract changes, recorded for the CHANGELOG and `docs/architecture.md`: `rematchSeq` and `matchedRosterAt` in the labels, editor and heartbeat payloads; `rematch_seen` required on speaker writes; 409 conflict kinds `rematched`, `reload` and `busy`; activity kind `speaker_recognised`; CLI `voxint speakers propagate --once`.

## Affected files

- `alembic/versions/0078_run_rematch_seq.py`; `src/voxint/db/models.py` (`PipelineRun.rematch_seq`, `ActivityKind`).
- `src/voxint/speakers/propagation.py`, `src/voxint/worker/tasks.py`, `src/voxint/cli.py`, `src/voxint/activity*`.
- `src/voxint/adjudication/slots.py`; `src/voxint/api/routers/editor.py`, `adjudication_api.py` (marker, `_check_rematch_seen`, busy handling); `src/voxint/api/home_query.py`, `templates/home/home.html`, `templates/legacy_runs/_run_row.html`.
- `frontend/src/components/MediaEditor.tsx`, `SpeakerRail.tsx`, `frontend/src/lib/rematch-notice.ts`, `speaker-bands.ts`, `naming.ts` (confirm sequence), the activity poller; tests beside each.
- `tests/contracts/test_speaker_write_routes.py`; `docs/architecture.md`, `docs/operations.md` (the CLI); `CHANGELOG.md`.

## Vertical slices

1. **Counter, payloads and editor handling, claimed runs still skipped.** Migration, counter bump, fresh locked reads, bracketed snapshots, `rematchSeq` everywhere, route markers and the contract test, the mandatory precondition with `reload` and `rematched`, busy handling, and all of step 6 and 7. Safe alone: the counter moves only for unclaimed runs, so an open editor sees no change yet, but every client already handles one.
2. **Enable claimed re-matching.** The `multi_user` skip rule, activity kind and Home source, the CLI trigger, the undo-route audit. Browser lane: two recordings, name in B, `voxint speakers propagate --once`, A updates with the notice; a stale click refused; a pre-upgrade request refused with `reload`.
3. **Copy.** Last-checked time, Runs pill.

## Testing strategy

- Unit: notice builder (none, grounded, suggestion, several labels); generation and token binding; confirm invalidation.
- Integration on the test DB (:55432; set `DATABASE_URL`, never the live default): claimed run selected only with multi-user off; a session that preloaded the run, blocked behind a re-match, sees the new sequence after `populate_existing`; heartbeat `RETURNING`; a commit between two snapshot queries triggers the bracket retry; a writer already waiting when propagation commits is refused as `rematched`; both lock-order victims (re-match returns `retry`; console write returns `busy` and the retry lands once); a claim acquired between selection and locking in multi-user mode is skipped; long label occurrence key; repeat ticks write one activity row; Home renders it.
- Migration: 0077 → 0078 on populated tables, a recognition row written, downgrade.
- Contract: every claim-gated route classified; `ActivityKind` matches the CHECK.
- Browser lane (`voxint-e2e-review`), driven by the CLI trigger, plus vitest for delayed GET, intervening write, then confirmation.
- No numerics change: matching code and gates are untouched.

## Risks and open questions

- **Migration number.** The voice-cuts plan names 0078 for its slice 3. This plan lands first and takes 0078; the placeholder plan takes 0079 and 0080; voice cuts renumbers.
- **Contention.** An open editor shares its run row with the tick. A console write can wait for one re-match, bounded by its work, not by `BATCH_SECONDS`. Measured for slice 2 on the test database (fsync off, so a real disk adds commit time): a four-speaker run against a 30-person roster holds the run lock for a median 153 ms (max 199 ms) at 150 turns a voice, and 441 ms (max 472 ms) at 750 turns a voice. A console write queued behind it waited 143 ms and 436 ms. Re-measured after the recognition event (a second `label_states` under the lock): 167 ms and 468 ms median with activity on, against 150 ms and 567 ms with it off in the same run, so the difference is within run-to-run noise. Under about 0.6 s even for a long recording, so no change.
- **Verify as a speaker write** means a verify right after a re-match is refused once. Accepted: the line's speaker may have changed under the operator.
- **Open question for Ben: multi-user refinement.** The skip covers the operator's own claimed recordings too. Refining it would need the tick to know whose change it carries.

## Review notes

Plan consult (High), 2 of 2 per seat: codex (gpt-6.2-sol) and glm (z-ai/glm-5.3). GLM's point 3 (Plan B not attached) is void: that plan had its own consult.

| Point | Raised by | Resolution |
|---|---|---|
| Release order: counter and editor before claimed re-matching; mandatory `rematch_seen`; reload 409 for old tabs | codex 1, glm 2 | Adopted: slice 1 / slice 2 split, step 5. |
| Multi-user skip and its scenario | glm 1 | Adopted: step 10, scenario; skip covers every live claim, with the refinement left open. |
| Lock freshness: `populate_existing`, `UPDATE … RETURNING`, bracketed snapshots | codex 2, codex 3 | Adopted: step 2. Bracket applies to unlocked reads only, since the counter cannot move under the row lock. |
| Token and generation binding, refresh before re-claimed writes, keep undo and drafts, sequence bound to preview and confirm, diff on every adoption | codex 3, codex 2 (placeholder consult) | Adopted: step 6. |
| Write responses adopt the sequence; self-inflicted 409 pinned; undo exemption checked | glm 4 | Adopted: step 6, scenario, undo audit in slice 2. |
| Route marker plus contract test; verify reconsidered | glm 5 | Adopted: step 4; verify is now a speaker write. |
| Thread `multi_user` through selection | codex 4 | Adopted: step 10. |
| Deadlocks: lock order, retry or explicit response | codex 4 | Adopted: lock order section, `busy` plus one nonce retry. |
| Home reads `activity_events`; bounded key; activity setting | codex 6, codex 7 (placeholder consult) | Adopted: step 8. |
| Migration round trip and downgrade cleanup | codex 6 | Adopted: step 9, testing. |
| `matched_roster_at` stamping rule | glm 6 | Adopted: verified in code; failed stamps excluded. |
| Deterministic e2e tick | glm 6 | Adopted: step 12. |
| CHECK `NOT VALID` + `VALIDATE` | glm 6 | Superseded in the slice 1 review: one transaction gains no lock benefit, so step 9 is a plain replace with the short lock documented. |
| `matched_roster_at` as the token | glm 7 | Rejected, as GLM concluded: spurious refetches and 409s. |
| Findings 3, 5, 9, 10 notes in this consult | codex 5, codex 7 | Carried to the placeholder plan. |

## Completion notes

- **Slice 1** shipped in #939: the `rematch_seq` counter (migration 0078), fresh locked reads and bracketed snapshots, `rematchSeq` and `matchedRosterAt` in every payload, the route markers and their contract test, the `reload`, `rematched` and `busy` conflicts, and the editor's refetch and notice.
- **Slice 2** shipped in #941: claimed runs re-matched with multi-user off, the `speaker_recognised` activity kind and its Home source, `voxint speakers propagate --once`, and the undo-route audit.
- **Slice 3** shipped on branch `fix/claimed-rematch-3` (PR number assigned when it opens). Slices 1 and 2 already carried `matchedRosterAt` to the editor (null for a failed check) but showed it nowhere. Slice 3 adds the copy. "Why no match?" now opens with "When Voxint last checked (10:07)," (the date too, "31 Dec, 10:07", for an earlier day, and the year for an earlier year) on an unresolved or auto-saved voice. A voice with an operator ruling is not re-derived by a re-match (`propagation.py`, `open_labels`), so it keeps "When this recording was processed,". The Runs claim pill renders only with `voxint_multi_user` on (`_run_row.html`, `show_claim`), on all three row paths (list, Failed-tab singleton, live-rows poll). After the Medium review, `matched_roster_at` means the last successful check: a failed attempt keeps it, the tutorial's stamp clears it, and `RematchState` sends it whatever the fingerprint. `stale_run_ids` sorts a run whose last attempt failed after every other stale run (delta review), so runs that always fail cannot take the batch from healthy ones; a failed run still waits for the next roster change.
- **Follow-ups.**
  - A run whose re-match failed under 0.56 carries that failure's time in `matched_roster_at`, and its cards name that time as "last checked". It keeps that time until a check of it succeeds, so a run whose check keeps failing keeps it for good. A data migration nulling `matched_roster_at` where the fingerprint starts with `failed:` would end this; not done (coordinator ruling), as such runs are rare.
  - A voice ruled on after a check keeps the processing wording, though its stored reasons come from that check. The reverse also holds: a ruling made before a check and undone after it leaves an unresolved voice whose reasons predate the check, yet the card says "last checked" until the next tick re-checks it. The payload does not say per voice when its reasons were written.
  - An editor left open past midnight shows yesterday's check as "10:07" without a date until the card re-renders (accepted).
  - `?review=claimed` still lists claimed runs with multi-user off, where rows carry no pill. Whether the filter should exist then is open.
  - The multi-user refinement (skip only other operators' claims) stays open for Ben.
