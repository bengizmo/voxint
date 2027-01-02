# Plan: the placeholder-voice lifecycle (#935 findings 3, 5, 9 and 10)

**Status:** in-progress
**Tier:** High. It deletes name history through an append-only trigger, adds two migrations with a backfill, and changes the label payload and naming API.
**Base:** `main` at b0567c34. Order: after the claimed-recording re-match plan (which takes migration 0078), before the harness day.

## Goal

A voice Voxint saved by itself ("Voice N") is not yet a person. Naming it the first time is naming, not renaming. That naming can be undone for its whole window, reload or not. A named voice that no recording uses can be deleted with its name events, and so can a merge family none of whose members is used. One voice carries one number wherever it appears, and Home's activity keeps the name shown at the time.

## Assumptions and constraints

- Ben's decisions (direction check 2026-12-31, and the merge ruling relayed with the consult): placeholder is not a person; first naming is not a rename; an unused named voice can be deleted, its name events removed; a merge target whose merged speakers are also unused counts as unused; undo survives a reload; one numbering system.
- Today "placeholder" is derived at read time from the `Voice N` shape (`voice_names.py:862`), auto-enroll creation (`auto_created_decisions`, `:815`) and no unvoided rename (`renamed_by_person`, `:867`), combined in `unnamed_placeholder_ids` (`:876`) and in SQL in `resolver._unnamed_placeholder` (`src/voxint/adjudication/resolver.py:243-253`, used at `:392` and `:1209`). Other callers: `naming.py:464,469`, `clear_ruling.py:236`, `purge_data.py:327-334`, `speakers_query.py:140,352`, `heard_names_view.py:124`, `voice_suggestions.py:43`, `ingest/service.py:1603`, `exemplar_validity.py:383`.
- `speaker_name_events.placeholder` already marks a first naming (`models.py:3826`, written at `naming.py:952`).
- The event table is append-only by trigger (`alembic/versions/0075_speaker_name_events.py:120-143`). Purge never deletes name events: 0076 left that guard alone (`0076_purge_delete_scope.py:30`), and purge archives orphaned placeholders rather than deleting them (`media/purge_data.py:337-350`, `:411`).
- The source of a placeholder is not stored on the speaker. It is derived from the auto-enroll ruling and `auto_enroll_evidence`, both of which cascade away when the recording is purged (`models.py:3756-3816`). So provenance must be captured before it is lost.
- The undo of a decision-linked naming revokes that recording's ASSIGN, so it needs that run's lock (`naming.py:1428-1429`).
- Numerics untouched.

## Proposed approach

1. **State and provenance at the cause (migration 0079).** `speakers` gains `is_placeholder BOOLEAN NOT NULL DEFAULT false`, `source_media_id UUID NULL REFERENCES media_items ON DELETE SET NULL` and `source_label TEXT NULL`. Backfill, in one transaction under `LOCK TABLE speakers IN SHARE ROW EXCLUSIVE MODE`:
   - `is_placeholder` is true when auto-enroll created the speaker, its name has the `Voice N` shape, and either no unvoided rename exists or its current name equals its original placeholder name (the earliest event's `old_name`). The second arm covers the audit's speaker renamed back to "Voice 1".
   - `source_media_id` and `source_label` come from the creating auto-enroll ruling's run and label, where it still exists.
   - The upgrade note in `docs/operations.md` says to stop api, worker and beat before `alembic upgrade`; the table lock is the backstop.
2. **Writers and readers.** Auto-enroll's create sets all three columns (`auto_enroll.py:784-790`). `name_label`'s placeholder branch and the inline merge rename (#856, `roster.py`) clear `is_placeholder`; `undo_naming` of an event with `placeholder=true` sets it again. Every caller listed above reads the column; `resolver._unnamed_placeholder` becomes `Speaker.is_placeholder`; `renamed_by_person` is removed.
3. **Reserved name shape.** One helper `refuse_reserved_name(name)` refuses `^Voice \d+$` from a person: "Names like "Voice 3" are kept for voices Voxint saved by itself." It is called at every human entry point: `_label_plan` and `_person_plan` (`naming.py:754`, `:837`), `enroll_new_speaker` (`enrollment.py:58`), `roster.create_speaker` (`roster.py:116`), the CLI's naming and create commands. System callers (auto-enroll, tutorial seed) do not call it. Existing hand-made "Voice 40" speakers keep their names.
4. **First naming reads as naming.** `NamingPlan.action` stays `"rename"` internally, so the merge and rename branches (`naming.py:1434` and others) are unchanged. The JSON serializer maps a plan or undo with `placeholder=true` to `action: "name"`. Toast, confirm and notices say "Named Voice 2: Anna Audit6" (`frontend/src/lib/naming.ts:203,210`; `routers/speakers.py:1429-1434`). The confirm opens only when another recording uses the voice (audit 13).
5. **Undo that survives a reload.**
   - `undo_eligibility(session, event, run_id)` in `naming.py` returns eligible or a reason. It covers any voiding, expiry, a later rename of the speaker, live merge children, a revoked or superseded ASSIGN, a deleted run and an inactive speaker. `undo_naming` calls it for its prechecks, so card and server share one rule.
   - `live_name_undos(session, run_id)` lists, per label, the newest eligible rename event of this run and label.
   - Both label-shape builders (`src/voxint/api/routers/editor.py:300-343`, `adjudication_api.py:466-515`) add `nameUndo {eventId, expiresAt, oldName, shownName, placeholder}`.
   - The card (`SpeakerRail.tsx`, near `:1022`) shows "Undo naming, until 10:07" when `placeholder` is true, and "Undo rename" otherwise (a person renamed within the window). It calls `POST /review/{run}/undo/name` (`adjudication_api.py:2066`). An undo refused on expiry or drift returns 409 with the reason; the card drops the undo and the labels are refetched. The toast stays as the fast path.
   - In the Change menu, "Clear my ruling" for a first-naming ruling (`clear_ruling.py:199-200`) becomes "Undo naming" within the window; after it, the refusal points at the Speakers page.
   - On the Speakers page (`routers/speakers.py:1418-1427`), a decision-linked event links "Undo it in design-meeting-part1.wav" to that recording. If another operator holds that recording's claim, the card there shows the claim message.
   - This slice also ships step 3, so no deploy has the reserved-name refusal without the persistent undo.
6. **Delete an unused voice or merge family (migration 0080, with this slice only).**
   - The family is the target plus every speaker whose `merged_into_id` chain reaches it (recursive CTE).
   - `delete_speaker` (`deletion.py:277-300`) opens with `SELECT … FOR UPDATE` on every family member in id order, in one statement, then re-reads the family. If membership changed, it refuses with "This speaker changed while you were deleting it."
   - `_blockers` (`deletion.py:150-227`) runs for every member. The merge relation and name events no longer block; every other blocker stays, revoked rulings and match rows included, since those ledgers must keep their rows.
   - In one transaction it deletes, in order: each member's `_DELETES` dependents (`:256-271`), then `speaker_name_events` of all members in one statement (renames and undos together, so the `voids_event_id` self-reference is checked at statement end), then speakers deepest alias first, then the target.
   - `speaker_deletion` returns the family, with names, name-change and sample counts. The confirm lists them: "Deletes Anna Audit6, with Dana Audit6 merged into her, 3 name changes and 2 voice samples."
   - A concurrent naming waits on the speaker lock, then finds the speaker gone; the naming path returns "This speaker was deleted" rather than a 500.
7. **The DELETE guard.** 0080 splits the 0075 trigger as 0076 did:
   - The UPDATE rule is unchanged, with its users-FK exception.
   - A new `speaker_name_events_delete_guard_trigger` runs BEFORE DELETE `WHEN (NOT voxint_speaker_delete_permits(OLD.speaker_id))`. The function is true only when the transaction-local `voxint.delete_speaker_ids` lists the speaker and no `adjudication_decisions` row names it.
   - A `CONSTRAINT TRIGGER … DEFERRABLE INITIALLY DEFERRED` AFTER DELETE raises at commit if the event's speaker row still exists, so a partial history delete cannot commit.
   - `delete_speaker` sets the list with `set_config(..., true)` and clears it before returning, as purge does (`purge_data.py:407,480`).
   - The guard does not honour 0076's purge setting, for the reason in the review notes. Purge is tested with the guard installed.
   - Update the `deletion.py` docstring and the `_SPEAKER_REFERENCES` note (`purge_data.py:170-187`).
8. **One numbering system (option B, Ben confirmed 2027-01-01).** The recording's own number is the only "Voice N" a person sees.
   - In a recording, an unnamed voice shows its label's number, whether it was saved or not (`voice_names.py:402-450`). A voice matched to a placeholder saved elsewhere also shows its own number. Its card reads "Same voice as Voice 1 in e-5min.wav", replacing "Matched to Voice 1" and "Saved as Voice 5" (`SpeakerRail.tsx:1022`, `VoiceNames.saved_as`, `voice_names.py:195`).
   - Outside a recording (Speakers list and page, merge lists, Explore and Quotes `savedAs`, Home, the CLI list, the naming confirm), a placeholder reads "Unnamed voice (Voice 2 in design-meeting-part1.wav)". One helper, `placeholder_title(speaker)`, builds it from the stored provenance. It reads plain "Unnamed voice" when the source is null or the recording is trashed or purged.
   - The stored "Voice 5" stays as the unique key and counter (`auto_enroll.py:115-145`) and is never shown.
9. **Activity keeps the old name (finding 10).** `home_query._speaker_rows` (`src/voxint/api/home_query.py:166-189`) titles a speaker by its name at creation: an auto-saved speaker by `placeholder_title`, anyone else by the earliest name event's `old_name`, or the current name when there is no event. It adds "now Anna Audit6" when the speaker has been named since. The link still goes to the current speaker. This ships with step 8, so Home and the numbering change agree.

### Alternatives rejected

- Keep the derived predicate and let a rename back to `Voice N` void the earlier event (audit 3): another special case on a rule that already disagrees with itself.
- Append a "rename to placeholder" event (GLM, placeholder consult): history then says a person chose a placeholder name; the stored flag plus undo is simpler.
- Numbering option A, the speakers-list number everywhere: a new three-person recording would read "Voice 37, Voice 38, Voice 12", and unsaved voices would still need local numbers that collide. #880 moved away from this.
- Tombstone name events instead of deleting them (GLM; codex for surviving audit rows): Ben chose removal. Only unused speakers are deleted, so no surviving row needs the identity; `activity_events` titles are frozen text with no speaker FK.
- Undo decision-linked names directly from the Speakers page: writes another recording's ledger without its claim.
- A new `name` event kind: a CHECK change for what `placeholder` records; the serializer does the mapping.

## Decisions recorded (Ben, 2027-01-01)

- Numbering is recording-local (option B). Outside its recording, a voice reads "Unnamed voice (Voice 2 in X.wav)". Slice 3.
- Any unused named speaker can be deleted, merge families included. Slice 4.
- Deleting an unused voice removes its name events. Slice 4.

## Acceptance criteria

**Requirement: first naming is naming.**
- Scenario: WHEN the operator names an auto-saved Voice 2 "Anna" THEN the copy says "Named", `is_placeholder` is false, and the speaker lists under named speakers.
- Scenario: WHEN a person names, renames, enrolls or creates a speaker as "Voice 1" THEN it is refused with the reserved-name copy, from the console and from the CLI.

**Requirement: undo survives a reload.**
- Scenario: WHEN the operator names a voice and reloads within the window THEN the card shows "Undo naming, until <time>"; using it restores the placeholder and its `is_placeholder`, and revokes the ASSIGN.
- Scenario: WHEN the voice was named and then renamed within the window THEN the card offers "Undo rename", which restores the first name.
- Scenario: WHEN the window expires while the card is open THEN the click is refused with the reason and the undo disappears.
- Scenario: WHEN the speaker was renamed on the Speakers page after the naming THEN the card offers no undo, matching the server.
- Scenario: WHEN the Speakers page shows a naming made from a recording THEN it links to that recording's undo.

**Requirement: unused voices and families can be deleted.**
- Scenario: WHEN a named speaker is unused THEN Delete is enabled, the confirm counts its name changes, and its events are gone afterwards.
- Scenario: WHEN a merge target and every speaker merged into it, at any depth, are unused THEN Delete lists the family and removes all of it in one transaction.
- Scenario: WHEN any family member has a recording, ruling, sample, match row or research finding THEN Delete stays disabled and names the member and the reason.
- Scenario: WHEN a merge or naming races the delete THEN one waits on the family lock and the other refuses cleanly.
- Scenario: WHEN any other path deletes a `speaker_name_events` row, or a transaction deletes events but not their speaker THEN the trigger or the deferred check refuses it.
- Scenario: WHEN a recording is emptied from the trash with the guard installed THEN the purge succeeds, including for a placeholder with a rename and undo pair.

**Requirement: one numbering system.**
- Scenario: WHEN a recording shows a voice saved from it THEN card, transcript, toast and confirm use the same "Voice N".
- Scenario: WHEN `three-voices.wav` matches a placeholder saved from `e-5min.wav` THEN the card reads "Same voice as Voice 1 in e-5min.wav".
- Scenario: WHEN a placeholder's source recording was purged THEN it reads "Unnamed voice".

**Requirement: activity keeps the old name.**
- Scenario: WHEN Voice 5 was saved from part 1 and later named Anna THEN Home reads "Voice saved automatically: Voice 2 in design-meeting-part1.wav, now Anna Audit6".
- Scenario: WHEN a speaker added by hand was renamed twice before this migration THEN Home shows the name it was added with.

## Spec deltas

None (no living spec declared). Contract changes, recorded for the CHANGELOG and `docs/architecture.md`:
- API: the reserved-name refusal on naming, rename, enroll and create; `action: "name"` in plan and undo JSON; `nameUndo` in label states; family scope in the delete preview; "Same voice as …" replacing `savedAsName` in the card shape.
- Schema: the `speakers.is_placeholder`, `source_media_id` and `source_label` columns; the `speaker_name_events` delete guard.
- CLI: the reserved-name refusal.

## Affected files

- `alembic/versions/0079_placeholder_state.py`, `0080_name_event_delete_guard.py`; `src/voxint/db/models.py`.
- `src/voxint/speakers/auto_enroll.py`, `deletion.py`, `roster.py`, `exemplar_validity.py`; `src/voxint/media/purge_data.py`; `src/voxint/ingest/service.py`.
- `src/voxint/adjudication/naming.py`, `voice_names.py`, `resolver.py`, `clear_ruling.py`, `enrollment.py`.
- `src/voxint/api/routers/adjudication_api.py`, `editor.py`, `speakers.py`, `quotes.py`; `speakers_query.py`, `heard_names_view.py`, `voice_suggestions.py`, `home_query.py`, `explore_query.py`; templates `speakers/overview_roster.html`, `speakers/profile.html`, `home/home.html`.
- `frontend/src/lib/naming.ts`, `components/SpeakerRail.tsx`, `UndoToast.tsx`, `MediaEditor.tsx`, `ExploreIsland.tsx`, `QuoteBoardIsland.tsx`, with tests.
- `src/voxint/cli.py`; `docs/operations.md` (upgrade note), `docs/architecture.md`; `CHANGELOG.md`.

## Vertical slices

1. **State and provenance.** 0079, the backfill, writers, every reader switched, `renamed_by_person` removed. No behaviour change visible beyond the audit's Voice 1 case returning to "waiting for a name".
2. **Naming is naming, and undo survives a reload.** Reserved shape at every entry point, serializer mapping, copy, `undo_eligibility`, `live_name_undos`, card and Change-menu undo, Speakers-page link, confirm only with other recordings. Browser lane.
3. **One numbering system and Home.** `placeholder_title`, every display site, card copy, `_speaker_rows`. Browser lane.
4. **Delete with name events and merge families.** 0080, family locking and deletion, confirm scope, purge regression test.

## Testing strategy

- Unit: `placeholder_title` (source live, trashed, purged, null); `undo_eligibility` for each reason; `refuse_reserved_name`; naming copy in `naming.test.ts`.
- Migration, on the test DB (:55432, `DATABASE_URL` set, never the live default): upgrade from 0077 through 0080 with seeded history, including the audit's restored Voice 1 (must backfill true), a placeholder whose source was purged (null provenance), and a speaker renamed twice; downgrade.
- Integration: the guard refuses without the setting, for an unlisted speaker and when a ruling names the speaker; the deferred check refuses a partial delete; rollback leaves everything; pooled-connection reuse after a delete sees no setting; three-level family with one credited leaf refuses; a recording credited only to an alias refuses; concurrent merge and naming against a family delete; purge with the guard installed.
- Contract: every speaker creation by auto-enroll sets provenance and `is_placeholder`; every placeholder rename and undo writes the flag; every human entry point calls `refuse_reserved_name`; the trigger and its WHEN clause exist.
- Browser lane (`voxint-e2e-review`, `--fixture voices`): name, reload, undo from the card; expiry while open; cross-recording card copy; family delete confirm.
- The rename-undo, merge-undo (#856) and clear-ruling suites stay green with no assertion weakened.

## Risks and open questions

- **Numbering: decided.** Ben chose option B, recording-local numbers (2027-01-01). Outside its recording a placeholder reads "Unnamed voice (Voice 2 in X.wav)"; that copy is slice 3.
- **History deletion is irreversible.** The guard is scoped to one transaction and a listed family, refuses when a ruling names a member, and the deferred check stops partial deletes. High review on 0080 and `deletion.py` together.
- **Slice 3 is wide.** If it grows past one reviewable diff, split the Speakers-side copy from the recording-side copy.
- **Backfill under a live server.** Mitigated by the upgrade note and the table lock; the migration fails rather than waits forever if the lock is not granted within `lock_timeout`.

## Implementation notes

- Shipped: slices 1 and 2 in #943, slice 3 in #947. Slice 4: branch `feat/placeholder-delete-family` (2027-01-02).
- Slice 4: 0080 as planned (guard, deferred "speaker gone" check, purge setting ignored). The delete waits only for the root, then takes the aliases `NOWAIT`: plain id order deadlocked with a merge's alias rewrite, and root-first alone still deadlocked with a replayed merge, a rename to an alias's name and a matcher's stale snapshot (High review, two rounds, reproduced). A busy alias refuses with "try again". The profile form posts a fingerprint of what its confirm showed (`scope`: ids, names and name-change counts); the delete refuses when it differs, and a missing scope means the speaker alone with no history. A chain deeper than 64 is refused, not truncated. Alias blockers name the alias ("Dana (merged into this speaker) is named in 1 recording."). The confirm says "Permanently delete Anna, together with Dana (merged into Anna)? This also deletes their 3 name changes and 2 voice samples." rather than the plan's "merged into her", since Voxint does not know anyone's pronouns.
- Slice 1: the inline merge rename (#856) lives in `adjudication/merge.py` and goes through `name_label`, so the one writer in `naming._write_rename` covers it, as it covers the Speakers-page rename. `roster.py` writes no flag.
- Slice 1: a placeholder whose source recording was purged before 0079 cannot be proven auto-created (its creating ruling cascaded away), so it backfills false with null provenance, as the read-time rule already read it. Placeholders saved after 0079 keep their flag and source through a purge.
- Slice 1: rulings-level provenance readers (`auto_created_decisions` in `resolver`, `voice_suggestions`, `home_query`) still identify the creating ruling; slice 3 decides whether they move to `source_media_id`.
- Slice 2: the reserved shape is enforced in `roster.new_person_name` (used by `create_speaker`, `enroll_new_speaker`, naming's `_normalize` and the merge preview's new name); `rename_speaker` keeps the plain normalizer because an undo restores a stored "Voice N". `naming.refuse_reserved_name` is the same check for callers holding a normalized name. A contract test pins the routing.
- Slice 2: `NamingPlan.action` stays `"rename"` internally; `shown_action` maps a placeholder plan to `"name"` in `to_json` and in the name-undo payload only.
- Slice 2: the confirm is skipped client-side when no other recording uses the voice (`asksFirst`); the server still requires the fingerprint. A skipped confirm still fixes the intent: a fresh plan with another action, identity or old name is refused, not sent. Every card variant (needs you, to name, too short, matched, settled) shows the undo; a refused undo re-reads the labels with `keepUndo`. The Change menu keeps Clear, disabled, with the server's reason pointing at **Undo naming**. Deadlines show in UTC on the card and the Speakers page.
- Slice 2 (review): the Speakers page finds the newest eligible recording naming on an ordinary load and links to `/media/{id}/editor?run={run}` unless the recording is trashed or purged; its own Undo is gated on `undo_eligibility(session, event, None)`. Naming an unused saved voice there applies the plan directly under its fingerprint. The 0079 `proven` tie-break also requires that no later pass ruled the label again; the operations repair reuses the backfill's grouped selection.
- Slice 2: the Speakers-page "Undo it in" link goes to the recording's editor (`/media/{id}/editor`), where the card offers the undo.
- Slice 3 (recording side and Home): `adjudication/placeholder_title.py` reads the stored source (`placeholder_sources`, one query); a missing label counts as an unknown source. Label payloads carry `unnamedSaved` and `savedFrom` instead of `savedAsName`; `NamingPlan.saved_from`; `LineName.saved_from` and `speaker_saved_from` replace the saved-as fields. The picker row keeps the stored name as a search-only alias (`speakerSearchName`), never shown, and two rows that answer to one typed name make Enter ask. `voice_suggestions` and Home read `source_media_id`; `resolver` keeps its ruling-level proof, since it asks whether one ruling created the voice. Left for the Speakers side: Speakers list and page, merge lists of roster speakers, the `voxint speakers` CLI (its voice lookup still answers to the stored name), other recordings' rows in the pickers, and the CSV `speaker_list_name`.
- Slice 3 review (2027-01-01): inside a recording (the rail, the picker, the naming confirm, Explore and the quote board, which show a line or voice in its recording) a voice reads by that recording's number plus "same voice as X" when it was saved from another shown recording. "Unnamed voice (Voice 2 in X.wav)" is for places with no recording of their own; Home reads "Voice 2 in X.wav", and "Unnamed voice" when the source is in the trash, deleted, or unknown (the backfill left it empty; the creating ruling still proves it was auto-saved). The naming confirm counts recordings in the trash (by recording, not run) without naming or linking them, and a name clash in one is refused without naming it. A suggested unnamed voice reads by the number the current run shows it by when saved from here (never its stored label, which a reprocessed run can give to someone else), else "an unnamed voice"; a source with no stored label is unknown. Deferred to the Speakers side: the `voxint speakers name` CLI still prints the stored name in its confirm prompt and outcome (`NamingPlan.old_name`, `naming.py` confirm and outcome text, `cli.py` naming output).

## Review notes

Plan consult (High): codex (gpt-6.2-sol) and glm (z-ai/glm-5.3), 2 of 2. The claims consult's codex points 5 and 7 are folded in here.

| Point | Raised by | Resolution |
|---|---|---|
| Merge closure: unused across the family, stable lock order, recheck, delete dependents and aliases before the target, full scope in the confirm | codex 4, glm 1, claims codex 5 | Adopted: step 6, scenarios. |
| Guard installed with the deletion slice; deferred "speaker gone at commit" check | codex 5 | Adopted: 0080 in slice 4, step 7. |
| Guard must honour 0076's purge setting | glm 2 | Rejected, with the test adopted. Purge never deletes name events (0076 kept the guard; orphaned placeholders are archived, `purge_data.py:337-350`). Honouring the setting would let a purge delete a surviving speaker's history. The test that purge still works, including a placeholder with a rename and undo pair, is in slice 4. |
| Reserved shape moved into the persistent-undo slice | glm 3 | Adopted: slice 2. |
| `FOR UPDATE` on the speaker at the top of the delete path | glm 4 | Adopted, widened to the whole family in id order (step 6). |
| Provenance not stored: add `source_media_id`, `source_label`, backfilled, "Unnamed voice" after purge | glm 5, codex 7 | Adopted, verified: evidence cascades on purge. Step 1, step 8. |
| `live_name_undos`: any voiding, copy keyed on the placeholder flag, graceful expiry, eligibility shared with the server | glm 6, codex 6 | Adopted: step 5, `undo_eligibility`. |
| Map `name` only at serialization | codex 6 | Adopted: step 4. |
| Reserve the shape at every human entry point, enrollment included | codex 6 | Adopted: step 3. |
| Backfill with the server stopped; `resolver._unnamed_placeholder` import; restored Voice 1 case | codex 5, glm 7 | Adopted: step 1 (upgrade note, table lock, second backfill arm), step 2 (resolver), migration test. GLM's "drift" line removed. |
| Spec deltas: record the contract changes | glm 8 | Adopted: Spec deltas section. |
| Old activity rows: name at event time | glm 8, codex 7 | Adopted: step 9, scenario. |
| Speakers-page undo link when another operator holds the claim | glm 8 | Adopted: step 5. |
| Home must ship with the numbering change | codex 7 | Adopted: slice 3. |
| Credit versus references in `_blockers` | claims codex 5 | Partly adopted: merge relation and name events no longer block. Revoked rulings and match rows still block, because their ledgers must keep their rows. |
| Tombstone instead of erasing history | glm (claims 3), claims codex 5 | Rejected: Ben chose removal, and only unused families are deleted. |
| Single-statement `voids_event_id` delete | glm 8 | Confirmed; no change. |
