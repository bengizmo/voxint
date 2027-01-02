# Automatic per-speaker lines for meeting transcripts (#935 finding 4)

Status: in-progress

## Goal
On real meetings, the batched Whisper decode emits segments of up to 30 s. The editor shows one segment per line, so a 3-minute, four-person AMI excerpt became 7 lines of about 28 s. Each line holds 3 to 5 speakers, and a quiet voice owns 0 lines (#935 finding 4). Downloads already cut at voice changes; the review console doesn't. Ben decided (2026-12-31):
- **option B**: the pipeline writes system cuts at voice changes, reusing the existing word-boundary split machinery (`SegmentSplitBoundary`);
- **per-piece text editing**: each piece has its own edit box, and a correction covers that piece's words.

Done means:
- a new meeting run opens with one-speaker lines wherever the evidence is clear;
- every consumer (editor, rail, speaker pages, Explore, downloads, search) agrees on who said each piece;
- every piece stays editable;
- the raw ASR evidence is untouched.

## Assumptions & constraints
- **Numerics doctrine.** `transcript_segments` rows (`raw_text`, `words`, times, `diarization_label`) are never rewritten. Cuts and piece corrections live beside them. Whisper and pyannote pins don't move. Parity tests are untouched by construction.
- **Splittability.** With default settings (LLM clean-up off, the generic pack with no corrections), long segments are splittable. Live DB: 29 of 29 segments of 10 s or more. Segments that an opt-in pack or LLM rewrote stay whole, with today's voice note.
- **Cut positions.** `turns.py` `_segment_runs` gives them. The cut index is `pieces[0].anchors[0].token_start` for each identity run after the first, always a legal `word_index` because units glue unspaced tokens. Doubt (`TurnPiece.doubt`) never changes identity, so the cut rule must read it.
- **When inputs are final.** At finalize (`pipeline/stages/finalize.py`, currently a no-op), words, turns, labels, enhanced text and grounded matches are final. Auto-enroll runs after COMPLETED, in its own transaction (`worker/tasks.py:340`), and changes identity keys from label to speaker without changing who spoke each word. Cuts are computed on finalize-time identities, which are diarization labels except where grounded matching joined two labels to one person.
- **Single operator; two tabs are possible.** A pipeline stage holds no review claim, and `verify_claim` requires COMPLETED. The finalize transaction is the one that commits COMPLETED (`engine.py:432-493`), so no editor can hold the run while cuts are written.
- **Invalidators.** Any of these would invalidate the plan:
  - slice 0 measurement shows the cut rule puts more words under the wrong displayed speaker than today's parent lines;
  - per-piece corrections can't be made consistent with captions, word marks and search without a second text model.

## Proposed approach
Six parts, landed in an order that never ships an uneditable cut line or a lossy join.

1. **Piece attribution first (slice 1).**
   - `attribution.py` `walk_attributions` gives an unruled piece the label holding the most time across its own words instead of the parent's label. This is a new rule: `_ordinary_piece` in downloads only handles a piece whose words are all one foreign voice. It is implemented once in `adjudication/piece_voice.py`.
   - The vote is over canonical identities (two labels resolved to one person count as one). Only turn-supported words vote, weighted by intersected time. Ties go to the lowest turn index, as the unit rule does. A piece with no supported word keeps the parent's label. A mixed piece (where doubt blocked a cut) keeps its voice note.
   - Precedence becomes: range ruling > segment ruling > piece label > parent label. A segment ruling made before an operator split still covers every piece: it is the operator's explicit word on the whole line. This is documented and tested. System cuts are written before any ruling can exist.
   - **Existing data.** Today's operator splits change attribution immediately, to agree with their downloads, and the CHANGELOG says so. Aggregates are computed at read time. Stored paragraph embeddings for runs with active cuts are rebuilt by the plain `voxint embed backfill`, whose content hash includes each paragraph's speaker, so no new flag is needed. This slice stands even if the slice 0 gate fails, since it fixes existing splits.
   - Every reader then agrees: the editor badge and palette (`transcript_view.py` `_island_segment`), the rail's `lineOwners` (`speaker-bands.ts:164`), `attributed_intervals`, `speakers/aggregate.py` and Heard in, `voice_names.py` `line_names` and `explore_query.py`, `voice_sample.py`, `speaker_insights.py`, `segment_embeddings.py` paragraphs, and translated or clean-up downloads (`coarse_turns`).
   - This also fixes today's operator splits, which credit the parent everywhere except plain downloads.
2. **Per-piece corrections (slices 3 and 4).**
   - A new table, `segment_piece_corrections`, holds `transcript_segment_id`, `start_word_index`, `end_word_index`, `pipeline_run_id`, `corrected_text` and `corrected_at`. It is upserted latest-wins like `SegmentReviewState`, with the same length and pair CHECKs.
   - The row's range must equal a currently derived piece. The writer checks this against the active cut set under the claim lock, with an `expected` cut revision (`split_revision`).
   - Effective piece text is the piece correction, else the derived word text. A split parent's effective text is its pieces' effective texts joined. One function serves every reader (`adjudication/transcript.py` and `TranscriptText.CORRECTED`).
   - A new route, `POST /review/{run}/segments/{seg}/pieces/{word_start}/text`, mirrors the line text route: trimming, no-op detection, marks cleared only inside the piece, and the parent's verified mark cleared.
   - The editor gives each piece its own edit box and Save edit; the line route keeps refusing split parents.
   - Captions: a corrected piece loses word timings, so the #901 cutter for edited lines (cut by characters, time shared out by text) applies over the piece's word span, keeping the #872 limits (42 chars, 2 rows, up to about 7 s).
     - Cues are always ordered and never overlap, and a piece's span is clamped to the next piece's start.
     - A piece shorter than the 1 s minimum borrows silence from the gaps on either side, up to the neighbouring cues. Where none is free, it keeps its own span, shorter than 1 s, rather than overlap or merge into another speaker's cue.
   - Word marks: untouched siblings keep their parent token offsets. A piece correction clears the marks inside that piece only. No new mark may be placed on a corrected piece, which matches today's rule for corrected lines.
   - **Read-time rule:** a piece correction applies only when its range exactly equals a currently derived piece. No operation may leave a live correction orphaned. Every writer that changes a parent's cuts either carries the affected corrections with it (join, below) or is refused (an operator cut inside a corrected piece, slice 6; a restart over corrected pieces, slice 5). Rows reference the segment with `ON DELETE CASCADE`, so a restart from transcribe removes them with the segment.
   - **Join with corrected pieces.** A one-boundary join (slice 2) of pieces P and Q writes a new correction for the merged range: P's effective text, a space, then Q's. It stamps P's and Q's rows `superseded_by_join_id`. Superseded rows never apply again, even after a later re-split at the same indices.
   - **`undo_join`** deletes the composed row and clears the stamps, only while the merged piece has no later text write. An edit followed by a revert counts as a write. Otherwise the undo is refused, as today's undo refuses when `corrected_text` exists.
   - **Search.** `segment_review_states` gains `effective_text`, maintained by the one text writer: the parent's text with its piece corrections applied, or NULL when nothing is corrected. The FTS reads `coalesce(effective_text, raw)`, so a phrase across a cut is still found and a replaced word is not. Explore resolves each hit's word offset to the piece that contains it and credits that piece's speaker (slice 1), so an uncorrected quiet-voice piece is attributed right. The partial GIN index on `corrected_text` is replaced by one on `effective_text` (migration 0081, the same `TS_CONFIG`, a DDL literal under contract test).
   - **Embeddings** are built after COMPLETED, so they already see finalize's cuts. A piece edit, a join, an undo or an attribution change re-embeds that run's affected paragraph group, as line edits do today.
3. **System cuts at finalize (slice 5).**
   - A pure function `voice_cut_indices(turns)` in `turns.py` cuts at every change of identity between adjacent word units where both units are turn-supported and neither carries HANDOFF, INFERRED or UNSUPPORTED (an overlap alone does not block; slice 0).
   - There is no minimum length or word count: a one-word reply is a line. It never groups by display name.
   - `finalize` loads `load_turn_inputs`, projects with `text=CORRECTED` (raw at pipeline end), and writes each cut through `record_split` with `operator="system:voice_cuts"` and the key `voice-cut:v1:{run}:{segment}:{word}:c{processing_cycle}`, in the finalize transaction.
   - It applies the route's guards itself: `splittable_words` (no fired pack correction, no material enhancement) and no cut inside a clean-up mark. There are no marks at pipeline end, but the guard is cheap.
   - `record_split` already supports N cuts per parent, so the single-cut rule stays a route rule (slice 6).
   - **Restarts freeze a whole parent.** A restart from diarize_embed, enhance_match or finalize keeps segments and cuts (`ingest/service.py` `_eager_invalidate_downstream`).
     - It tombstones a parent's system cuts only when the parent carries **no** operator work of any kind: no join, no piece or line correction, no segment or range ruling, no operator cut, no verified mark, no clean-up mark and no annotation. This uses the same predicates as the existing editorial-loss warning.
     - A frozen parent keeps its cuts as they are, including joins, so sticky joins survive new cycles.
     - Finalize then cuts only parents with no active cut and no join tombstone.
     - When a restart would make a frozen parent unsplittable (a new enhancement rewrites its text), the warning says so. Confirming composes that parent's piece corrections into a whole-line correction (lossless) before the restart proceeds; nothing is dropped.
     - **Open since slice 3** (High review round 2): slice 3 freezes only parents with an edited piece. The clean-up reset and the Enhance + match stage skip those, but a parent whose pieces are only verified (no edited piece) still gets new clean-up text, so a re-enhance can stop its pieces deriving and hide their marks behind the line's own (unverified) mark. This slice's restart freeze, over any live piece row, must close that.
   - Keys include the cycle (`:c{processing_cycle}`), and a replayed finalize adds nothing. The `voice-cut:`, `split-join:`, `unjoin:` and `undo:` prefixes are reserved: the split route refuses a client nonce that starts with them.
   - **Identity after completion.** Auto-enroll can later link two labels of a line to one person. Their adjacent pieces then show the same speaker. They stay separate, and the operator joins them if they like. Slice 5 measures how often this happens.
   - `_review_work_segment_count` stops counting system cuts on unfrozen parents as review work.
   - A restart from transcribe deletes segments and their cuts by cascade, as today.
4. **One-boundary joins and provenance (slice 2, before any system cut).**
   - `join_split` today retires every cut on the parent and resets every assigned range. With several cuts, that would discard unrelated rulings.
   - Add `join_boundary(parent, word_index)`. It tombstones one cut, resets only ranged assignments that cross the merged range, and composes the two pieces' corrections (above).
   - "Join with the line above" uses it. A whole-parent "Join all parts" keeps today's semantics, with its confirm.
   - `undo_join` restores cuts with their original `operator`, not the undoer's, so a system cut stays a system cut. It restores per boundary.
   - The split-undo toast calls the boundary join for the cut it made.
5. **Operator cuts on cut parents (slice 6).**
   - The route allows a further operator cut, under the claim lock with the expected `split_revision`, when no effective ruling and no correction would be orphaned. That covers live and superseded rows, and every derived child range before and after.
   - Otherwise it refuses: "Clear the changes on this part first."
   - A new cut clears the parent's verified mark, as today.
6. **Old runs (slice 7).** Cutting is automatic for new runs. Older recordings get two paths that share one service function, both cutting only parents with no operator work:
   - `voxint lines cut-voices --run <id> | --untouched`, with a dry run that prints counts;
   - a **Cut by speaker** button in the editor's recording menu. It shows the count first ("Split 7 lines where the speaker changes?") and writes under the claim like any other cut.
7. **Setting (slice 5).** `VOICE_CUTS_ENABLED` (default `true`, documented in `.env.example` and `config.py`, pin-parity tested). When it is off, finalize writes no cuts, and the button and command still work on request.

**Alternatives rejected.**
- **D, a display-only projection with on-demand cuts (codex's preference).** Ben chose B: the reviewer would still walk 30 s lines, and the quiet voice would still own no line.
- **C, re-segmenting into new segment rows.** This breaks evidence-of-record and parity.
- **Composing a whole-line correction on every piece edit,** instead of a piece table. It would make the line route the writer and lose which piece changed. It would also break word marks and captions per piece.
- **Smoothing short islands into neighbours.** This drops the short replies that are the point. It is measured in slice 0 as a variant only.

## Acceptance criteria

### Requirement: Meeting lines follow the speaker
The system SHALL, when a run finishes, cut each splittable line at every clear change of speaker, so each resulting line has one speaker.

#### Scenario: four people in one 28 s segment
- **GIVEN** a finished run whose segment's words are covered by turns of labels A, B, A, C, with no doubt at the changes
- **WHEN** the run completes
- **THEN** the segment shows as 4 lines (A, B, A, C), each with its words, start and end, and `transcript_segments` is byte-identical to before

#### Scenario: a one-word reply keeps its own line
- **GIVEN** a single supported word by B between two A runs
- **WHEN** the run completes
- **THEN** that word is its own line credited to B

#### Scenario: doubtful hand-off is left whole
- **GIVEN** the word at a change carries HANDOFF, INFERRED or UNSUPPORTED doubt
- **WHEN** the run completes
- **THEN** no cut is made at that change, and the line keeps its voice note

#### Scenario: rewritten text stays whole
- **GIVEN** a domain-pack rule fired on the segment, or the LLM clean-up rewrote it
- **WHEN** the run completes
- **THEN** no cut is made on it

#### Scenario: cuts turned off
- **GIVEN** `VOICE_CUTS_ENABLED=false`
- **WHEN** a run completes
- **THEN** no system cut is written, and **Cut by speaker** still cuts that recording on request

#### Scenario: cut an older recording
- **GIVEN** a recording finished before this change, one of whose lines has an operator correction
- **WHEN** the operator clicks **Cut by speaker** and confirms the count
- **THEN** every untouched multi-speaker line is cut, the corrected line is left whole, and the count shown before confirming matches what was cut

#### Scenario: same person, two labels
- **GIVEN** grounded matching resolved labels A and B to one person
- **WHEN** the run completes
- **THEN** no cut is made between A and B

### Requirement: One answer to who said a piece
The system SHALL credit an unruled piece to the voice holding most of its words' time, in the editor, the rail, speaker pages, Explore, voice samples, insights, search paragraphs and every download.

#### Scenario: a quiet voice owns its line
- **GIVEN** a cut line whose second piece belongs to a voice with no other line
- **WHEN** the editor, the rail and the speaker page load
- **THEN** that voice owns 1 line, its badge and colour show on that piece, and its speaker page counts the recording and the piece's time

#### Scenario: rulings still win
- **GIVEN** a range ruling or a segment ruling on a piece
- **WHEN** any consumer reads it
- **THEN** the ruling's speaker is shown, in precedence range > segment > piece label

### Requirement: Every piece is editable
The system SHALL let the operator correct a piece's text, without changing the other pieces or the raw evidence.

#### Scenario: edit one piece
- **WHEN** the operator saves new text on piece 2 of 4
- **THEN** downloads, the reading view, search and Explore show the new text for piece 2 only. Clean-up marks inside piece 2 are cleared, those in other pieces stay, and the line's verified mark is cleared.

#### Scenario: search across and within pieces
- **GIVEN** piece 2's word "colour" corrected from "color", and a phrase that runs from piece 1 into piece 2
- **WHEN** the operator searches Explore
- **THEN** "colour" is found and "color" is not, the phrase is found, and each hit is credited to the speaker of the piece that holds its first word

#### Scenario: subtitles keep their limits
- **GIVEN** a corrected piece with more text than one caption holds
- **WHEN** `.srt`/`.vtt` are downloaded
- **THEN** its captions keep at most 2 rows of 42 characters and at most about 7 s each, ordered and with no overlap with neighbouring cues. A piece under 1 s borrows free silence up to 1 s and otherwise keeps its own span.

#### Scenario: stale piece
- **GIVEN** the cuts changed in another tab after the editor loaded
- **WHEN** the operator saves a piece
- **THEN** the save is refused with a conflict that reloads the line, and nothing is written

#### Scenario: join keeps the words
- **GIVEN** a line with a corrected piece
- **WHEN** the operator joins it, and then undoes the join
- **THEN** the joined line shows the corrected text, and the undo brings back the pieces with their corrections

#### Scenario: join one boundary of several
- **GIVEN** a line cut into A, B, A pieces with a range ruling on the last piece
- **WHEN** the operator joins the first two
- **THEN** one cut is retired, the last piece and its ruling are unchanged, and an undo restores the cut with its original provenance

#### Scenario: an edit after a join blocks its undo
- **GIVEN** a join that composed two corrected pieces
- **WHEN** the operator edits the joined line, then tries to undo the join
- **THEN** the undo is refused with a reason, and the edit stays

### Requirement: Verification counts lines as recorded
The system SHALL keep "N of M lines verified" counted per recorded line, verified only after the operator has walked every piece of it.

#### Scenario: verify a cut line
- **WHEN** the operator walks the pieces of a 4-piece line with Verify
- **THEN** the counter rises by one, on the last piece's Verify

#### Scenario: no verify by skipping ahead
- **GIVEN** the cursor was moved straight to the last piece without walking the earlier ones
- **WHEN** the operator presses Verify
- **THEN** the button reads "Verify all 4 parts", and the line is verified only by that explicit action

### Requirement: Restarts redo only untouched cuts
The system SHALL redo the voice cuts on restart from speaker separation or clean-up, except where the operator worked on them.

#### Scenario: untouched restart
- **GIVEN** no operator work of any kind on a run's cut lines
- **WHEN** it restarts from speaker separation
- **THEN** its old system cuts are retired, new ones follow the new turns, and the restart warns about no review work

#### Scenario: worked-on piece survives
- **GIVEN** an operator corrected one piece
- **WHEN** the run restarts from clean-up
- **THEN** that whole line is frozen, its cuts and correction stay, and the warning names that line

#### Scenario: a sticky join survives a restart
- **GIVEN** the operator joined a system-cut line
- **WHEN** the run restarts from speaker separation
- **THEN** the line stays joined

### Invariants (non-behavioural)
- `transcript_segments`, `diarization_turns` and the parity fixtures are unchanged by every slice. A contract test hashes a fixture run's segment rows before and after finalize.
- System cuts carry `operator = 'system:voice_cuts'` and a deterministic key. A replayed finalize adds no cut (idempotent).
- The piece-correction model has migration ↔ model parity and FTS-index DDL parity, contract-tested in the same commit.
- AMI measurement (slice 0) is scored against RTTM, not against the cutter's own projection.

Spec deltas: none (no living spec declared).

## Affected files / components
- `src/voxint/adjudication/attribution.py`: the piece label in `walk_attributions` and `winning_attribution` precedence (slice 1).
- `src/voxint/adjudication/transcript.py`: `transcript_lines` takes the piece speaker; effective piece text (slices 1 and 3).
- `src/voxint/adjudication/turns.py`: `voice_cut_indices` (pure, slice 0); export pieces read piece corrections (slice 3).
- `src/voxint/api/transcript_view.py`: the island segment carries the piece label and piece text (slices 1 and 4).
- `src/voxint/speakers/aggregate.py`, `voice_names.py`, `voice_sample.py`, `speaker_insights.py`; `api/explore_query.py`; `embeddings/segment_embeddings.py`: piece attribution and piece text (slices 1 and 3).
- `frontend/src/lib/speaker-bands.ts` (`lineOwners`), `components/MediaEditor.tsx`, `TranscriptPlayer.tsx`, `PiecePicker.tsx`, `ExportTurnsNote.tsx`: piece badge, piece edit box, Join copy (slices 1, 2 and 4).
- `src/voxint/db/models.py` and `alembic/versions/0081_segment_piece_corrections.py`: the new table and its GIN index (slice 3).
- `src/voxint/db/search.py`: the FTS index name and DDL for piece text (slice 3).
- `src/voxint/api/routers/adjudication_api.py`: the piece text route; operator cuts on a cut parent (slices 2, 3 and 6).
- `src/voxint/adjudication/split_join.py`: one-boundary join and undo with the original operator (slice 2); join composes corrections (slice 3).
- `src/voxint/adjudication/word_marks.py`: piece-scoped clearing (slice 3).
- `src/voxint/export/__init__.py`, `export/captions.py`, `export/service.py`: piece text and the piece-span caption cutter; JSON piece end clamped to the next piece's start (slices 3 and 5).
- `src/voxint/pipeline/stages/finalize.py`: the system cut writer (slice 5).
- `src/voxint/ingest/service.py`: restart retires untouched system cuts; review-work count (slice 5).
- `src/voxint/cli.py`: `lines cut-voices` (slice 7).
- `tools/speaker_eval/`: the `lines` subcommand and AMI transcript cache (slice 0).
- Docs: `docs/how-to/reviewing-and-adjudicating.md`, `docs/architecture.md`, `docs/speaker-eval.md`, CHANGELOG.

## Implementation slices
Each slice lands with its own docs, CHANGELOG entry and browser-lane passes for the behaviour it changes.

0. **Measure, and land the cut rule (no product change).**
   - Land the pure `voice_cut_indices` in `turns.py`. Nothing in the product calls it yet; the harness calls it, so the gate scores the shipped rule.
   - Extend `tools/speaker_eval` to cache Whisper output (GPU 2) for the 16 AMI meetings and add `lines --tag ami`. It renders the actual pieces and scores them with a fixed RTTM mapping (DER-optimal, computed once per meeting) and a fixed word denominator. It reports:
     - lines per minute;
     - the share of lines with more than one RTTM speaker;
     - wrong-speaker words, overall and per reference speaker (recall);
     - overlap and unmapped words, separately;
     - short replies (RTTM turns of 3 words or fewer) that own a line;
     - boundary precision and recall against RTTM changes (0.25 s collar);
     - redundant boundaries after auto-enroll.
   - The policies compared: today's parent lines, the proposed rule, and a 2-word / 0.5 s smoothing variant.
   - **Go gate** (recorded in `docs/speaker-eval.md`): the proposed rule cuts wrong-speaker words below parent lines overall and for every reference speaker, keeps boundary precision at 0.8 or above (lowered to 0.78 by Ben after slice 0), and owns more short replies than the smoothing variant. If precision fails, stop and report the smoothing numbers to Ben.
1. **Piece attribution** in every consumer, the embedding backfill for runs with cuts, and the CHANGELOG note on existing splits. High review; browser lane.
2. **One-boundary join and provenance.** `join_boundary`, `undo_join` operator preservation, the reserved key prefixes, and the Join copy. Tests use multi-cut parents written with `record_split` directly. No migration.
   - Done (2027-01-01): `join_boundary` in `split_join.py`; the join route takes an optional `word_index`; the split undo names its cut (`wordIndex`). Provenance is the cut's `operator` (`SYSTEM_CUT_OPERATOR = "system:voice_cuts"` in `splits.py`; usernames can't contain `:`), and `undo_join` restores each cut with it. Reserved prefixes: `voice-cut:`, `split-join:`, `unjoin:`, `undo:`. The join revision now also binds whether each cut is still active, so undoing an earlier join after a later join on the same line is refused. The editor shows **Join back into one line** on two-part lines as before, and **Join with the line above** plus a confirmed **Join all parts** on lines of three or more.
   - Review fixes (High review, 2027-01-01): a join clears the verified mark when any word's effective voice changes (unruled pieces vote, so a join can move words with no reset); a one-boundary join resets only rulings wholly inside the merged range; join keys carry their scope (`join:<rev>:<word>`, `join:<rev>:all`), and a two-part line's Join sends its only cut so it shares the toast's key; the join stamp uses the database clock; the toast says "Joined the two parts." for a partial join and names voice changes, not only ruled ones. Undoing an earlier join after a later join and its undo is refused for good (tested).
   - The docs and CHANGELOG don't describe lines of three or more parts yet: nobody can reach them before slices 5 and 6.
3. **Piece corrections, backend.** Migration 0081 (the table with `ON DELETE CASCADE`, `superseded_by`, `effective_text` on `segment_review_states`, and the search index), plus:
   - **Numbering.** This plan first named migration 0078. Other work took 0078 (`run_rematch_seq`, merged) and 0079 and 0080 (the placeholder-voice lifecycle, in flight), so this slice uses 0081. Check the head again before writing it.
   - **Required design item: a revision for piece text.** Each piece text write carries its own revision, so two tabs editing the same piece can't overwrite each other. The cut revision (`split_revision`) alone doesn't cover it: it changes on a cut or a ruling, not on a text write (Astra consult).
   - **Required design item: the 20,000-character limit on a lossless join.** Joining two corrected pieces composes P's text, a space, then Q's, which can exceed the 20,000-character limit on corrected text. Settle it before promising lossless joins: either refuse the join with a clear message, or raise the limit for joins (Astra consult).
   - **Join identity.** A join has no row of its own; slice 2 identifies it by its `join_key` on the tombstoned cuts. `superseded_by_join_id` should therefore hold the join key (or the slice adds a join row); decide when writing 0081.
   - **Design, settled by the slice 3 plan consult (2027-01-02, codex and glm, 2 of 2).** These replace the four open items above.
     - **One table, `segment_piece_states`** (2 of 2): text and verified state share a lifetime. Columns: the segment (`ON DELETE CASCADE`), the run, `start_word_index` and `end_word_index` (exclusive), `corrected_text` and `corrected_at` (paired, at most 20,000 characters), `verified_at`, `revision`, and `superseded_at` with `superseded_by` (the key of the cut write that retired it). One live row per range (a partial unique index). A live row applies only while its range equals a derived piece. Backfilled row ids are uuid5 of segment and range, so upgrade, downgrade, upgrade gives the same rows.
     - **Piece revision** (2 of 2): the text, verify and unverify routes all take the expected pair (the structural `split_revision`, the row's `revision`, 0 with no row), checked under the claim lock before no-op detection. A clear or unverify keeps the row and bumps `revision`, so a later write can't look unchanged. Two tabs creating a piece's first row hit the unique index: map it to the same 409 as a stale revision, never a 500 (glm 7).
     - **Joins compare every input** (codex 3, glm 3): fold each affected piece row's id, revision and superseded state into `join_revision`, not into `split_revision`, which stays structural because the editor derives the join nonce from it.
     - **The last cut** (codex 1): when a join removes the last active cut (a two-part join or Join all parts), the composed text goes to the line's own correction (`segment_review_states.corrected_text`), and every piece row is retired in the same transaction. A partial join writes one composed piece row instead.
     - **Composed text** (codex 5): an uncorrected piece contributes its words with their original spacing, not stripped piece text. A join with no corrected input writes no text. The full string, separators included, is checked against 20,000 characters before any ruling reset or tombstone, and an over-long join is refused: "The edited text of these parts is too long to join into one line. Shorten one of them first." The limit stays (2 of 2).
     - **Undo** (codex 2, glm 3): the undo recomputes what the join composed from the rows it superseded and the restored cuts, and refuses when the composed text (the piece row, or the line's correction after a last-cut join) no longer equals it. It retires the composed row before restoring the sources (the unique index), and the sources come back with their own timestamps and verified marks. A verify on the joined line doesn't block the undo; the undo drops that mark.
     - **Verified after a join** (glm 5, Ben's 2026-12-31 decision): a join clears the verified state of the pieces it changes, always. This replaces slice 2's rule that a two-part join keeps the line's mark when no voice moved; the CHANGELOG says so.
     - **Lines that can't be split any more** (glm 4, codex 4): a parent with active cuts whose pieces can't be derived renders whole and keeps the line's own verified mark and correction. "Writers stop setting the line's mark" applies only to parents with derivable pieces.
     - **`effective_text` has one recomputing function** (glm 2): `refresh_effective_text(session, segment_id)` rebuilds it from the live rows, and every writer that changes a piece or a cut calls it in its own transaction (piece text, join, undo, split, and slice 5's restart). A test walks each writer and compares the cache with a fresh recomputation.
     - **Search index** (split: codex keeps the existing `corrected_text` GIN and adds a partial GIN on `effective_text`; glm offered one coalesced index): adopt codex's, which rebuilds nothing. A contract test pins each indexed expression to the query that uses it (glm). Explore's candidate, rank, snippet and phrase paths move together, so replaced raw words stay unfound.
     - **Backfill in 0081** (codex 6, glm 8): in Python, because the split-validity checks live there. For each split parent with derivable pieces and a verified mark, write a verified row per piece with the original timestamp and clear the line's mark in the same transaction, so a later join can't revive it. Parents that can't be derived, and split parents holding a line correction, are skipped and counted in the migration log. The downgrade refuses while any live corrected piece row exists; otherwise it puts the line's mark back only where every piece is verified.
     - **Slice 5 reads piece rows** (glm 1, blocking for slice 5): any live piece row, a verified-only or backfilled one included, is operator work that freezes the parent on restart. Slice 3 lands the predicate and its test. Restart composes from the layout before the restart (codex 4).
     - Migration locks (2 of 2): the backfill rewrites rows and the index build locks the table briefly, so the release notes tell operators to stop the stack before upgrading to 0081. Measure the migration on a copy of the maintainer database before release.
   - the writer and route (stale revision, no-op, trim, marks, verified);
   - effective text everywhere;
   - Explore hit-to-piece resolution;
   - exports and captions (borrowing, ordering);
   - join compose and undo rules;
   - embeddings.
4. **Piece editing, editor.** An edit box per piece, "Saved.", per-piece discard checks, the stale-piece conflict, and "Verify all N parts". Vitest and the browser lane, on a meeting fixture with operator cuts.
5. **System cuts at finalize.** The writer, the `VOICE_CUTS_ENABLED` setting, the whole-parent restart freeze and retirement, the lossless compose on unsplittable restarts, and the review-work count. Then the AMI before and after on GPU 2, using the live pipeline output.
   - Docs: this slice first produces lines of three or more parts. Add the how-to and CHANGELOG text for **Join with the line above** and **Join all parts**, held back from slice 2.
6. **Operator cuts on cut parents**, with the full orphan guard.
   - When slice 5 or 6 first makes lines of three or more parts reachable, add the how-to and CHANGELOG text for **Join with the line above** and **Join all parts** (held back from slice 2, which built them).
7. **Old runs.** `voxint lines cut-voices` (dry run, `--untouched`), the editor's **Cut by speaker** button (count confirm, claim-guarded, browser lane), and the final docs pass.

## Testing strategy
- **Unit.**
  - `voice_cut_indices` over synthetic turns: changes, one-word replies, each doubt kind, glued tokens, the same identity across two labels.
  - Effective piece text.
  - The caption cutter over piece spans (the #872 limits).
- **Integration (`:55432`).**
  - Attribution consistency: one seeded split run read by the editor props, the rail payload, the aggregate, Explore, voice samples and every export format, all asserting the same per-piece speaker.
  - The piece route: no-op, trim, stale revision, marks, verified.
  - Join compose and undo: join → edit → undo (refused); join → clear → re-split (superseded rows stay dead); a one-boundary join on a 3-piece line with rulings.
  - Search: a removed term, a phrase across a cut, and a term said only by the adjacent speaker.
  - Captions: a 300 ms reply, overlapping word spans, glued tokens, a correction with the same word count, adjacent marks; both `.srt` and `.vtt`.
  - Attribution: a segment ruling made before a split, two labels resolving to one person, and a piece with no supported words.
  - Finalize cuts, idempotency (zero-cut replay), restart paths (finalize-only, changed enhancement, a frozen parent, a sticky join), the review-work count, and the reserved-prefix refusal.
  - The migration upgrade and downgrade.
- **Goldens.** `test_split_piece_voices.py` and `test_voice_split_exports.py` are updated deliberately where piece times or text change. Each change is named in the commit.
- **Contracts.** The model ↔ migration parity, the FTS DDL literal, and the segment-row hash invariant.
- **Parity.** `tests/parity` runs unchanged and must stay green (no inference change).
- **Browser lane.** New passes for a meeting fixture: piece badges, piece edit, the quiet voice's line, Join and undo. All existing passes keep passing.
- **Measurement.** Slice 0 and slice 4 AMI runs, scored against RTTM.

## Direction check (2026-12-31)

**Who weighed in.** A codex and a Claude research agent, then Astra (gpt-6.3-astra) and Fable. All four agree:
- the approach matches how WhisperX, whisper-diarization, AssemblyAI, Deepgram and Trint produce speaker lines;
- slice 1 should land now;
- per-turn ASR re-runs are rejected;
- community-1 and forced alignment go on a measured later list.

**Ben's decisions (2026-12-31):**
- **Trust fixes are a hard gate on slice 5.** The #935 findings 2 (carry-over blocked by claims), 3 (naming undo lost on reload), 5 (named voices can't be deleted) and 9 (two numbering systems) are fixed right after slice 1, alongside slices 2 to 4. Automatic cuts don't ship before them.
  - **Finding 2:** re-match claimed recordings under the claim lock, then the open editor refetches and says what changed. The stale-piece checks of slice 4 rely on this rule.
  - **Findings 3, 5 and 9:** one fix at the cause. A placeholder voice is not yet a person: its first naming is not a rename, and an unused named voice can be deleted with its name events removed.
- **Verification per displayed line.** Migration 0081 also stores verified state per piece, so "N of M lines verified" counts what the user sees. A cut, a join or a piece edit clears the state of the pieces it changes. Slice 3 owns the state, slice 4 the counter. This replaces the parent-based denominator above and the "Verify all N parts" scenario.
- **Slice 6 ships with slice 5.** About 38% of speaker changes are missed, so adding a cut on an already-cut line must work the day automatic cuts arrive.
- **Restart clears verified** on a kept line when the voices under it change, and returns it to the queue.
- **Harness day before slice 5** (tools only, Low):
  - score slice 0 again with the shipped piece vote;
  - add a two-speaker held-out set (the LibriSpeech mixes);
  - test a punctuation nudge, adopted only if precision rises and wrong-speaker words do not;
  - compare Whisper word times with AMI's reference word times, to size the forced-alignment question;
  - add tcpWER through MeetEval where reference words exist.
  Automatic cuts default to on only if the two-speaker set also clears the gate.
- **Kept:** `VOICE_CUTS_ENABLED` and the **Cut by speaker** button (Astra and Fable, against the Claude report's trim).

**Also noted, from Astra:**
- piece text writes need their own revision, so two tabs editing one piece can't overwrite each other;
- a lossless join of two corrected pieces can exceed the 20,000-character limit, so settle that before promising lossless joins.

**Revised order:**
1. slice 1;
2. finding 2;
3. the placeholder-voice lifecycle;
4. the harness day;
5. slice 2;
6. slices 3 and 4;
7. slices 5 and 6 together;
8. slice 7.

Reports: the research and consult replies (kept outside the repo).

## Harness day result (2027-01-01)

The gate before automatic cuts default to on. The harness now scores with the product's own split and piece vote (`derive_children`, `piece_voice.piece_labels`).

- **AMI, with the product vote:** 5.35% wrong-speaker words, 79.9% cut precision, 62.0% recall. The old harness vote gave 5.39%.
- **Two-speaker set, out of domain:** 24 seeded conversations built from LibriSpeech dev-clean (80 min, DER 8.3%). Shipped rule B scores 5.8% wrong-speaker words, 97.0% precision, 78.0% recall. Today's parent lines score 32.1% wrong, and 89.8% of them hold both speakers. The 0.78 cut-precision floor holds out of domain. The set is clean read speech, so it is an easy case.
- **tcpWER** (MeetEval 0.4.3, collar 5 s): AMI 64.3 on parent lines, 39.5 with rule B; the two-speaker set 66.0, then 18.8.
- **Word times:** Whisper against AMI's manual word times is off by 0.04 s at the median and 0.28 s at p90. On the first word of a new speaker's turn (the previous reference word is another speaker's and does not overlap it; 1,338 words), it is off by 0.11 s and 0.80 s. Slack 1 is a fair tolerance. Forced alignment at cut boundaries is the better next measurement.
- **Punctuation nudge: not adopted.** It helps AMI at reach 2 (+1.8 points precision) but hurts the two-speaker set, and it loses short replies at both reaches.

## Rollout / risks / open questions
- **Risk: false cuts on noisy diarization.** These would fragment the transcript. Mitigation: the slice 0 go gate and the doubt rule. A join is one click and sticky.
- **Risk: per-piece text has a wide blast radius** (search, embeddings, captions, marks). Mitigation: one effective-text function, with the attribution-consistency and export golden tests.
- **Risk: JSON export shape changes for cut lines** (one object per piece). This is the same shape operator splits already produce. Note it in the CHANGELOG.
- **Slice 0 result (2026-12-31).**
  - **Result.** On AMI, the rule that refuses to cut only at the flagged doubts (handoff, inferred, unsupported) left 5.4% of words under the wrong speaker, against 23.1% today. Cut precision was 79.9% (slack 1, maximal one-to-one matching) and 31.3% of short replies got their own line. Also blocking at `overlap` gave 13.7% wrong words and 89.7% precision. Smoothing gave 5.5% wrong words, 82.2% precision and 26.2% of replies.
  - **Decision.** Ben chose to let overlaps cut, with no smoothing, and lowered the precision floor to 0.78. So `CUT_BLOCKING_DOUBTS = SHOWN_DOUBTS`, and the go gate passed on that floor.
  - **Measurement method.** An earlier figure (82.6%) counted two cuts against one change; the slice 0 review caught it.
  - **Follow-up.** The harness's piece vote must be replaced by slice 1's shipped rule, then the run repeated.
  - Numbers: `docs/speaker-eval.md`, "Per-speaker lines".
- **Decided (Ben, 2026-12-31):**
  - old operator splits switch to per-piece credit immediately;
  - old runs get both the command and a per-recording **Cut by speaker** button;
  - a setting turns automatic cuts off (default on);
  - an edit across a cut means joining first, then editing.
- Shipped: slice 1 in #938, the slice 0 measurement in #940, slice 2 in #942. Slices 3 and 4 are next.
- Before slice 5: scope the split-run review counts to the requested runs with label_states_for_runs, and batch the speaker-filtered phrase scan under PHRASE_SCAN_CAP (slice 1 delta review). **Done (2027-01-01, branch `perf/piece-attribution-scope`).**
  - Review counts. `split_run_review_counts` resolves only the split runs a page can show, or, under a review filter, the runs the other filters leave. It resolves them in one batch. A page's query count no longer grows with split runs: on a library page with 12 split runs it fell from 244 to 13, against 44 with 2. Tests: `tests/integration/test_split_review_scope.py`.
  - Phrase scan. The capped phrase scan verifies split candidates in batches, in result order, each starting after the last line read (keyset, not offset). It stops once `PHRASE_SCAN_CAP + 1` lines are kept. `line_names` votes each split line once. Lines past the stop point go unnamed. A second batch adds about 17 queries, so a scan that stops early runs fewer queries than one that reads further. Tests: `tests/integration/test_phrase_scan_batches.py`.

## Review notes
Plan consult (High): codex (gpt-6.2-sol) and glm (z-ai/glm-5.3), 2 of 2. An earlier direction consult (codex and kimi) split between D and B; Ben chose B, then per-piece editing.

Adopted:
- **Join scope and slice order.** Raised by codex 1 and GLM 3, 2 of 2. `join_split` is whole-parent, and `undo_join` relabels restored cuts as the operator's. A one-boundary join and operator preservation now come in slice 2, before any system cut.
- **Correction lifetime and orphans.** Raised by codex 2 and GLM 1 and 2, 2 of 2. Read-time exact-range rule, no writer may orphan, corrections bound to the join that superseded them, undo refused after a later write, and `ON DELETE CASCADE`.
- **Restart.** Raised by codex 3 and GLM 2, 2 of 2. The whole parent freezes on any operator work, sticky joins survive cycles, a lossless compose before a restart makes a parent unsplittable, and reserved key prefixes.
- **Search.** Raised by codex 6 and GLM 4, 2 of 2. Index the parent's effective text (`effective_text`) for phrase continuity and resolve hits to pieces. The draft's correction-only index is dropped.
- **Go gate.** Raised by codex 5 and GLM 5, 2 of 2. A fixed mapping and denominator, per-speaker recall, short replies, a boundary-precision floor, and the harness calling the shipped `voice_cut_indices` (moved into slice 0).
- **Attribution definition.** Raised by codex 4 and GLM 6. A vote over canonical identities, with ties, unsupported words and mixed pieces defined. Segment rulings from before a split keep precedence, documented and tested.
- **Captions and word marks.** Raised by codex 7. Borrowing silence, ordered cues with no overlap, sibling offsets kept, and no marks on corrected pieces.
- **Verification.** Raised by codex 8. An explicit "Verify all N parts" when the earlier pieces weren't walked.
- **Docs and CHANGELOG with each slice.** Raised by codex 8.
- **Embedding ordering and cuts.** Raised by GLM 7. Embeddings are built after COMPLETED; edits, joins and attribution changes re-embed; slice 1 backfills runs with cuts.
- **Operator cut clears verified, and the slice 1 CHANGELOG note.** GLM minor.

Split, and resolved:
- **Historical attribution.** Codex offered preserving legacy attribution until an explicit adoption, where reviewers can't identify the affected lines. GLM called slice 1 correct on its own terms. Resolved: correct immediately. The installed base is small, existing downloads already credit the piece's voice, and the CHANGELOG names the change. Surfaced for Ben.
- **Waiting for auto-enroll before cutting.** Codex noted this wins only if avoiding redundant boundaries outweighs delaying review. Kept the finalize-time cut, and the redundant boundaries are measured.

Rejected: none.
