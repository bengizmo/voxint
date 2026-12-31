# Automated speaker matching: voiceprint integrity, diarization defaults, word-level attribution

Status: done

## Goal

Make speaker identification in Voxint as automatic and accurate as Descript inside a recording, and keep the lead Voxint already has across recordings. Five analyses agree on the causes: a code audit, a UX walk-through, an accuracy measurement on 16 AMI meetings and a synthetic LibriSpeech set, and two research reports on techniques and tools.

1. **Voiceprints do not follow rulings.**
   - A wrong auto-link leaves its sample in the profile for good. In the UX walk-through, a rejected "Possibly Bob" sample cut Bob's margin from 0.297 to 0.073.
   - Assigning or confirming a label to an existing person adds no sample. Assigning Voice 3 to Bob left Voice 3 live, and the next recording matched Voice 3 at 0.936.
   - Unconfirmed proposal-tier links write samples that the grounding policy would reject.
   - An ambiguous match creates a duplicate "Voice N".
   - Reconcile scores a recording against its own samples.
2. **Diarization over-splits because of one overridden default.** The pyannote service sets the clustering threshold to 0.55 and the minimum cluster size to 10. The pipeline's tuned values are 0.7046 and 12.
   - On AMI, DER is 38.2% with the shipped values and 19.4% with the upstream values, and the shipped values give 9.7 labels for 3.9 people.
   - 23 of 30 processing orders produce a wrong identity with the shipped values, against 0 of 30 with upstream.
   - `PYANNOTE_SEGMENTATION_STEP` has no effect: the effective step is 0.1, while the recorded value is 0.5.
3. **Naming a voice once does not carry over.** Earlier recordings are not re-matched after a voice is named; that is CLI only. Over-split labels inside a recording are never offered for merging, even though cosine >= 0.60 joins 96% of true over-splits on AMI with no false merges.
4. **Each line's stored speaker is the single longest overlapping turn**, not the speaker with the most time. Word-level attribution exists only as a read-time projection, with no "uncertain" state.
5. **The UX has dead ends.**
   - A first recording never prompts for names.
   - The default console can't merge people.
   - Typing a new name in the line popover dead-ends.

The thresholds stay as they are. The 0.60 proposal and 0.70 grounded values sit on a measured flat optimum.

## Assumptions & constraints

- **Numerics doctrine.** Any change to diarization output needs measured before-and-after evidence. That covers the clustering defaults and the line speaker rule. A service-config change also needs a new `diarization_config_hash`, regenerated CUDA references and Gate A. The model pins don't change.
- No new dependency and no model swap. Channel mismatch (R8) waits until it is confirmed on real recordings.
- **The ledger is the truth.** That means `AdjudicationDecision`, REVOKE voids, tombstones and the effective-ruling SQL in `adjudication/resolver.py`. Voiceprint validity derives from the ledger, not from a parallel flag.
- **Label grain is authoritative for voiceprints.** Segment-scope and word-range rulings correct the transcript locally. They never write a sample, and in v1 they don't invalidate one (see Open questions).
- Existing runs keep their stored labels.
- Merges keep tombstone chains at depth 1 (`speakers/roster.py`) and repoint embeddings to the survivor. This plan relies on both, so both get contract tests.
- **What would invalidate the plan:**
  - the validity join is too slow on a large roster (measured first, in slice 1);
  - upstream clustering brings back "0 speakers on quiet recordings", the stated reason for 0.55. It did not reproduce on 40 attenuated clips, and attenuation is not the real failure mode.

## Proposed approach

### Voiceprint validity is read-time, from the ledger

`roster_centroids` counts an exemplar only if one of these holds:
- it has no source run (tutorial seed); or
- all of the following hold:
  - the effective label ruling of (`source_pipeline_run_id`, `source_diarization_label`), canonicalised through merge tombstones, still resolves to the exemplar's canonical speaker (ASSIGN, or AUTO_ENROLL);
  - the source recording is not in the trash or purged;
  - if the source decision is an AUTO_ENROLL link, it carries grounded-tier evidence, created that speaker as a new voice, or has since been confirmed by a human ASSIGN for the same speaker.

At most one exemplar counts per (source run, source label, canonical speaker): the newest valid one. That stops a confirm on top of an auto-link counting one recording twice.

Why this design:
- Every correction path is covered by one rule, and an undo of a correction restores the sample. The paths are reassign, exclude, unknown, clear, undo, merge and trash.
- Legacy proposal-tier links that are already in profiles are quarantined without a data migration, using the per-label `auto_enroll_evidence` row (similarity, margin and vote).

Alternatives rejected:
- *Delete samples at correction time in each writer.* That means five writers to keep in step, and it can't be reversed.
- *A `valid` column kept up by triggers.* That is a migration and a second source of truth.

The existing sample deletion in `undo.py` stays in slice 1. Undo and clear currently use "has a sample" as proof that a person was created (`undo.py:266`, `clear_ruling.py:176`). Removing the deletion is decided in slice 2, once enrollment provenance is explicit.

### Samples are written on trust

- **A human assign or confirm** of a label to an existing person writes a sample under that person (copied from the label's stored sample, else derived from its turns). The row carries no `source_adjudication_decision_id`, so undo and clear, which read that column as "this ruling created the person", still treat the ruling as a plain assign; read-time validity takes the sample out of matching when the ruling is undone or superseded. (Implemented this way instead of first making enrollment provenance explicit: the same safety with no schema change. Attributing a stored sample to whoever the ledger names was also considered and rejected, because the Speakers page lists samples by their stored speaker.)
- **Auto-enroll keeps showing proposal-tier links** under the candidate's name, waiting for a confirm. The sample counts only once the link is confirmed, or when it was grounded.
- **An ambiguous result** (below margin or vote) creates no "Voice N". The label stays unresolved, with its top candidate stored in the evidence row and shown. A "Voice N" is still created when no candidate passes cosine at all, so an empty roster can still start.

### Restart from "separating voices" voids label rulings

Restarting from Diarize replaces the turns but keeps the label rulings and samples, so a new `SPEAKER_00` can inherit the old `SPEAKER_00`'s ruling. That is wrong once clustering changes. Before slice 6, a Diarize restart voids the label-scope rulings and their samples, as a Transcribe restart already does. The restart dialog's impact copy says so. Carrying rulings forward when turn membership is unchanged is deferred.

### Reconcile excludes self-evidence

Reconcile, re-embedding and Enhance restarts drop the run's own samples from the roster they score against. Deduplication across recordings, which wants same-run comparisons, stays separate.

### Upstream clustering defaults

Change the service defaults to 0.7045654963945799 and 12 behind the existing environment variables, which stay as the rollback. Remove the segmentation-step knob and record the step the inference object actually uses. This lands in its own High-tier PR, measured on the harness with a quiet, short and overlapping lane, and it waits for Ben's go.

### Propagation

After a name, merge, sample removal or validity change commits, a Celery task re-matches completed runs, reusing `speakers/reconcile.py`.
- v1 covers only unresolved labels.
- Labels that are already auto-linked to someone else get a "possibly X" candidate shown, not a silent replacement.
- Human rulings are never touched.

### Concurrency

The auto-enroll pass and every sample writer take one roster advisory lock, and re-check run cycle and review eligibility under it. Contention is negligible for a single operator, so serialising is simpler than revision checks.

### In-recording merge suggestions

Label pairs inside one run with centroid cosine >= 0.60 are offered as one-click "same voice?" merges. They are suggestions only, with no automatic merge in v1.

### Word-level speaker assignment

1. **Line label by total time.** The line's label becomes the label with the largest summed (union) intersection, with ties broken deterministically. This replaces `_dominant_label`, and it is measured on the harness before and after.
2. **Uncertain words.** The `adjudication/turns.py` projection sums intersection per label per word. It marks a word uncertain when the lead is under a threshold or the word sits in overlapped speech, and it uses a bounded nearest-turn fallback for words in gaps. Review shows uncertain words.
3. **Storage stays a projection** until profiling on a 2-hour recording says otherwise. If it is ever stored, use a derived table keyed by (segment, word index, diarization identity) holding the machine label and its uncertainty, with human rulings resolved live. JSONB was rejected because every consumer would have to re-fold the human rulings.

Forced alignment comes in only if boundary errors remain after measurement.

### Eval harness in the repo

`tools/speaker_eval/` reports, on AMI (fetched by script, never committed) and the synthetic LibriSpeech set:
- DER;
- cross-recording precision and recall;
- false identities per attributed hour;
- duplicates;
- abstentions;
- operator actions.

It replays the production `evaluate_run` and `auto_enroll_run`. A fidelity gate requires the replay to reproduce a real database run's decision tuples exactly before its numbers gate anything.

### UX

- A console merge on the default speakers page (Bug C).
- A "Name the voices" block after a first recording.
- The line popover creates a new person from a typed name.
- The remove-sample control moves to the default speakers page.

## Acceptance criteria

### Requirement: Voiceprints follow effective rulings
The system SHALL count a speaker exemplar toward matching only while the effective label ruling of its source label resolves to that speaker and its source recording is not in the trash.
#### Scenario: a corrected auto-link stops attracting matches
- GIVEN label L of run R was auto-linked to Bob at the grounded tier, and its centroid stored as a sample
- WHEN the operator reassigns L to Carol
- THEN Bob's roster centroid leaves that sample out
- AND undoing the reassign puts it back
#### Scenario: a recording in the trash
- WHEN run R is moved to the trash
- THEN samples sourced from R stop counting, and count again on restore
#### Scenario: chained merges
- WHEN Voice 3 is merged into Bob and Bob into Robert
- THEN samples from labels ruled Voice 3 count toward Robert
#### Scenario: a legacy proposal-tier link
- GIVEN an AUTO_ENROLL link whose evidence is below the grounded tier, with no human confirm
- THEN its sample does not count; after the operator confirms it, it does
#### Scenario: a confirm on top of an auto-link
- THEN the recording contributes one sample, not two
#### Scenario: restart from Transcribe
- THEN the old samples no longer count, and the new run's samples do

### Requirement: Human rulings teach the voiceprint
The system SHALL add the label centroid as a sample when a person assigns or confirms a label to an existing speaker, and undo SHALL remove it without archiving that speaker.
#### Scenario: assign to an existing person
- WHEN the operator assigns Voice 3's label to Bob
- THEN the next recording of that voice matches Bob, not Voice 3
#### Scenario: undo an assign to an existing person
- THEN the sample is removed and Bob stays active
#### Scenario: a label with no eligible turns
- THEN the ruling is recorded and no sample is written
#### Scenario: a segment-scope confirm
- THEN no sample is written

### Requirement: Only trusted automatic links write voiceprints
The system SHALL count an auto-enroll link's sample only at the grounded tier or after a human confirm, and SHALL leave an ambiguous match unresolved with its top candidate rather than create a new speaker.
#### Scenario: a proposal-tier link
- WHEN a label links at cosine 0.65
- THEN it shows under the candidate's name awaiting a confirm, and its sample does not count until confirmed
#### Scenario: below margin
- THEN no "Voice N" is created, and the label is unresolved with the top candidate suggested
#### Scenario: an empty roster
- THEN the first recording's labels still create Voice 1..N

### Requirement: Restart from Diarize voids label rulings
#### Scenario: restart after rulings
- GIVEN label SPEAKER_00 ruled Bob
- WHEN the run restarts from Diarize
- THEN the ruling and its sample are voided, and the impact dialog said so beforehand

### Requirement: Reconcile ignores self-evidence
#### Scenario: re-scoring a run
- WHEN reconcile re-scores run R
- THEN no sample sourced from R is in the roster it scores against

### Requirement: Upstream clustering defaults
The diarization service SHALL default to clustering threshold 0.7045654963945799 and minimum cluster size 12, and SHALL record the segmentation step its inference object uses.
#### Scenario: measured
- THEN AMI DER on the harness is within 1.5 points of 19.4%, the single-speaker split rate is 8% or less, and the quiet lane shows no recording with zero speakers that the shipped values got right

### Requirement: Naming carries over to earlier recordings
#### Scenario: naming in recording 10
- WHEN the operator names a voice in recording 10
- THEN unresolved labels of that voice in recordings 1 to 9 resolve without operator action, and no human ruling changes

### Requirement: Same-voice merge suggestions
#### Scenario: an over-split label pair
- WHEN two labels in one recording have centroid cosine >= 0.60
- THEN the console offers a one-click "same voice?" merge

### Requirement: Line speaker by total time
#### Scenario: turns A 2.0 s, B 2.5 s, A 2.0 s
- THEN the line's stored label is A

### Requirement: Uncertain words are marked
#### Scenario: an overlapped word
- WHEN a word's top label leads by less than the threshold, or lies in overlapped speech
- THEN the projection marks it uncertain and review shows it

### Requirement: Console merge and naming
- Scenarios:
  - merging two people from the default speakers page;
  - typing a new name in the line popover creates the person;
  - a first recording shows a "Name the voices" block.

## Spec deltas

none (no living spec declared)

## Affected files / components

- `src/voxint/speakers/matching.py`: the `roster_centroids` validity join, dedup per source label, `exclude_run_id`.
- `src/voxint/adjudication/resolver.py`: reuse `effective_label_ruling`.
- `src/voxint/speakers/auto_enroll.py`: ambiguous results become unresolved; roster lock; evidence-based trust.
- `src/voxint/adjudication/naming.py`, `enrollment.py`, `undo.py`, `clear_ruling.py`, `merge.py`, `api/routers/adjudication_api.py`: a sample on assign or confirm; routing on enrollment provenance.
- `src/voxint/ingest/service.py`: a Diarize restart voids label rulings and samples; restart impact copy.
- `src/voxint/speakers/reconcile.py`, `worker/tasks.py`: self-evidence exclusion; the propagation task.
- `services/pyannote/app/diarizer.py`, `docs/gpu-contracts.md`, `docs/interpreting-diarization.md`, `tests/parity/fixtures/references/cuda/`: clustering defaults and the step knob.
- `src/voxint/pipeline/stages/diarize_embed.py`: the line label by union intersection.
- `src/voxint/adjudication/turns.py`: per-word uncertainty.
- `src/voxint/pipeline/stages/enhance_match.py`, frontend speaker rail and speakers page: merge suggestions, console merge, popover, naming block.
- `tools/speaker_eval/`: the harness (new).
- `CHANGELOG.md`, `docs/` speaker pages.

## Implementation slices

0. **Eval harness**, ported with its fidelity gate. It runs in parallel with slice 1; until it lands, slices 1 to 4 are measured with the analysis replay, which matched production on every one of 155 and 92 AMI labels.
1. **Validity filter**: effective ruling, trash, the legacy-link trust rule and dedup per source label. Measure the query on a 500-speaker by 20-sample roster before finalising.
2. **Explicit enrollment provenance, then a sample on human assign or confirm.** Undo and clear route on provenance.
3. **An ambiguous match is unresolved, not a new "Voice N"**; the roster advisory lock. (Lock deferred: auto-enroll already holds its pass lock, and taking it from the assign route would invert the lock order against the run row and risk deadlocks. The slice 1+2 re-check of each winner's samples before a write covers the stale-read race.) Known interim gap until slice 9: a label left ambiguous against a voice created earlier in the same pass shows no candidate in the rail, because match candidates are computed before auto-enroll and a recording's own voices are never cross-recording candidates. A same-pass near-match (cosine 0.60 to 0.69) is left for review rather than made a new voice; on AMI, different people in one recording never exceeded 0.56, so such a pair is almost always an over-split.
4. **Reconcile self-evidence exclusion.**
5. **A Diarize restart voids label rulings and samples.**
6. **Clustering defaults and the segmentation step** (High numerics, measured, Ben's go).
7. **Propagation task**: unresolved labels only, plus "possibly X" for existing links.
8. **Line label by total time**, plus per-word uncertainty (measured; browser lane). Done (2026-12-30): AMI line accuracy 92.8% against 86.9%. The word rule stays per-turn (unioning would change 11 of about 68,000 words). Of the reasons, overlap is computed but not shown (maintainer decision: 6 to 13% of words marked, about 1 in 6 wrong); handoff, inferred and unsupported are shown (0.7%, about half wrong). Numbers in `docs/speaker-eval.md`.
9. **In-recording merge suggestions** (browser lane).
10. **Console UX** (browser lane).

Deferred:
- small-fragment ranking (R7);
- channel mismatch (R8);
- overlap-masked enrollment (measured: no matching gain);
- AS-norm and calibration;
- model trials (Nemotron, community-1, WeSpeaker);
- a stored word-level table.

## Testing strategy

- **Integration tests per slice** against test Postgres.
  - The Fable UX scenarios become regression tests: the Bug A margin is restored, and in Bug B, Bob beats Voice 3.
  - Every correction path in slice 1, chained merges, trash and restore, and restart from Transcribe and from Diarize.
  - Repeat confirms, sample deletion, clear and undo in slice 2.
  - Two sessions paused between scoring and writing, plus duplicate Celery delivery, in slice 3.
  - Self-exclusion on the subsequent writes of the same pass, in slice 4.
- **Contract tests**: merge chains stay at depth 1, and embeddings are repointed on merge.
- **The harness**, before and after, for slices 1, 3, 6, 8 and 9, each measured on its own and cumulatively.
  - On populated legacy rosters: correction cascades, a singleton start, mixed old and new clustering.
  - Reported: false identities per attributed hour, abstentions, duplicates and actions.
- **Slice 6**:
  - parity references regenerated on maintainer GPU and Gate A;
  - contract tests for the defaults and the config hash;
  - an explicit environment override is tested;
  - the effective step is read from the inference object.
- **The browser lane** from slice 8 on.
- **CI**: ruff, mypy, the full pytest suite and the frontend checks.

## Rollout / risks / open questions

- **Slice 1 changes matching results on deploy** for rosters with corrections, or with legacy proposal-tier links (which is the intent).
  - A profile with every sample invalid drops out of the roster, so the speakers page needs to show "no voiceprint".
  - Legacy links may lose samples that were in fact correct. The person can recover them by confirming.
- **Slice 5 removes label rulings on a Diarize restart.** This is honest but costs work, and the dialog already warns about label risk. **Ben decides** whether that is acceptable, or whether rulings should carry forward when turn membership is unchanged (more work).
- **Slice 6 changes every new run's diarization.** It needs Ben's go and a release note, and a real quiet recording should be tested if one exists.
- **Open: segment and word-range corrections.** When most of a label's speech has been reassigned to someone else, should the label's sample stop counting (a purity rule)? v1 says no. Revisit with harness data.
- **Open: removing the `undo.py` sample deletion** (decided in slice 2).
- **Exemplar growth.** Each confirmed recording adds one sample. Cap or sample later if it is measured to matter.

## Measurements

Slices 1 to 4, harness replay (fidelity gate 0 mismatches on AMI shipped 155
labels, AMI upstream 92, LibriSpeech clean 167), 30 random processing orders,
means, before -> after:

| Set | Duplicates | Wrong identities | Precision by time | Speech left for review |
|---|---|---|---|---|
| AMI, shipped clustering | 3.7 -> 0.2 | 3.3 -> 3.0 | 0.948 -> 0.947 | 2.3% -> 14.5% |
| AMI, upstream clustering | 0.4 -> 0.0 | 0 -> 0 | 1.000 -> 1.000 | 1.9% -> 1.9% |
| LibriSpeech clean (upstream) | 0 -> 0 | 0 -> 0 | 1.000 -> 1.000 | 0.2% -> 0.2% |
| LibriSpeech mixed channels (upstream) | 10.3 -> 4.5 | 14.4 -> 9.4 | 0.875 -> 0.914 | 0.4% -> 6.9% |

Duplicates mostly become labels left for review. Wrong identities on AMI with
the shipped clustering stay high (22 of 30 orders have one): that is the
clustering override, slice 6.

## Review notes

Plan consult (High): codex `gpt-6.2-sol` and glm `z-ai/glm-5.3`, 2 of 2 voices.

- **Restart from Diarize keeps label rulings and samples** while labels shift (codex). Verified in `ingest/service.py:1643` and the `restart_impact` docstring. GLM assumed restart voids every ruling, which is only true from Transcribe. Adopted as slice 5, before the clustering change.
- **Undo and clear use "has a sample" as enrollment proof** (codex). Verified at `undo.py:266` and `clear_ruling.py:176`. Adopted: provenance becomes explicit before slice 2 writes samples for existing people.
- **Double counting one recording** (codex). Adopted: dedup per (run, label, canonical speaker).
- **Legacy proposal-tier links pass a validity filter based only on rulings** (codex), and the auto-enroll create-versus-link policy was unclear (glm). Adopted: an evidence-based trust rule; links still show and wait for a confirm; creation stays when no candidate passes, so an empty roster still bootstraps.
- **Segment and word-range rulings** (glm, and codex in point 7). Both agree they shouldn't teach a whole centroid. Decided: label grain is authoritative; a purity rule is an open question.
- **Chained merges** (glm). Codex points out that merges flatten chains to depth 1 (`roster.py:516`). Adopted: a test plus a contract test.
- **Harness before the fixes** (both). Adopted as slice 0 with a fidelity gate. To respect Ben's "start fixing", it runs in parallel with slice 1, and slices 1 to 4 are measured with the already fidelity-checked analysis replay in the meantime.
- **Propagation can't override AUTO_ENROLL precedence** (codex). Adopted: v1 resolves unresolved labels and shows "possibly X" for existing links.
- **A race between scoring and writing** (codex), and between merge suggestions and corrections (glm). Adopted: one roster advisory lock with re-checks; interleaving tests.
- **Quiet-recording risk** (glm), and a held-out lane (codex). Adopted into the slice 6 acceptance criterion.
- **Word storage.** Both prefer a derived table to JSONB; codex says keep the projection until profiling shows a need. Adopted: projection now, a table only if needed.
- **Split on the `undo.py` deletion.** GLM says drop it, since read-time validity is reversible. Codex says keep the deletion on revoke. Held in slice 1, and decided in slice 2 once provenance no longer depends on samples.
- **A matched Descript comparison is needed before claiming parity** (codex). Noted; this plan claims only measured improvements.

## Completion notes

2026-12-31. Verified against main after #931.

- **Slices**: 0 to 10 merged (#915 to #918, #923 to #930). Slice 10 also
  added voice samples with Remove on a speaker's page (#930).
- **Scenarios**: 22 of 23 have passing tests. One rests on measured
  evidence: the clustering defaults, now recorded in `docs/speaker-eval.md`.
  The first close-out found one gap, a segment-scope confirm writing no
  sample, and #931 added its test.
- **Weaker coverage, accepted**:
  - The restart warning's "and its sample" clause has no test.
  - The line-by-total-time rule is tested at the function level, not
    through the diarize stage's write.
  - The merge-chain depth check is an integration test, not a contract test.
  - The roster lock (slice 3) was deferred with its reason, so its planned
    interleaving tests became the existing pass-lock tests.
- **Changed from the plan, by maintainer decision**:
  - Merge lives on a speaker's page, and the speakers list links to it.
  - "Name the voices" is a rail group plus a phone banner, not a block above
    the transcript.
  - Overlapped words are computed but not shown.
- **Drift, kept**:
  - Migration 0077 and a 60 s propagation task (#925).
  - A saved voice is no longer offered as its own match (#927).
  - A preset merge target for an unnamed sound-alike (#928).
  - Four word-doubt reasons (#926).
  - `PYANNOTE_SEGMENTATION_STEP` is no longer read (#923).
  - Voice samples on a speaker's page (#930).
- **Found by the release browser lane, fixed in #933**: a recording opened
  in the editor could not be emptied from the trash for up to 30 minutes.
- **Spec files**: none (no living spec declared).
- **Follow-ups**: segment and word-range purity (open question), exemplar
  growth, and the deferred list above.
