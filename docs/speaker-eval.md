# Speaker-matching evaluation

`tools/speaker_eval` measures how well Voxint separates speakers inside a
recording and recognises them across recordings, on public data. It is a
maintainer tool: it never ships, and nothing it downloads is committed. Data
sources and licences: [`tools/speaker_eval/README.md`](../tools/speaker_eval/README.md).

The cross-recording numbers come from a replay that calls the production
matcher (`voxint.speakers.matching`) and the auto-enrollment decision
(`voxint.speakers.auto_enroll`) over cached per-turn embeddings. A change to
matching code changes the replay with it. A fidelity gate checks the replay
against the real database path; run it before trusting a number.

## Quickstart

```bash
export VOXINT_SPEAKER_EVAL_DIR=~/speaker-eval      # any scratch directory

uv run python -m tools.speaker_eval fetch-ami          # about 2 GB
uv run python -m tools.speaker_eval fetch-librispeech  # about 350 MB
uv run python -m tools.speaker_eval synth-libri        # needs ffmpeg

uv run python -m tools.speaker_eval run --subset ami \
    --diarizer-url http://127.0.0.1:PORT --embedder-url http://127.0.0.1:PORT

uv run python -m tools.speaker_eval der --tag ami
uv run python -m tools.speaker_eval match --tag ami --shuffles 30
uv run python -m tools.speaker_eval fidelity --tag ami \
    --database-url postgresql+psycopg://USER:PASS@127.0.0.1:PORT/speaker_eval_test
```

## Subcommands

| Subcommand | Reads | Writes | Notes |
|---|---|---|---|
| `fetch-ami` | network | `media/ami/*.wav`, `refs/ami/*.rttm`, `refs/ami/*.uem` | `--meetings` limits it to some meeting ids. Skips files already present. |
| `fetch-librispeech` | network | `downloads/librispeech/LibriSpeech/test-clean/` | Unpacks with tarfile's `data` filter. |
| `synth-libri` | LibriSpeech `test-clean` | `media/libri_clean/`, `media/libri_mixed/`, `refs/libri_*/`, `refs/libri_manifest.json` | Seeded: the same release gives the same 54 conversations. `--source` points at another copy. |
| `synth-2spk` | LibriSpeech `dev-clean` (`--source`) | `media/libri2spk/`, `refs/libri2spk/*.rttm`, `refs/libri2spk/*.words.json`, `refs/libri2spk_manifest.json` | Seeded: 24 two-speaker conversations of about 3 minutes, whole utterances only, so each reference turn keeps its words. |
| `run` | `media/<subset>/*.wav`, model services | `runs/<tag>/*.json` | One diarize call per recording, then one embedding per turn, through the production HTTP clients. Skips recordings already done. |
| `transcribe` | `media/<subset>/*.wav`, a whisper service | `transcripts/<subset>/*.json` | One transcribe call per recording through the production client; words are split per segment as the transcribe stage splits them. `--asr-url` or `VOXINT_SPEAKER_EVAL_ASR_URL`. |
| `lines` | `runs/<tag>`, `transcripts/<subset>`, `refs/<subset>` | stdout, `--json` | Line speakers under the shipped and the old rule, word speakers and the uncertain words. `--tune` names the tuning half by recording prefix; `--grid` sweeps the thresholds. |
| `cuts` | `runs/<tag>`, `transcripts/<subset>`, `refs/<subset>` | stdout, `--json`, `--seglst-dir` | Lines cut at every change of speaker, under the shipped rule and its variants, against today's whole lines. `--slack N` sets how many words a cut may miss a reference change by. `--seglst-dir DIR` writes each policy's words, and the reference words when the subset has them, as SegLST for MeetEval. |
| `ami-words` | the unpacked AMI manual annotations (`--annotations`) | `refs/ami/*.words.json` | One row per reference word, with its speaker and time. |
| `word-times` | `transcripts/<subset>`, `refs/<subset>/*.words.json` | stdout, `--json` | Whisper word times against reference word times. Refuses references that are whole turns rather than single words (it needs AMI's). |
| `der` | `runs/<tag>`, `refs/<subset>` | stdout, `--json` | Within-recording diarization. |
| `match` | `runs/<tag>`, `refs/<subset>` | stdout, `--json` | Cross-recording identification. `--gate KEY=VALUE` overrides a `MatchingGates` field; `--shuffles N --seed S` adds N random processing orders. |
| `fidelity` | `runs/<tag>`, a disposable Postgres | stdout | Exits 0 on pass, 1 on a mismatch, 2 on a refused URL. `--limit N` checks the first N recordings; `--keep` leaves the database behind. |

A *tag* names one set of runs. The part before `@` is the subset whose
references score it, so `ami@upstream` is scored against `refs/ami`. Use the
suffix for a variant, such as a pyannote container started with other
clustering settings.

Gates default to `MatchingGates()`, which mirrors the shipped settings
defaults. The replay does not read `.env` or `Settings`.

### Model services

`run` needs a pyannote and a titanet service, given by `--diarizer-url` and
`--embedder-url` or by `VOXINT_SPEAKER_EVAL_DIARIZER_URL` and
`VOXINT_SPEAKER_EVAL_EMBEDDER_URL`. The services resolve paths against their
own media root, so they must see `WORKDIR/media` (or `--media-root`) as that
root: start eval copies of the service images with it mounted read-only. Do not
point `run` at a live stack. Its services only read the live media root, and a
long batch would hold the live GPU queue.

The pipeline normalises media to 16 kHz mono before diarizing. AMI Mix-Headset
and the synthetic sets are already 16 kHz mono, so `run` sends the files as
they are.

## Metrics

### Diarization (`der`)

| Figure | Definition |
|---|---|
| DER | Frame-level (10 ms) miss + false alarm + confusion over reference speech, with an optimal one-to-one label mapping. No collar; overlapped speech is scored once per speaker. Inside the UEM region when there is one. This is the protocol behind the pyannote 3.1 model card's AMI figure. |
| Forgiving DER | The same with frames within 0.25 s either side of each reference boundary removed (`--collar`), and overlapped frames skipped. |
| Labels, extra, missing, impure | Per recording, on labels with 10 s or more: labels beyond one per reference speaker (over-split), reference speakers with 10 s or more and no label (under-split), labels under 80% purity. |
| Turn time | Share of turn time that is eligible for matching, skipped by the embedder (`too_short`, `low_snr`), or over the overlap ratio gate. |

Corpus DER sums error seconds over recordings; it is not a mean of rates.

#### Clustering defaults: the measurement behind them

Voxint 0.56.0 moved the diarizer's clustering from threshold 0.55 and minimum
cluster size 10 to the values pyannote tuned for speaker-diarization-3.1
(threshold 0.7045654963945799, minimum cluster size 12). Measured with this
harness:

| Check | 0.55 / 10 | 0.7046 / 12 |
|---|---|---|
| Corpus DER, 16 AMI meetings | 38.2% | 19.4% |
| Single-speaker clips split into two or more voices (of 120) | 20 | 7 (5.8%) |
| Quiet recordings left with no speaker | none | none |

The committed CUDA diarize reference was re-exported with the new values.

### Cross-recording identification (`match`)

Each label's reference speaker (its *gold*) is the one that dominates the
label's single-speaker frames. The replay processes recordings in name order
on an empty roster, and a simulated operator names each new "Voice N" after
the gold of the label that created it.

| Figure | Definition |
|---|---|
| Identification | A label shown under an existing roster speaker: a grounded proposal, or an auto-enrollment link. |
| Precision | Share of identifications that name the right person, by speech time and by label. |
| Recall | Share of labels whose person already had a roster speaker that were identified correctly. The grounded figure counts only grounded labels, which need no review. |
| Wrong identities | Identifications that name the wrong person. |
| False identities per attributed hour | Wrong identities divided by the hours of speech in identified labels. |
| Duplicates | New roster speakers created for someone who already had one, before or earlier in the same recording. |
| Unresolved | Labels left for the operator (no grounded proposal and below the auto-enrollment floors). |
| Operator actions | One name per person, one merge per duplicate, one reassign per wrong identity, one confirm per correct auto-link, one assign per unresolved label of 5 s or more. Unresolved labels under 5 s are reported but not counted. |

Results depend on processing order, so report `--shuffles` spread next to the
name-order figures when a change could alter roster growth.

### Line and word speakers (`lines`)

Labels map to reference speakers by the DER scorer's one-to-one assignment. A
line or word is right when its label maps to a reference speaker who talks
longest inside it (ties all count). Lines and words are kept when their
midpoint is inside the UEM region.

| Figure | Definition |
|---|---|
| Line speaker, new and old | Share of lines (and of line time) that are right under `line_label` (the label with the most time in the line, its turns unioned) and under the rule before it (the single longest turn). `changed` counts the lines the two rules disagree on, and which rule was right. |
| Labels that own a line | Labels with 10 s or more of turns that own at least one line under each rule. |
| Word error | Share of words whose projected speaker (the production projection on an unruled run) is wrong. `clean` words have one reference speaker within the collar either side. |
| Flagged, flagged error, unflagged error, recall | For the reasons in `--show`: the share of words flagged, the error rate among flagged and unflagged words, and the share of wrong words that are flagged. Per reason: words and wrong words. |
| Union rule differs | Words where unioning a label's turns would change the word's speaker. |

`--tune` splits the meetings into a tuning half and a check half: set
thresholds on the first, then read the second.

#### Uncertain words: the measurement behind the defaults

AMI test, 16 meetings, whisper large-v2 (batched) and the shipped clustering,
tuned on EN2002 and ES2004 and checked on IS1009 and TS3003:

- **Line speaker**: 92.8% of 996 lines right under the new rule against 86.9%
  under the old one (92.9% against 86.4% by time). No meeting got worse. Of the
  98 lines the rules disagree on, the new rule is right on 76 and the old one on
  18. Labels with 10 s or more that own a line: 69 of 81 against 72.
- **Word rule**: unioning turns would change 11 words of about 68,000, so the
  per-word rule stays the single longest turn.
- **Reasons**: on the check half, `overlap` flags 5.7% of words (12.9% on the
  crosstalk-heavy tuning half) and 16.6% of them are wrong, against a 2.8%
  word error rate. The other three reasons together flag 0.7% of words and
  about half of them are wrong. The overlap share (0.1 to 0.95) barely moved
  either figure. The handoff margin compares the two leading voices; from 0.2
  to 0.5 it kept the shown reasons near half wrong; above that it adds marks,
  fewer of which have the wrong speaker. The editor shows only
  `handoff`, `inferred` and `unsupported`; the maintainer chose fewer, likelier
  marks over catching more errors.

### Per-speaker lines (`cuts`)

Each policy renders the lines the editor would show: today's whole lines, each
under its segment label (`parent`), or lines cut by `voice_cut_indices`. Cuts
go through `derive_children` as the product applies them, so a line the
product cannot split stays whole, and each piece is shown under the label
`piece_voice.piece_labels` credits it to on an unruled run. Every policy is
scored on the same words, inside the UEM and spoken by a reference speaker,
with one label mapping per meeting computed from the turns.

| Policy | Cuts at a change of speaker unless |
|---|---|
| `shipped` | either word is flagged `handoff`, `inferred` or `unsupported` |
| `no_overlap` | either word carries any doubt, `overlap` included |
| `smooth` | as `shipped`, then every piece under 2 words or 0.5 s joins the piece before it |
| `shipped_punct1`, `shipped_punct2` | as `shipped`, then each cut that does not follow a sentence end (`.`, `?`, `!`) moves to the nearest one within 1 or 2 words; ties go earlier, and two cuts that land together become one |

| Figure | Definition |
|---|---|
| Wrong words | Share of words whose shown speaker does not map to a reference speaker talking longest in the word. Per reference speaker, the share right (recall); the worst one is reported. |
| Lines, mixed | Lines inside the UEM, per minute, and the share holding words of more than one reference speaker. A line with no word timings is not counted, in any policy. |
| Replies owned | Runs of 1 to 3 words by one reference speaker between other speakers, shown wholly under that speaker. Runs are formed over words with a single reference speaker, so silence and shared words between them are skipped. The same is also reported for runs of up to 6 words, the longest reply `synth-2spk` generates. |
| Cut precision, recall | A cut matches a reference change between two adjacent words of the same segment when it falls within `--slack` words of it (default 1). Matching is one to one and maximal. Positions, not times, so a pause between two words does not count against a correct cut. |
| Unmapped side | Cuts with a label on one side that maps to no reference speaker: the kind auto-enroll can later show as one person on both sides. |
| No line | Labels and reference speakers with 10 s or more of speech that own no line. |

#### Per-speaker lines: the measurement behind the rule

AMI test, 16 meetings, 68,034 scored words, whisper large-v2 (batched), the
shipped clustering, slack 1, each piece under the product's own piece vote
(#935):

| Policy | Wrong words | Worst speaker | Lines per minute | Mixed lines | Replies owned | Cut precision | Change recall |
|---|---|---|---|---|---|---|---|
| `parent` (today) | 23.1% | 51.9% | 1.8 | 71.1% | 22.4% | | |
| `shipped` | 5.3% | 86.8% | 5.1 | 22.2% | 31.1% | 79.9% | 62.0% |
| `no_overlap` | 13.7% | 72.6% | 3.5 | 42.2% | 22.7% | 89.7% | 35.7% |
| `smooth` | 5.4% | 86.8% | 4.8 | 25.7% | 25.9% | 82.2% | 58.5% |

Every policy beats `parent` for every reference speaker and in every meeting.
Blocking cuts at overlapped words leaves more than twice the wrong words for 10
points of precision, so `overlap` does not block a cut. Smoothing changes the
error rate by 0.1 points and loses a sixth of the replies, so the shipped rule
has no minimum piece length. The maintainer chose both trades, with a cut
precision floor of 0.78: a wrong cut shows as an extra short line, which one
join removes. Labels with 10 s or more and no line: 12 today, 2 under
`shipped`. 127 cuts inside the UEM have an unmapped label on one side. At slack
0 the shipped precision is 72.4%, and at slack 2, 81.7%.

The first run of this table used a harness copy of the vote (the label with the
most word time in the piece). The product's vote (each word's best turn, by
intersection) leaves 31 fewer wrong words (5.4% to 5.3%), moves the worst
speaker from 87.6% to 86.8% and replies from 31.3% to 31.1%. Cuts and precision do not change.

#### Two-speaker set (`libri2spk`)

`synth-2spk` builds 24 conversations of about 3 minutes (80 minutes, 146 MB)
from 22 LibriSpeech `dev-clean` speakers, held out from the `test-clean`
speakers the matching harness uses. Two speakers take turns of one or two
whole utterances with 0.05 to 0.4 s between them; about a third of turns get a
short reply (at most 6 words) from the other speaker, and a tenth of speaker
changes overlap by 0.1 to 0.3 s. It is read speech with no noise, so it checks
the rule outside AMI's domain rather than stressing it. Diarization DER is 8.3%
(forgiving 4.9%); 22 of 24 recordings get exactly two voices.

Batched Whisper makes long lines here (about 25 s each), so 90% of today's
lines hold both speakers. 13,175 scored words, slack 1:

| Policy | Wrong words | Worst speaker | Lines per minute | Mixed lines | Replies owned | Cut precision | Change recall |
|---|---|---|---|---|---|---|---|
| `parent` (today) | 32.1% | 20.6% | 2.3 | 89.8% | 25.8% | | |
| `shipped` | 5.8% | 71.9% | 7.9 | 13.9% | 58.1% | 97.0% | 78.0% |
| `no_overlap` | 8.1% | 71.9% | 7.4 | 18.6% | 54.8% | 96.8% | 71.9% |
| `smooth` | 5.8% | 71.9% | 7.8 | 14.8% | 51.6% | 97.2% | 76.9% |

The shipped rule's cut precision (97.0%) clears the 0.78 floor with room to
spare, and every policy beats
`parent` for every speaker and in every conversation. The worst speaker is one
voice that diarization confuses with its partner in both its conversations
(DER 13% and 22%); cuts cannot repair that. The generator's replies run up to 6 words, and only 31 runs of 1
to 3 words occur, so that column is noisy. `cuts` also counts replies of up to
6 words: 126 here, 62.7% owned under `shipped` against 27.0% today (AMI: 936,
41.0% against 23.7%).

#### Reference word times

`ami-words --annotations DIR` writes `refs/ami/<meeting>.words.json` from the
AMI manual annotations 1.6.2 (one row per word, with its time and speaker).
`word-times --subset ami` aligns the transcripts to those words (exact text
matches in runs of 3 or more words; 56,828 pairs) and reports Whisper's offset. A word starts a new speaker's turn when the
reference word before it (by start time) is another speaker's and ends before
it starts, so overlapped words and backchannels inside someone else's turn do
not count:

| Words | Median start offset | 90th percentile |
|---|---|---|
| All matched words | 0.04 s | 0.28 s |
| First word of a new speaker's turn (1,338) | 0.11 s | 0.80 s |

The median reference word lasts 0.22 s. Most Whisper words land within one word
of their reference time, so a slack of 1 word is a fair tolerance. Words that start a
new turn are timed worse: a tenth are off by more than three and a half words'
time. That is where forced alignment would help, and it matches the 7.5
points of precision between slack 0 and slack 1 on AMI.

#### Sentence-end nudge

Moving a cut to a nearby sentence end, slack 1:

| Set | Policy | Wrong words | Replies owned | Cut precision |
|---|---|---|---|---|
| AMI | `shipped` | 3,639 | 31.1% | 79.9% |
| AMI | `shipped_punct1` | 3,649 | 29.9% | 80.5% |
| AMI | `shipped_punct2` | 3,634 | 29.1% | 81.6% |
| `libri2spk` | `shipped` | 758 | 58.1% | 97.0% |
| `libri2spk` | `shipped_punct1` | 753 | 54.8% | 97.0% |
| `libri2spk` | `shipped_punct2` | 761 | 48.4% | 96.8% |

Reach 2 passes on AMI (1.8 points more precision, 5 fewer wrong words) and
fails on `libri2spk` (0.3 points less precision, 3 more wrong words). Reach 1
adds 10 wrong words on AMI and leaves `libri2spk` precision flat. Both lose
short replies. The nudge is not adopted. At slack 0 it does help
(AMI 72.4% to 74.1%, `libri2spk` 93.6% to 95.6% at reach 2): it fixes cuts
that are one word off, which slack 1 already forgives.

#### tcpWER

MeetEval's time-constrained, speaker-attributed WER scores the same lines
against the reference words. `cuts --seglst-dir DIR` writes each policy's words
(`DIR/<policy>.json`, one row per word under its line's speaker, lowercased and
without punctuation) and, when the subset has reference words, `DIR/ref.json`.
The policy files then hold only the recordings with reference words, so no
session is scored against a reference it lacks; with none, an old `ref.json`
is removed. A line with no voice gets a speaker id of its own, so voiceless
lines do not pool into one stream that tcpWER could map to a real speaker.
MeetEval is not a dependency; run it ephemerally:

```bash
uv run --no-project --with meeteval==0.4.3 --with simplejson meeteval-wer tcpwer -r DIR/ref.json -h DIR/shipped.json --collar 5
```

It writes `DIR/shipped_tcpwer.json`. Collar 5 s, MeetEval 0.4.3. `tcorcwer`
in place of `tcpwer` ignores who spoke, which shows how much of the error is
transcription rather than attribution:

| Policy | AMI tcpWER | `libri2spk` tcpWER |
|---|---|---|
| `parent` (today) | 64.3% | 66.0% |
| `shipped` | 39.5% | 18.8% |
| `no_overlap` | 51.2% | 22.6% |
| `smooth` | 39.5% | 18.8% |
| `shipped_punct1` | 39.3% | 18.5% |
| `shipped_punct2` | 39.2% | 18.5% |
| `shipped`, speakers ignored (tcORC-WER) | 29.7% | 9.9% |

On AMI the transcription error is high because Whisper drops overlapped speech
and backchannels: about 22,000 of the 89,643 reference words are deleted even
with speakers ignored. The nudge lowers tcpWER by 0.1 to 0.3 points on both
sets; it stays out because its gate is cut precision and wrong words.

## Fidelity gate

`fidelity` seeds each cached run into a fresh database as a completed run with
its turns, then runs, recording by recording, what the pipeline runs:
`evaluate_run`, `replace_run_proposals` and `replace_run_match_candidates`,
commit, then `auto_enroll_run`, commit. Each label's `label_states` resolution
and speaker, with speakers numbered by first appearance, must equal the
replay's. One difference fails the gate.

⚠ The database named in `--database-url` is dropped and re-created, then
dropped at the end. The tool refuses a database name without `test` and any
URL without an explicit port or on port 5432, and any URL whose query
sets `dbname`, `port`, `host`, `hostaddr` or `service` (libpq would let those
override the checked values). Give it a name of its own, such
as `speaker_eval_test`, rather than a database another test run may be using.

What the replay calls in production code, and what it mirrors:

| Step | Source |
|---|---|
| Turn eligibility | `matching.eligible_vectors_from_turns` (the pure core of `eligible_label_vectors`) |
| Label centroid | `matching.label_centroid` |
| Proposal and grounded decision | `matching.decide_label` (the per-label core of `evaluate_run`) |
| Roster centroid | `matching.speaker_centroid` (the pure core of `roster_centroids`) |
| Link or create | `auto_enroll._cosine_match` |
| Which labels auto-enrollment opens, their order, its eligibility floors, "no match creates a speaker" | Mirrored in `tools/speaker_eval/replay.py`; covered by the gate |
| Float32 storage of turn embeddings and samples | Mirrored by rounding to float32 |

When a change edits the mirrored parts of `auto_enroll_run`, update the replay
in the same change and re-run the gate.

## Layout

```text
WORKDIR/
  media/<subset>/<recording>.wav
  refs/<subset>/<recording>.rttm   (+ .uem for AMI)
  refs/libri_manifest.json         speakers and channel per synthetic conversation
  refs/<subset>/<rec>.words.json   reference words (SegLST): AMI per word, libri2spk per turn
  runs/<tag>/<recording>.json      turns, embeddings, embedding space, timings
  transcripts/<subset>/<recording>.json  whisper segments with their words
  downloads/
```

Run files written before the `embedding_space` field existed are read as
`titanet-large-v2`.

## Tests

`tests/unit/test_speaker_eval_scoring.py` pins DER, label truth, the
cross-recording bookkeeping, operator actions, the replay on hand-built
embeddings, the per-speaker line scores and exported lines, the sentence-end
nudge, the two-speaker script, and the fidelity URL guard. It needs no network, GPU, database or
corpus.

See also: [interpreting diarization](interpreting-diarization.md),
[quality gates](quality-gates.md), [benchmark](benchmark.md).
