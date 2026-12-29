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
| `run` | `media/<subset>/*.wav`, model services | `runs/<tag>/*.json` | One diarize call per recording, then one embedding per turn, through the production HTTP clients. Skips recordings already done. |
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
  runs/<tag>/<recording>.json      turns, embeddings, embedding space, timings
  downloads/
```

Run files written before the `embedding_space` field existed are read as
`titanet-large-v2`.

## Tests

`tests/unit/test_speaker_eval_scoring.py` pins DER, label truth, the
cross-recording bookkeeping, operator actions, the replay on hand-built
embeddings, and the fidelity URL guard. It needs no network, GPU, database or
corpus.

See also: [interpreting diarization](interpreting-diarization.md),
[quality gates](quality-gates.md), [benchmark](benchmark.md).
