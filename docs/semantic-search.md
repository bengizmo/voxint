# Transcript semantic search

Voxint indexes finished transcripts so you can find a passage by meaning, not
only by exact words. This page is the operator and maintainer reference: what the
index is, how to build or refresh it, and the one requirement it has on a
native (no-Docker) install. For the internal design, see the embedding-spine
section of [architecture.md](architecture.md#transcript-semantic-search-the-embedding-spine-issue-121).

## What it is

Exact full-text search finds a passage only when you already know a word in it.
Semantic search embeds each finished transcript into vectors and ranks passages
by similarity, so a query like "who paid for the repairs" can surface a passage
that never uses those words. The embedding runs in-process on sha-pinned MiniLM
ONNX weights baked into the app image: no LLM, no network egress, no external
cost, and nothing leaves the machine.

## Searching by meaning

Ranked meaning search runs from the header **Search** box (the command palette,
`GET /palette/passages`), which calls the same `search_passages` query the old
`/search` page used; `/search` itself now redirects to Explore. It reads the
embedding index and returns a finite top list of passages from across every
transcript, each with the run, the speaker, the start time, and a link that opens
the transcript scrolled to that passage. Exact word lookup is Explore's
concordance (and the `/runs` transcript filter); Explore also reads the index for
its meaning map and similar passages.

Explore's concordance is Postgres full-text search with the `english`
dictionary: stemmed, relevance-ordered, and blind to stop words. When a query
is made only of stop words (`the`, `I had`), when a single quoted phrase holds
one, or when a phrase of two or more words finds nothing, it switches to an exact
phrase match (the query's words in order, whole words, any spacing or
punctuation between them) over each line's effective text, and the page says
so. Queries using the search syntax outside one quoted phrase (`-word`, `or`,
more than one quoted part) never switch. The zero-hit retry costs one
regular-expression scan of the lines in scope, about 0.2 s per 200,000 lines on
maintainer hardware, on top of the word search. The exact-phrase-only path is a regular-expression scan with no
index behind it, so it stops at 2,000 matching lines (`PHRASE_SCAN_CAP` in
`src/voxint/api/explore_query.py`). Each row's hit is the exact phrase when the
line contains it, otherwise the run of neighbouring full-text matches, with up
to eight words of context cut from the whole line on each side.

A Meaning query fuses three signals over the index in one snapshot:

- a **vector** arm, the cosine nearest passages to the query's own embedding, so
  a paraphrase finds the passage even when the words differ;
- a **lexical** arm, a language-neutral full-text match, so a passage in any
  language stays findable by its own words; and
- an **exact-quote** arm: any `"quoted phrase"` in the query is matched
  literally and floated to the top, so a phrase you remember verbatim wins over a
  near paraphrase. A phrase written `-"like this"` is an exclusion and is not
  promoted.

The vector and lexical arms are combined with reciprocal rank fusion, and one
recording cannot flood the results because passages are capped per run. Meaning
search has no "older" pager: it is a ranked answer, not a chronological feed.

## More like this passage

Every concordance row on the Explore page has a **More like this** button
(the `≈` icon). It expands a panel of the passages closest in meaning to that
row's segment, each with the recording, the speaker, the time, and a link into
the transcript. Use it to chase a theme: find one good quote by keyword, then
let the index surface where else the corpus talks the same way.

How it resolves: the segment's effective text (the operator's correction when
one exists, otherwise the enhanced or raw transcript) is embedded at request
time with the same in-process MiniLM path a Meaning query uses, then ranked by
exact cosine distance over the index. A very short segment (under 15 words) is
too little text for a reliable vector, so the stored vector of its surrounding
paragraph stands in. The originating paragraph is excluded from the results,
other passages from the same recording are kept but capped at two, and at most
ten passages are shown. No similarity score is displayed: the distance is not a
calibrated relevance scale, and showing one would imply a precision the model
does not have.

## The meaning map

The Explore page also has a collapsible **meaning map**: every indexed passage
becomes one dot, placed so that passages using similar language sit near each
other. Dots are colored by recording. Hover shows the passage; clicking selects
it and shows a transcript link below the map.

The layout is a 2D projection (PCA over the stored MiniLM vectors) computed on
first view and cached as a corpus-analysis artifact; it recomputes when the
indexed corpus changes. Read it as an orientation aid, not a measurement:
proximity suggests related wording, the axes have no fixed meaning, and adding
or re-processing recordings moves every dot. Corpora larger than 3,000 passages
are sampled evenly across recordings, and the map says so when it happens. A
corpus with fewer than five indexed passages shows an honest "not enough
passages yet" state instead of a misleading scatter of dots.

Both features read the same index and respect the same switches below: turning
semantic search off disables them, and an unindexed corpus reports itself as
still indexing rather than returning nothing.

## On by default

Two independent flags govern it, both default on. Set them per instance from
**Settings > Semantic search** (On / Off / use the installation setting for
each), or as the installation default through the environment. A stored setting
overrides the environment default and applies to the next run or query with no
restart.

| Flag | Default | Effect |
|---|---|---|
| `SEMANTIC_INDEX_ENABLED` | `true` | Turns the feature on. Off means no index is built or served. |
| `SEMANTIC_INDEX_AUTOGENERATE` | `true` | Embeds each run as it completes, so search covers new recordings with no manual step. Best-effort: the completed run is never affected, and if the enqueue does not go through, a background recovery pass re-dispatches the stranded job on its own (you can also run `voxint embed backfill` to index it at once). Requires `SEMANTIC_INDEX_ENABLED=true`. |

The defaults are set for the recommended Docker install, which always bakes the
weights. See the "Transcript semantic search" block in `.env.example` for the
environment form.

## Building the index by hand: `voxint embed backfill`

Autogenerate covers new runs. Use `voxint embed backfill` to index runs that
finished before the feature existed, to catch up after fetching the weights on a
native install, or to reindex after a bulk correction. It drives the same job
lane the worker uses, synchronously, so it needs no broker.

```bash
voxint embed backfill              # index every run whose index is missing or stale
voxint embed backfill --force      # reindex every completed run, stale or not
voxint embed backfill <run_id>     # (re)index a single run
```

A run is **stale** when its transcript changed since it was last indexed (a
whole-transcript content hash detects this). The default form indexes only
missing or stale runs, so re-running it is cheap.

Behavior worth knowing:

- It **refuses up front** (exit code 2) when the feature is disabled or the
  weights are absent, so you see the one fix instead of a failed job per run.
- A run with no resolvable transcript is a **per-run skip**, not a hard failure:
  a corpus sweep does not abort on one unindexable run.
- Exit code 1 means at least one job actually failed. Exit 0 means no attempted
  job failed. If an earlier run left an embedding job stranded in the queue,
  backfill adopts and runs that job instead of skipping it. It skips a run only
  when a job is actively running for it on a worker (let it finish, or cancel it
  from the run page) or when the run has no resolvable transcript, so those may
  still be unindexed.

## The weights requirement on native installs

The Docker app image bakes the MiniLM weights, so a Docker install has semantic
search working out of the box with no extra step. A native (no-Docker) install
never fetched that asset, so the weights may be absent. When they are:

- Autogenerate and the backfill CLI **skip honestly** rather than enqueuing jobs
  that cannot run. The finalize hook logs an actionable warning; the CLI exits 2
  with the fix.
- `scripts/native/voxint-native.sh doctor` reports a failing **Semantic search
  weights** check when the feature is on but the weights are missing.

To supply them, fetch `model.onnx` and `tokenizer.json` from the
`minilm-onnx-v1` release asset (their sha256s are pinned in
`src/voxint/embeddings/models/provenance.json`) and point the app at them:

```bash
export VOXINT_MINILM_ONNX_PATH=/path/to/model.onnx
export VOXINT_MINILM_TOKENIZER_PATH=/path/to/tokenizer.json
```

Then run `voxint embed backfill` to index the existing corpus.

## Correctness

The stored vectors are a numerics contract, like every other model output in
Voxint. The ONNX embedder is held to a measured equivalence gate
(`tests/parity/test_text_embedding.py`): each vector must match a reference
generated once in a throwaway sentence-transformers environment to within cosine
0.9999. The embedding space id (`minilm-multi-l12-onnx-fp32-mean-v1`) changes
only when the weights or the pooling change, and a change is a visible reindex,
never silent drift. A weights refresh publishes a new immutable asset release and
updates the provenance file, the Dockerfile sha ARGs, `release.yml`, and (when
the tokenizer hash changes) the `.gitleaks.toml` allowlist together.
