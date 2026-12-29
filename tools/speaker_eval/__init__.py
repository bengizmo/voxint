"""Speaker-matching evaluation harness (maintainer tool, never shipped to users).

Measures within-recording diarization (DER) and cross-recording speaker
identification on public corpora by replaying Voxint's production matcher
(``voxint.speakers.matching``) and auto-enrollment decision
(``voxint.speakers.auto_enroll``) over cached per-turn embeddings. A fidelity
gate runs the real database path on a disposable Postgres and requires the
replay to reproduce it label for label.

Run ``uv run python -m tools.speaker_eval --help``; the method and the metric
definitions are in ``docs/speaker-eval.md``.
"""
