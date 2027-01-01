"""Command line for the speaker-eval harness.

Usage::

    uv run python -m tools.speaker_eval --workdir DIR fetch-ami
    uv run python -m tools.speaker_eval --workdir DIR fetch-librispeech
    uv run python -m tools.speaker_eval --workdir DIR synth-libri
    uv run python -m tools.speaker_eval --workdir DIR run --subset ami \\
        --diarizer-url URL --embedder-url URL
    uv run python -m tools.speaker_eval --workdir DIR der --tag ami
    uv run python -m tools.speaker_eval --workdir DIR match --tag ami --shuffles 30
    uv run python -m tools.speaker_eval --workdir DIR fidelity --tag ami \\
        --database-url postgresql+psycopg://USER:PASS@HOST:PORT/speaker_eval_test

See ``docs/speaker-eval.md``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tools.speaker_eval import data, scoring
from tools.speaker_eval.replay import replay

from voxint.adjudication.turns import HANDOFF_MARGIN, OVERLAP_SHARE, SHOWN_DOUBTS
from voxint.speakers.matching import MatchingGates

GATE_FIELDS = {f.name: f.type for f in dataclasses.fields(MatchingGates)}


def parse_gates(overrides: Sequence[str]) -> MatchingGates:
    """``MatchingGates`` defaults (the shipped settings defaults) plus KEY=VALUE overrides."""
    values: dict[str, Any] = {}
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or key not in GATE_FIELDS:
            raise SystemExit(f"--gate wants KEY=VALUE with KEY one of {sorted(GATE_FIELDS)}")
        values[key] = int(raw) if GATE_FIELDS[key] in (int, "int") else float(raw)
    return dataclasses.replace(MatchingGates(), **values)


def _finite(value: Any) -> Any:
    """Strict JSON: a non-finite float (a one-speaker roster's margin) becomes null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value


def _write_json(path: str | None, payload: Any) -> None:
    if path:
        Path(path).write_text(
            json.dumps(_finite(payload), indent=1, default=str, allow_nan=False)
        )
        print(f"wrote {path}")


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


# ---------------------------------------------------------------- subcommands


def cmd_fetch_ami(args: argparse.Namespace, workdir: Path) -> int:
    from tools.speaker_eval.fetch import AMI_TEST_MEETINGS, fetch_ami

    fetch_ami(workdir, tuple(args.meetings) if args.meetings else AMI_TEST_MEETINGS)
    return 0


def cmd_fetch_librispeech(args: argparse.Namespace, workdir: Path) -> int:
    from tools.speaker_eval.fetch import fetch_librispeech

    fetch_librispeech(workdir)
    return 0


def cmd_synth_libri(args: argparse.Namespace, workdir: Path) -> int:
    from tools.speaker_eval.synth import synthesise

    source = (
        Path(args.source)
        if args.source
        else workdir / "downloads" / "librispeech" / "LibriSpeech" / "test-clean"
    )
    if not source.is_dir():
        raise SystemExit(f"{source} not found; run fetch-librispeech or pass --source")
    synthesise(source, workdir)
    return 0


def cmd_synth_2spk(args: argparse.Namespace, workdir: Path) -> int:
    from tools.speaker_eval.synth2spk import synthesise_two_speaker

    source = Path(args.source)
    if not source.is_dir():
        raise SystemExit(f"{source} not found: pass a LibriSpeech dev-clean directory")
    synthesise_two_speaker(source, workdir)
    return 0


def cmd_run(args: argparse.Namespace, workdir: Path) -> int:
    from tools.speaker_eval.services import DIARIZER_URL_ENV, EMBEDDER_URL_ENV, run_subset

    diarizer = args.diarizer_url or os.environ.get(DIARIZER_URL_ENV)
    embedder = args.embedder_url or os.environ.get(EMBEDDER_URL_ENV)
    if not diarizer or not embedder:
        raise SystemExit(
            f"pass --diarizer-url and --embedder-url (or set {DIARIZER_URL_ENV} and "
            f"{EMBEDDER_URL_ENV})"
        )
    media_root = Path(args.media_root).resolve() if args.media_root else workdir / "media"
    done = run_subset(
        media_root=media_root,
        subset=args.subset,
        out_dir=data.runs_dir(workdir, args.tag or args.subset),
        diarizer_url=diarizer,
        embedder_url=embedder,
        timeout_seconds=args.timeout,
        max_speakers=args.max_speakers,
        num_speakers=args.num_speakers,
    )
    print(f"{done} recordings processed")
    return 0


def cmd_transcribe(args: argparse.Namespace, workdir: Path) -> int:
    from tools.speaker_eval.lines import ASR_URL_ENV, transcribe_subset

    asr = args.asr_url or os.environ.get(ASR_URL_ENV)
    if not asr:
        raise SystemExit(f"pass --asr-url (or set {ASR_URL_ENV})")
    media_root = Path(args.media_root).resolve() if args.media_root else workdir / "media"
    done = transcribe_subset(
        workdir=workdir,
        media_root=media_root,
        subset=args.subset,
        asr_url=asr,
        timeout_seconds=args.timeout,
    )
    print(f"{done} recordings transcribed")
    return 0


def cmd_lines(args: argparse.Namespace, workdir: Path) -> int:
    from tools.speaker_eval import lines

    tag = args.tag
    subset = data.subset_of(tag)
    shown = {lines.SpeakerDoubt(r) for r in args.show}
    total = lines.LineScore()
    groups: dict[str, list[lines.WordRow]] = defaultdict(list)
    per_meeting: list[dict[str, Any]] = []
    for rec in _recordings(workdir, tag):
        segments = lines.load_transcript(workdir, subset, rec)
        if segments is None:
            print(f"{rec}: no transcript, skipped")
            continue
        run = data.load_run(workdir, tag, rec)
        ref, uem = data.load_reference(workdir, subset, rec)
        turns = tuple(
            lines.TurnResult(t.start_seconds, t.end_seconds, t.label) for t in run.turns
        )
        score, rows = lines.score_recording(turns, segments, ref, uem, collar=args.collar)
        total.add(score)
        group = "tune" if any(rec.startswith(p) for p in args.tune) else "check"
        groups[group].extend(rows)
        per_meeting.append({"recording": rec, "group": group, **dataclasses.asdict(score)})
        print(
            f"{rec:10s} lines={score.lines:4d} new={score.correct_new / max(score.lines, 1):.3f} "
            f"old={score.correct_old / max(score.lines, 1):.3f} changed={score.changed:3d} "
            f"(new right {score.changed_new_right}, old right {score.changed_old_right})"
        )
    n = max(total.lines, 1)
    print(
        f"\nlines {total.lines} (no reference speech {total.no_reference}): "
        f"new {_pct(total.correct_new / n)} old {_pct(total.correct_old / n)}; "
        f"by time new {_pct(total.seconds_new / max(total.seconds, 1e-9))} "
        f"old {_pct(total.seconds_old / max(total.seconds, 1e-9))}; "
        f"changed {total.changed} (new right {total.changed_new_right}, "
        f"old right {total.changed_old_right})"
    )
    print(
        f"labels with 10 s or more: {total.material_labels}; own a line: new "
        f"{total.material_with_lines_new} old {total.material_with_lines_old}; "
        f"own one under the old rule only: {total.material_lost}"
    )
    out: dict[str, Any] = {"lines": dataclasses.asdict(total), "per_meeting": per_meeting}
    for group, rows in sorted(groups.items()):
        for which, subset_rows in (("all", rows), ("clean", [r for r in rows if r.clean])):
            differs = sum(r.label_differs_by_union for r in subset_rows)
            summary = lines.flag_summary(
                subset_rows, args.overlap_share, args.handoff_margin, shown
            )
            out[f"{group}/{which}"] = {**summary, "union_rule_differs": differs}
            print(
                f"{group}/{which}: words {summary['all_words']} (scored {summary['words']}) "
                f"error {_pct(summary['error_rate'])} "
                f"flagged {_pct(summary['flagged_share'])} "
                f"(error {_pct(summary['flagged_error_rate'])} vs "
                f"{_pct(summary['unflagged_error_rate'])} unflagged, recall "
                f"{_pct(summary['recall'])}) union-rule differs on {differs} "
                f"by reason {summary['by_reason']}"
            )
        if args.grid:
            for share in (0.1, 0.25, 0.5):
                for margin in (0.2, 0.35, 0.5, 0.7):
                    summary = lines.flag_summary(rows, share, margin, shown)
                    out.setdefault(f"{group}/grid", []).append(
                        {"overlap_share": share, "handoff_margin": margin, **summary}
                    )
                    print(
                        f"  {group} share={share} margin={margin}: flagged "
                        f"{_pct(summary['flagged_share'])} error "
                        f"{_pct(summary['flagged_error_rate'])} vs "
                        f"{_pct(summary['unflagged_error_rate'])} recall "
                        f"{_pct(summary['recall'])}"
                    )
    _write_json(args.json, out)
    return 0


def cmd_cuts(args: argparse.Namespace, workdir: Path) -> int:
    from tools.speaker_eval import cuts, lines, refwords

    tag = args.tag
    subset = data.subset_of(tag)
    totals = {name: cuts.PolicyScore() for name in cuts.POLICIES}
    per_meeting: list[dict[str, Any]] = []
    shown: dict[str, list[dict[str, Any]]] | None = {} if args.seglst_dir else None
    reference_words: list[dict[str, Any]] = []
    with_words: set[str] = set()
    for rec in _recordings(workdir, tag):
        segments = lines.load_transcript(workdir, subset, rec)
        if segments is None:
            print(f"{rec}: no transcript, skipped")
            continue
        run = data.load_run(workdir, tag, rec)
        ref, uem = data.load_reference(workdir, subset, rec)
        if shown is not None:
            words = refwords.load_reference_words(workdir, subset, rec)
            if words is not None:
                with_words.add(rec)
                reference_words.extend(
                    r for r in words if refwords.in_uem(uem, r["start_time"], r["end_time"])
                )
        turns = tuple(lines.TurnResult(t.start_seconds, t.end_seconds, t.label) for t in run.turns)
        scores = cuts.score_recording(
            turns, segments, ref, uem, slack=args.slack, lines_out=shown, recording=rec
        )
        row: dict[str, Any] = {"recording": rec}
        for name, score in scores.items():
            totals[name].add(score)
            row[name] = score.summary()
        per_meeting.append(row)
        print(
            f"{rec:10s} "
            + " ".join(
                f"{name}: err {_pct(row[name]['error_rate'])} lines {row[name]['lines']}"
                for name in cuts.POLICIES
            ),
            flush=True,
        )
    out: dict[str, Any] = {"per_meeting": per_meeting}
    print()
    for name in cuts.POLICIES:
        s = totals[name].summary()
        out[name] = s
        print(
            f"{name:7s} words {s['words']} wrong {_pct(s['error_rate'])} "
            f"worst speaker recall {_pct(s['worst_speaker_recall'])} | lines {s['lines']} "
            f"({s['lines_per_minute']:.1f}/min, mixed {_pct(s['mixed_line_share'])}) | "
            f"replies owned {_pct(s['reply_owned_share'])} of {s['replies']} "
            f"(up to {cuts.LONG_REPLY_WORDS} words {_pct(s['long_reply_owned_share'])} of "
            f"{s['long_replies']}) | cuts {s['cuts']} "
            f"precision {_pct(s['cut_precision'])} recall {_pct(s['change_recall'])} "
            f"of {s['changes_inside_lines']} | unmapped side {s['cuts_unmapped_side']} | "
            f"no line: labels {s['material_labels_without_line']} "
            f"speakers {s['material_speakers_without_line']}"
        )
    _write_json(args.json, out)
    if shown is not None:
        _write_seglst(Path(args.seglst_dir), shown, reference_words, with_words)
    return 0


def _write_seglst(
    seglst_dir: Path,
    shown: dict[str, list[dict[str, Any]]],
    reference_words: list[dict[str, Any]],
    with_words: set[str],
) -> None:
    """Each policy's words as SegLST, and ``ref.json`` when any recording has
    reference words. Then the policies hold only those recordings, so no
    session is scored against a reference it lacks. With none, a ``ref.json``
    left from an earlier run is removed."""
    from tools.speaker_eval import refwords

    seglst_dir.mkdir(parents=True, exist_ok=True)
    ref_path = seglst_dir / "ref.json"
    sessions = {row["session_id"] for rows in shown.values() for row in rows}
    for name, rows in shown.items():
        kept = [r for r in rows if r["session_id"] in with_words] if with_words else rows
        (seglst_dir / f"{name}.json").write_text(json.dumps(refwords.seglst_words(kept)))
    if with_words:
        ref_path.write_text(json.dumps(refwords.seglst_words(reference_words)))
        left_out = sorted(sessions - with_words)
        print(
            f"wrote {len(shown)} policies and ref.json to {seglst_dir} "
            f"({len(with_words)} recordings with reference words"
            + (f"; left out, no reference words: {', '.join(left_out)})" if left_out else ")")
        )
    else:
        ref_path.unlink(missing_ok=True)
        print(f"wrote {len(shown)} policies to {seglst_dir} (no reference words, no ref.json)")


def cmd_ami_words(args: argparse.Namespace, workdir: Path) -> int:
    from tools.speaker_eval import refwords

    annotations = Path(args.annotations)
    speakers = refwords.ami_speakers(annotations / "corpusResources" / "meetings.xml")
    base = data.refs_dir(workdir, "ami")
    meetings = sorted(p.stem for p in base.glob("*.rttm"))
    if not meetings:
        raise SystemExit(f"no AMI references under {base}; run fetch-ami first")
    for meeting in meetings:
        rows = refwords.ami_reference_words(annotations, meeting, speakers)
        (base / f"{meeting}.words.json").write_text(json.dumps(rows))
        print(f"{meeting}: {len(rows)} words", flush=True)
    return 0


def cmd_word_times(args: argparse.Namespace, workdir: Path) -> int:
    from tools.speaker_eval import lines, refwords

    offsets: list[refwords.Offset] = []
    for rec in sorted(p.stem for p in lines.transcripts_dir(workdir, args.subset).glob("*.json")):
        reference = refwords.load_reference_words(workdir, args.subset, rec)
        segments = lines.load_transcript(workdir, args.subset, rec)
        if reference is None or segments is None:
            print(f"{rec}: no reference words or transcript, skipped")
            continue
        if not refwords.per_word(reference):
            raise SystemExit(
                f"{rec}: reference rows are whole turns, not single words; word-times "
                "needs per-word references (AMI, from ami-words)"
            )
        _, uem = data.load_reference(workdir, args.subset, rec)
        hyp = [
            (float(w["start"]), float(w["end"]), str(w["word"]))
            for seg in segments
            for w in seg["words"] or []
        ]
        got = refwords.word_offsets(reference, hyp, uem)
        offsets.extend(got)
        print(f"{rec}: {len(got)} matched words", flush=True)
    if not offsets:
        raise SystemExit("no matched words")

    def quantiles(xs: list[float]) -> dict[str, float] | None:
        if not xs:
            return None
        xs = sorted(xs)
        return {
            "median": statistics.median(xs),
            "p90": xs[min(len(xs) - 1, int(0.9 * len(xs)))],
        }

    out = {
        "pairs": len(offsets),
        "abs_start": quantiles([abs(o.start) for o in offsets]),
        "abs_end": quantiles([abs(o.end) for o in offsets]),
        "signed_start": quantiles([o.start for o in offsets]),
        "reference_word_seconds": quantiles([o.reference_seconds for o in offsets]),
        "after_change_pairs": sum(o.after_change for o in offsets),
        "after_change_abs_start": quantiles(
            [abs(o.start) for o in offsets if o.after_change]
        ),
    }
    print()
    for key, value in out.items():
        print(f"{key:24s} {'none' if value is None else value}")
    _write_json(args.json, out)
    return 0


def _recordings(workdir: Path, tag: str) -> list[str]:
    recs = data.recordings(workdir, tag)
    if not recs:
        raise SystemExit(f"no runs under {data.runs_dir(workdir, tag)}")
    return recs


def cmd_der(args: argparse.Namespace, workdir: Path) -> int:
    tag = args.tag
    subset = data.subset_of(tag)
    gates = MatchingGates()
    strict: list[scoring.DerResult] = []
    forgiving: list[scoring.DerResult] = []
    counts: list[scoring.SpeakerCounts] = []
    turn_time: dict[str, float] = defaultdict(float)
    per_recording: list[dict[str, Any]] = []
    for rec in _recordings(workdir, tag):
        run = data.load_run(workdir, tag, rec)
        ref, uem = data.load_reference(workdir, subset, rec)
        hyp = data.hypothesis_segments(run)
        full = scoring.der(ref, hyp, uem)
        fair = scoring.der(ref, hyp, uem, collar=args.collar, skip_overlap=True)
        sc = scoring.speaker_counts(ref, scoring.label_truth(ref, hyp))
        strict.append(full)
        forgiving.append(fair)
        counts.append(sc)
        for t in run.turns:
            if t.skip_reason:
                kind = t.skip_reason
            elif t.duration > 0 and t.overlap_seconds / t.duration > gates.max_overlap_ratio:
                kind = "overlap"
            else:
                kind = "eligible"
            turn_time[kind] += t.duration
        per_recording.append(
            {"recording": rec, "der": full.der, "forgiving_der": fair.der, **dataclasses.asdict(sc)}
        )
        print(
            f"{rec:10s} ref={sc.ref_speakers} labels={sc.labels:2d} "
            f"(material {sc.material_labels}, extra {sc.extra_labels}, missing "
            f"{sc.missing_speakers}, impure {sc.impure_labels})  DER={_pct(full.der)} "
            f"(miss {_pct(full.miss / full.total)} fa {_pct(full.false_alarm / full.total)} "
            f"conf {_pct(full.confusion / full.total)})  forgiving={_pct(fair.der)}"
        )
    total = scoring.sum_der(strict)
    fair_total = scoring.sum_der(forgiving)
    exact = sum(
        1
        for c in counts
        if c.material_labels == c.ref_speakers and c.extra_labels == 0 and c.missing_speakers == 0
    )
    print(
        f"\n{tag}: {len(strict)} recordings, {total.total / 3600:.2f} h of reference speech\n"
        f"  DER {_pct(total.der)} = miss {_pct(total.miss / total.total)} + false alarm "
        f"{_pct(total.false_alarm / total.total)} + confusion "
        f"{_pct(total.confusion / total.total)}  (10 ms frames, no collar, overlap scored)\n"
        f"  forgiving DER {_pct(fair_total.der)}, confusion "
        f"{_pct(fair_total.confusion / fair_total.total)}  "
        f"(collar +/-{args.collar} s, overlap skipped)\n"
        f"  labels {sum(c.labels for c in counts)} for {sum(c.ref_speakers for c in counts)} "
        f"reference speakers; material extra {sum(c.extra_labels for c in counts)}, missing "
        f"{sum(c.missing_speakers for c in counts)}, impure {sum(c.impure_labels for c in counts)}"
        f"\n  recordings with exactly the right material speakers: {exact} of {len(counts)}"
    )
    all_time = sum(turn_time.values())
    for kind, secs in sorted(turn_time.items()):
        print(f"  turn time {kind:10s} {_pct(secs / all_time if all_time else 0.0)}")
    _write_json(
        args.json,
        {
            "tag": tag,
            "der": dataclasses.asdict(total) | {"der": total.der},
            "forgiving": dataclasses.asdict(fair_total) | {"der": fair_total.der},
            "recordings": per_recording,
        },
    )
    return 0


def _load_corpus(
    workdir: Path, tag: str, order: Sequence[str]
) -> list[tuple[data.RunRecord, dict[str, scoring.LabelTruth]]]:
    subset = data.subset_of(tag)
    out = []
    for rec in order:
        run = data.load_run(workdir, tag, rec)
        ref, _uem = data.load_reference(workdir, subset, rec)
        out.append((run, scoring.label_truth(ref, data.hypothesis_segments(run))))
    return out


def _print_summary(s: scoring.MatchSummary, a: scoring.OperatorActions) -> None:
    print(
        f"  precision {_pct(s.precision_time)} by time, {_pct(s.precision_count)} by label\n"
        f"  recall    {_pct(s.recall_time)} by time, {_pct(s.recall_count)} by label "
        f"(grounded, no review: {_pct(s.grounded_recall_time)} by time)\n"
        f"  wrong identities {s.wrong_identities} ({s.wrong_identity_seconds / 60:.1f} min); "
        f"{s.false_identities_per_attributed_hour:.2f} per attributed hour "
        f"({s.attributed_hours:.2f} h attributed); grounded wrong {s.grounded_wrong} of "
        f"{s.grounded}\n"
        f"  duplicates {s.duplicates} ({s.duplicate_seconds / 60:.1f} min); unresolved "
        f"{s.unresolved} ({_pct(s.unresolved_share_time)} of speech); roster "
        f"{s.roster_size} for {s.gold_speakers} speakers\n"
        f"  operator actions {a.total} (ideal {a.ideal}): names {a.names}, merges {a.merges}, "
        f"reassigns {a.reassigns}, confirms {a.confirms}, assigns {a.assigns} "
        f"(+{a.small_unresolved} unresolved under 5 s)"
    )


def cmd_match(args: argparse.Namespace, workdir: Path) -> int:
    tag = args.tag
    gates = parse_gates(args.gate)
    order = _recordings(workdir, tag)
    corpus = _load_corpus(workdir, tag, order)
    result = replay(corpus, gates)
    summary = scoring.summarize(result.rows, result.roster_size)
    actions = scoring.operator_actions(result.rows)
    print(f"{tag}: {len(order)} recordings in name order, gates {gates}")
    _print_summary(summary, actions)
    table: Counter[tuple[str, str]] = Counter()
    minutes: dict[tuple[str, str], float] = defaultdict(float)
    for r in result.rows:
        if r.gold is None:
            continue
        state = "known" if r.known else ("repeat" if r.repeat_in_recording else "new")
        verdict = r.outcome + ("" if not r.identified else ("_ok" if r.correct else "_WRONG"))
        table[(state, verdict)] += 1
        minutes[(state, verdict)] += r.seconds / 60
    print("  outcomes (labels, minutes):")
    for key in sorted(table):
        print(f"    {key[0]:7s} {key[1]:16s} {table[key]:5d} {minutes[key]:8.1f}")
    reasons = Counter((r.outcome, r.reason) for r in result.rows)
    print("  reasons:", ", ".join(f"{o}/{why}={n}" for (o, why), n in sorted(reasons.items())))

    shuffles: list[dict[str, Any]] = []
    if args.shuffles:
        rnd = random.Random(args.seed)
        by_rec = {run.recording: (run, truth) for run, truth in corpus}
        for _ in range(args.shuffles):
            shuffled = order[:]
            rnd.shuffle(shuffled)
            res = replay([by_rec[rec] for rec in shuffled], gates)
            s = scoring.summarize(res.rows, res.roster_size)
            shuffles.append(
                dataclasses.asdict(s) | {"actions": scoring.operator_actions(res.rows).total}
            )
        print(
            f"\n  {args.shuffles} random orders (seed {args.seed}); orders with a wrong "
            f"identity: {sum(1 for s in shuffles if s['wrong_identities'] > 0)}"
        )
        for metric in (
            "precision_time",
            "recall_time",
            "wrong_identities",
            "false_identities_per_attributed_hour",
            "duplicates",
            "unresolved",
            "roster_size",
            "actions",
        ):
            vals = [float(s[metric]) for s in shuffles]
            print(
                f"    {metric:38s} mean {statistics.fmean(vals):8.3f}  sd "
                f"{statistics.pstdev(vals):7.3f}  min {min(vals):8.3f}  max {max(vals):8.3f}"
            )
    _write_json(
        args.json,
        {
            "tag": tag,
            "gates": dataclasses.asdict(gates),
            "summary": dataclasses.asdict(summary),
            "actions": dataclasses.asdict(actions) | {"total": actions.total},
            "shuffles": shuffles,
            "rows": [dataclasses.asdict(r) for r in result.rows],
        },
    )
    return 0


def cmd_fidelity(args: argparse.Namespace, workdir: Path) -> int:
    from tools.speaker_eval.fidelity import UnsafeDatabaseError, run_gate

    gates = parse_gates(args.gate)
    order = _recordings(workdir, args.tag)
    if args.limit:
        order = order[: args.limit]
    runs = [data.load_run(workdir, args.tag, rec) for rec in order]
    try:
        result = run_gate(args.database_url, runs, gates, keep=args.keep)
    except UnsafeDatabaseError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    for m in result.mismatches[:50]:
        print(f"MISMATCH {m.recording} {m.label}: replay={m.replay} database={m.database}")
    print(
        f"{args.tag}: {len(runs)} recordings, {result.labels} labels compared, "
        f"{len(result.mismatches)} mismatches; speakers replay={result.replay_speakers} "
        f"database={result.database_speakers}"
    )
    print("FIDELITY PASS" if result.passed else "FIDELITY FAIL")
    return 0 if result.passed else 1


# ---------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tools.speaker_eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workdir", help=f"work directory (default ${data.WORKDIR_ENV})")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch-ami", help="download the AMI test meetings and references")
    p.add_argument("--meetings", nargs="*", help="a subset of meeting ids (default: all 16)")
    p.set_defaults(func=cmd_fetch_ami)

    p = sub.add_parser("fetch-librispeech", help="download and unpack LibriSpeech test-clean")
    p.set_defaults(func=cmd_fetch_librispeech)

    p = sub.add_parser("synth-libri", help="synthesise the LibriSpeech conversation sets")
    p.add_argument("--source", help="a LibriSpeech test-clean directory")
    p.set_defaults(func=cmd_synth_libri)

    p = sub.add_parser("synth-2spk", help="synthesise two-speaker conversations (libri2spk)")
    p.add_argument("--source", required=True, help="a LibriSpeech dev-clean directory")
    p.set_defaults(func=cmd_synth_2spk)

    p = sub.add_parser("run", help="diarize and embed a subset through the model services")
    p.add_argument("--subset", required=True, help="folder under media/, e.g. ami")
    p.add_argument("--tag", help="output tag (default: the subset), e.g. ami@upstream")
    p.add_argument("--diarizer-url", help="pyannote service base URL")
    p.add_argument("--embedder-url", help="titanet service base URL")
    p.add_argument("--media-root", help="the services' media root (default: WORKDIR/media)")
    p.add_argument("--timeout", type=float, default=3600.0, help="per-request seconds")
    p.add_argument("--max-speakers", type=int)
    p.add_argument("--num-speakers", type=int)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("transcribe", help="transcribe a subset through a whisper service")
    p.add_argument("--subset", required=True, help="folder under media/, e.g. ami")
    p.add_argument("--asr-url", help="whisper service base URL")
    p.add_argument("--media-root", help="the service's media root (default: WORKDIR/media)")
    p.add_argument("--timeout", type=float, default=3600.0, help="per-request seconds")
    p.set_defaults(func=cmd_transcribe)

    p = sub.add_parser("lines", help="score line and word speakers and the uncertain words")
    p.add_argument("--tag", required=True)
    p.add_argument("--collar", type=float, default=0.25, help="clean-word collar, seconds")
    p.add_argument("--overlap-share", type=float, default=OVERLAP_SHARE)
    p.add_argument("--handoff-margin", type=float, default=HANDOFF_MARGIN)
    p.add_argument(
        "--show", nargs="*", default=[d.value for d in SHOWN_DOUBTS],
        help="the reasons that count as flagged",
    )
    p.add_argument(
        "--tune", nargs="*", default=["EN2002", "ES2004"],
        help="recording-id prefixes in the tuning half; the rest are the check half",
    )
    p.add_argument("--grid", action="store_true", help="sweep the two thresholds")
    p.add_argument("--json", help="write the numbers to this file")
    p.set_defaults(func=cmd_lines)

    p = sub.add_parser("cuts", help="score automatic per-speaker lines against the reference")
    p.add_argument("--tag", required=True)
    p.add_argument("--slack", type=int, default=1, help="cut-matching slack, words")
    p.add_argument("--json", help="write the full result here")
    p.add_argument(
        "--seglst-dir",
        help="write each policy's words inside the UEM, and the reference words when "
        "the subset has them, as SegLST for MeetEval (DIR/<policy>.json, DIR/ref.json)",
    )
    p.set_defaults(func=cmd_cuts)

    p = sub.add_parser("ami-words", help="write AMI reference words from the manual annotations")
    p.add_argument(
        "--annotations", required=True, help="the unpacked ami_public_manual folder"
    )
    p.set_defaults(func=cmd_ami_words)

    p = sub.add_parser("word-times", help="Whisper word times against reference word times")
    p.add_argument("--subset", required=True)
    p.add_argument("--json", help="write the numbers to this file")
    p.set_defaults(func=cmd_word_times)

    p = sub.add_parser("der", help="score within-recording diarization")
    p.add_argument("--tag", required=True)
    p.add_argument("--collar", type=float, default=0.25, help="forgiving collar, seconds")
    p.add_argument("--json", help="write the numbers to this file")
    p.set_defaults(func=cmd_der)

    p = sub.add_parser("match", help="replay matching and auto-enrollment, score identities")
    p.add_argument("--tag", required=True)
    p.add_argument("--gate", action="append", default=[], help="KEY=VALUE gate override")
    p.add_argument("--shuffles", type=int, default=0, help="also replay N random orders")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--json", help="write the summary and per-label rows to this file")
    p.set_defaults(func=cmd_match)

    p = sub.add_parser("fidelity", help="check the replay against the real database path")
    p.add_argument("--tag", required=True)
    p.add_argument("--database-url", required=True, help="a disposable *test* database")
    p.add_argument("--gate", action="append", default=[], help="KEY=VALUE gate override")
    p.add_argument("--limit", type=int, help="only the first N recordings")
    p.add_argument("--keep", action="store_true", help="leave the database for inspection")
    p.set_defaults(func=cmd_fidelity)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workdir = data.resolve_workdir(args.workdir)
    code: int = args.func(args, workdir)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
