# Voxint — agent instructions

This file was translated from `CLAUDE.md` on 2026-12-20 for Codex and other non-Claude harnesses (OpenCode, Qwen Code). It is now maintained on its own: an edit to one file does not update the other, so mirror a change to either by hand.

**Fleet rules:** Before working, read `~/.claude/CLAUDE.md` and `~/.claude/CLAUDE.host.md` (the fleet-wide rules: git workflow, secrets, model-collaboration tiers). They apply here; where this file is more specific, it wins. (This repo is a deliberate exception to the fleet's "never GitHub" rule; see below.)

> **Docs index**: [docs/README.md](docs/README.md) · **Release process**: [docs/release-process.md](docs/release-process.md) · **Changelog**: [CHANGELOG.md](CHANGELOG.md)

## Project overview

**Voxint** is a self-hosted, open-source audio-intelligence pipeline: media in → transcription (faster-whisper) → speaker diarization (pyannote) → speaker embedding/identification (TitaNet) → a single-operator review console for adjudicating results. Apache-2.0.

**Who it is for: let this guide every design decision.** Voxint serves individuals and small teams who need **locally hosted** audio intelligence: non-technical researchers, journalists, and educators working with recordings that should not leave their own hardware. Single-operator deployments by design. Enterprise-scale security and scalability are explicitly not primary concerns; correctness, numerics stability, and non-technical onboarding are. **No unnecessary bloat**: every new dependency, feature, configuration knob, or piece of operational ceremony must earn its place for this audience. When in doubt, leave it out.

Public repo: `github.com/bengizmo/voxint` (releases are cut there; `release.yml` only runs on GitHub). Development also pushes to a private origin. Push feature branches to **both remotes** so neither falls behind. GitHub `main` is branch-protected: it advances only by merging a PR whose CI has passed, never a direct push (see Development workflow for the full flow). **Agents may commit and push feature branches in this repo** (this overrides the fleet's "agents don't commit unasked" default here).

## Layout

```
src/voxint/            # app: API + review console, pipeline, DB (alembic), ingest
services/{whisper,pyannote,titanet}/   # model-service containers (own Dockerfiles per flavor)
compose.yaml           # core stack; overlays: compose.{gpu,cpu,rocm}.yaml + *.build.yaml
scripts/install.sh     # guided installer (Bash 3.2-compatible; test seam: VOXINT_INSTALL_LIB=1)
tools/                 # maintainer tools (parity reference generation, smokes, exports)
tests/{unit,contracts,integration,parity}/
docs/                  # architecture, gpu-contracts, operations, release-process, ...
```

Project skills (in `.claude/skills/`, also exposed to other harnesses by name): `voxint-docs` (documentation house style), `voxint-e2e-review` (browser acceptance lane for the review-console islands), `voxint-native-e2e` (native macOS install acceptance lane).

## Working in this repo directly

Development sessions root HERE (`~/dev/voxint`), not in a parent project.

- **Internal notes** (session prompts, runbooks with machine names, reports, plans) live in `internal/`, a nested, gitignored, SEPARATE git repo pushed only to the private origin host. Nothing in `internal/` is ever part of this public repo, and committed content here must never reference it by URL or hostname.
- **Session prompts**: `docs/session-prompts` is a gitignored symlink into `internal/session-prompts/`, so the `next-session-prompt` and `start-next-session` skills (`/next-session-prompt`, `/start-next-session` in Claude Code) work unchanged from this root. After writing one, commit + push the `internal/` repo (its own git) so it follows you across machines.
- On a fresh clone, restore the pair: `git clone <private-origin>/voxint-internal internal` then `ln -s ../internal/session-prompts docs/session-prompts`.

## Hard rules: public clean-room repo

- **Never** commit internal hostnames, IPs, credentials, tokens, or `.env`. Gitleaks rules enforce this; run both `gitleaks dir .` and `gitleaks git .` before a release.
- In public issues/releases, never name internal machines: say "the reporting host" or "maintainer hardware".
- No `--force` pushes, no `--amend` on pushed commits, no `--no-verify`.

## Numerics doctrine (the load-bearing invariant)

Model outputs are contract, not implementation detail. Any change that could touch inference numerics needs **measured equivalence** evidence, not reasoning:

- **Parity gates**: `tests/parity/` (strict in CI via `VOXINT_PARITY_REQUIRED=1`) plus committed CUDA references (`tests/parity/fixtures/references/`). The titanet ONNX engine holds the `titanet-large-v2` embedding-space id on a measured 3-level gate (mel/vector/decision). See `docs/gpu-contracts.md`.
- **Contract tests** (`tests/contracts/`) pin invariants that would otherwise rot silently: version-pin parity across pyproject/compose/.env.example, Dockerfile sha ARGs ↔ provenance files, restart policies, vendored-config paths and hyperparameters. When you add an invariant, add the contract test in the same commit.
- Whisper is pinned to **large-v2** (v3/turbo hallucinate); pyannote to **speaker-diarization-3.1 on pyannote.audio 3.1.1** (4.x drops the tuned clustering hyperparameters). These are deliberate pins, not lag.

## Model weights: vendored, sha-pinned, immutable

Weights are **not in git**. Standing GitHub asset releases hold them: `titanet-onnx-v1` and `pyannote-models-v1`, each with a provenance file (`tests/parity/fixtures/onnx/provenance.json`, `services/pyannote/models/provenance.json`) recording per-file sha256s, upstream revisions, and license attribution (CC-BY-4.0/MIT, the attribution ships inside the images too). Rules:

- Assets under a published tag are **immutable**. A weights refresh publishes a new release (`…-v2`), updates the provenance file + Dockerfile sha ARGs + the `*_RELEASE` env in `release.yml` together.
- ⚠ The vendored pyannote checkpoints must live under a **"pyannote"-named path** (`/app/vendored/pyannote/…`): pyannote.audio 3.1.1 dispatches embedding loaders on path substrings, and a wespeaker-named path without "pyannote" routes to the uninstalled ONNX loader. Contract-tested; never rename without re-running the offline smoke.
- No Hugging Face account/token in the default install; `DIARIZER_MODEL_NAME` (+ optional `HF_TOKEN`) restores the online path.

## Quality standards

- **Python**: type hints mandatory; `uv` for all environments (never bare pip/virtualenv); `ruff` + `mypy` clean before landing.
- **Tests**: ≥85% coverage for new code; pytest layout above. Never weaken an assertion to make a test pass; a failing gate is information.
- **No mocks/stubs in production code**; no fallbacks that mask root causes; no hardcoded configurable values (env vars, documented in `.env.example`).
- **Honest UX copy**: installer/handoff/error text states what is actually true (e.g. a down service means submissions fail, say so; don't claim "downloading weights" when weights are baked).
- **Documentation**: when writing or editing any doc a person reads (README, `docs/`, CONTRIBUTING, installer/first-run/error copy), follow the house style in the `voxint-docs` skill: pick the audience lane (lay-reader vs technical), no emdashes, no LLM-isms, emoji-free prose.
- **Reviews**: match review depth and lane to a change's blast radius, not its file type. Two independent gates:
  - **Code-review depth.** Judge impact first. Anything that could touch inference numerics, security, auth or CSRF, concurrency or locking, a DB migration, a public contract or seam, a released artifact, a dependency, or the strength of a test or CI gate is high-risk and gets the **High** panel, whatever files it edits. Otherwise, a change with real design choices or a new non-public cross-cutting seam gets the **Medium** panel. A clear fix in a familiar pattern (a pure backend refactor with strong existing coverage included) gets the **Low** single-voice review. A change with no plausible blast radius (a typo, a comment, a mechanical rename touching no public name) needs only the standard gates when it is 5 changed lines or fewer, and the Low review above that. When unsure, pick the deeper tier. Tiers, seats and models are the fleet **Model collaboration policy** (`~/.claude/CLAUDE.md`; mechanics in `~/.claude/policy/model-collaboration.md`). In Claude Code, `/commit` enforces the review gate through hooks; in other harnesses nothing enforces it automatically, so run the `code-review` skill on the final diff yourself and commit only once the assigned tier's review is done (the `commit` skill handles the rest). If you are Codex, you can't be the outside-model `codex` seat reviewing your own work; for High-tier reviews follow the policy's substitution (`kimi`, then a Claude worker) and say so.
  - **Browser acceptance lane** (the `voxint-e2e-review` skill). Run it when a change alters observable review-console behavior or the delivery, data, or auth contracts a console island depends on (island code, the templates and routes islands hydrate against, island CSS or build or assets, security headers, auth or session middleware, media delivery, a backend response an island consumes, or the browser acceptance harness and its fixtures themselves). Skip it for backend, pipeline, service, docs, CI, or test-only changes that leave island behavior unchanged.

  Assigning a tier is a judgment call, but the tier you assign and its mandatory triggers are then binding, not optional. This gating never relaxes a mandatory gate: it does not touch the numerics doctrine's measured-equivalence requirement, the contract-test-in-the-same-commit rule, the required CI checks, or the release process's own Gate E; those override the classification, and a gate assertion is never weakened to reach a lower tier. Reclassify against the final landing diff if it grew. Never dismiss a finding without verifying it; record, in the commit message or PR, both classifications, the gates you ran, and each applied fix and deliberate skip with its reason. Worked triggers: `docs/testing.md`.
- Commit work before handing a review to a background subagent (if your harness supports them; otherwise review sequentially yourself): background reviewers can stash-wipe uncommitted changes.

## Versioning & releases

- Pre-1.0: **bump MINOR often** (0.5.0 → 0.6.0 …); PATCH is for pure fixes. Never propose 1.0.0; that needs far more field validation.
- Version bumps are **atomic**: pyproject + `__init__.__version__` + every compose `VOXINT_IMAGE_TAG` default (across the seven compose files) + `.env.example` comment move together (pin-parity contract tests enforce this). Floating `X.Y` image tags exist; don't ship behavior changes under an already-published minor.
- Full checklist in `docs/release-process.md`: gates (ruff/mypy/pytest/gitleaks), maintainer GPU gates for the lanes CI can't smoke (CUDA and `-rocm`; GitHub has no GPU runners), tag → `release.yml` (smoke runs BEFORE tags exist, on digests) → verify anonymous pulls, PyPI, GitHub Release, optional Docker Hub mirror.
- Image naming: exact `X.Y.Z` tags in compose; no `-fixed`/`-optimized`-style suffixes anywhere.
- Build wall-clock: `release.yml`'s matrix jobs already run fully in parallel on GitHub-hosted runners; the critical path is the slowest single whisper image build, not serialization. If that ever needs to be faster, the sanctioned approach is switching the workflow's layer cache from `type=gha` to `type=registry` and pre-warming it from maintainer hardware before tagging (donates layers only; CI still builds, smokes, and publishes its own digests, so the gate ordering and provenance are unchanged). Details and the per-machine fan-out live in the maintainer's internal build runbook, not in this repo. Self-hosted runners are deliberately NOT used: this is a public repo, and runner boxes would enter the release supply chain.

## Development workflow

- Feature branches; `main` is always releasable. GitHub `main` is branch-protected (`enforce_admins=true`, so the rule binds maintainer sessions too): it advances only by merging a PR whose required checks (`lint-test` + `secrets-scan` + `coverage` + `frontend`) are green. Direct pushes to GitHub `main`, force-pushes, and branch deletion are all rejected. No human reviewer is required (single operator), so a green PR is yours to merge. The `coverage` job runs the full suite with `--cov` in parallel with `lint-test`, so it stays off the fast path; `frontend` runs lint, typecheck, vitest, the build, and `npm audit`. `tests/contracts/test_required_ci_checks.py` pins the set to `ci.yml`. Protection is `strict`, so a PR must be up to date with `main` before it can merge; rebase or merge `main` in if it moved.
- After a PR merges on GitHub, sync the private origin (Forgejo `main` is not protected): `git fetch github && git push origin github/main:main`. This keeps both remotes' `main` identical. When the two ever diverge, merge, do not rebase.
- CHANGELOG in Keep a Changelog format: update under `[Unreleased]` as part of the change, stamp on release.
- Update `docs/` in the same change that alters behavior (installer text, contracts, operations); stale docs are treated as bugs.
- The installer is Bash 3.2-compatible (macOS ships it) and sourced in library mode by `tests/unit/test_installer.py`; keep pure logic testable without Docker.
- Ask for help / stop and reassess when stuck >15 minutes; never claim "done" without checking the actual artifact (service health, DB rows, logs, anonymous image pulls).
