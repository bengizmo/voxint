# Voxint api/worker image (CPU). GPU model services have their own images under services/.

# --- frontend build (Node exists ONLY at image-build time, never at runtime) ---
FROM node:22-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci                              # --frozen semantics via the committed lockfile; never npm install
COPY frontend ./
RUN npm run build                       # tsc --noEmit && vite build && check-no-cdn-urls
RUN test -f dist/.vite/manifest.json    # fail fast if the manifest the Python route needs is missing

# --- python api/worker image (no Node) ---
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base

# postgresql-client-17: pg_dump, pg_restore and psql for `voxint backup` and
# `voxint restore` (#872). Its major version must match the Postgres image in
# compose.yaml (tests/contracts/test_backup_contract.py); Debian 13 ships 17.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg postgresql-client-17 \
    && rm -rf /var/lib/apt/lists/*

# Deno runtime for yt-dlp-ejs (issue #560): yt-dlp enables only Deno by
# default (--no-config, no --js-runtimes), so this is the only runtime that
# matters. Pinned version + per-arch sha256; the purge removes curl/unzip
# (needed only for the download) to keep the runtime image lean.
ARG DENO_VERSION=2.9.7
ARG TARGETARCH
ARG DENO_SHA256_AMD64=c6527f24f4b16031d3ae4fa9f658d5f11534c8d84ce7dc8502420280919c3490
ARG DENO_SHA256_ARM64=c832298b1ad4422481334855f6003e0f54145762c5a134f20a489511d2f65bbf
RUN set -eux; \
    case "${TARGETARCH}" in \
      amd64) DENO_SHA="${DENO_SHA256_AMD64}"; DENO_ARCH="x86_64" ;; \
      arm64) DENO_SHA="${DENO_SHA256_ARM64}"; DENO_ARCH="aarch64" ;; \
      *) echo "unsupported arch: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    apt-get update \
    && apt-get install -y --no-install-recommends curl unzip \
    && curl -fsSL -o /tmp/deno.zip \
       "https://github.com/denoland/deno/releases/download/v${DENO_VERSION}/deno-${DENO_ARCH}-unknown-linux-gnu.zip" \
    && printf '%s  /tmp/deno.zip\n' "${DENO_SHA}" | sha256sum -c --strict - \
    && unzip -o /tmp/deno.zip -d /usr/local/bin \
    && chmod 755 /usr/local/bin/deno \
    && rm /tmp/deno.zip \
    && apt-get purge -y curl unzip && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8@sha256:1d31be550ff927957472b2a491dc3de1ea9b5c2d319a9cea5b6a48021e2990a6 /uv /usr/local/bin/uv

WORKDIR /app

# Vendored transcript-search embedding weights (issue #121): the ~470 MB FP32
# MiniLM ONNX backbone + its tokenizer, baked at the embedder's default path
# (src/voxint/embeddings/onnx_embedder.py). Not in git (weights doctrine).
# Before building, place model.onnx + tokenizer.json under vendor/minilm/. CI
# fetches them from the minilm-onnx-v1 asset release; the maintainer supplies
# them from the pinned upstream revision (see src/voxint/embeddings/models/
# provenance.json). The build FAILS unless their sha256s match the ARGs below.
# Overriding the ARGs produces a NON-PROVENANCE build (dev-only escape hatch);
# release CI never overrides them. Baked here, before the source and dependency
# layers, so a code or dependency change never re-copies the fat weight layer;
# only a weights refresh (rare, immutable asset) invalidates it. --chmod=0444
# makes the files world-readable regardless of the build host umask, so the
# runtime `voxint` user can always read them. But COPY --chmod also stamps that
# mode onto the parent dirs it auto-creates, which drops their traversal (x) bit
# and locks the non-root user OUT of the files (r-- dir, no search); the chmod
# below restores read+traverse on the dirs while the files stay read-only.
ARG MINILM_ONNX_SHA256=10f7a088420252b26caf819236ca2c9d2987afd0fc06fec7553b542a5655a05a
ARG MINILM_TOKENIZER_SHA256=2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8
COPY --chmod=0444 vendor/minilm/model.onnx /app/models/minilm/model.onnx
COPY --chmod=0444 vendor/minilm/tokenizer.json /app/models/minilm/tokenizer.json
RUN chmod 0555 /app/models /app/models/minilm
RUN printf '%s\n' \
      "${MINILM_ONNX_SHA256}  /app/models/minilm/model.onnx" \
      "${MINILM_TOKENIZER_SHA256}  /app/models/minilm/tokenizer.json" \
    | sha256sum -c --strict - \
    || { echo "vendored MiniLM embedding weights do not match the committed provenance sha256s — \
fetch the matching minilm-onnx-v1 release assets (see src/voxint/embeddings/models/provenance.json)" >&2; exit 1; }

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY alembic.ini ./
COPY alembic ./alembic

# Prebuilt, hashed island bundle baked in — copied BEFORE uv sync so the
# non-editable wheel packages the static tree into site-packages, where
# app_asset resolves it. No Node in the runtime image.
COPY --from=frontend /app/frontend/dist ./src/voxint/api/static/app

# Honor the committed lockfile exactly; no dev deps, no editable install.
RUN uv sync --frozen --no-dev --no-editable --no-cache
ENV PATH="/app/.venv/bin:$PATH"
# Install-kind marker for the settings status page (#317). Baked HERE only:
# every compose overlay runs images built from this Dockerfile, so ENV
# inheritance covers them all and per-overlay duplication would be drift risk.
# Contract-tested (tests/contracts/test_install_kind_marker.py).
ENV VOXINT_INSTALL_KIND=docker

RUN useradd --create-home voxint
USER voxint

EXPOSE 8080
# `voxint serve` binds from settings, so the password validator sees the real
# bind address. The image default stays loopback (unpublishable but safe);
# a deployment that wants the port published sets API_HOST=0.0.0.0 AND a real
# VOXINT_PASSWORD — compose.yaml does exactly that for the api service.
CMD ["voxint", "serve"]
