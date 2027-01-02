# Operations

Running Voxint day to day: deployment, schema migrations, pipeline
operations, recovery, and the adjudication workflow. Architecture and data
model: [architecture.md](architecture.md); gate semantics:
[quality-gates.md](quality-gates.md).

## Deployment

Prerequisites: Docker Engine with the **Compose plugin ≥ 2.24** (`docker
compose version`; the legacy v1 `docker-compose` binary cannot parse this
stack, and older v2 plugins lack its optional-`env_file` syntax), and for the
GPU overlay an NVIDIA GPU with the NVIDIA container toolkit. The three model
services share one GPU and total ~3.5–4.5 GB of loaded VRAM; budget ~6–8 GB for
Whisper batch headroom (per-service figures in `services/*/README.md`). No
NVIDIA GPU? See [the CPU tier](#running-without-an-nvidia-gpu-cpu-tier) below.
It is slower, but runs anywhere, including arm64/Apple Silicon.

For a first run, `./scripts/install.sh` is the recommended path. It renders
`.env`, generates secrets, resolves port collisions, brings the core stack up, and
hands off to the in-browser setup wizard (see [onboarding.md](onboarding.md)). The
manual equivalent:

```bash
cp .env.example .env          # set at least VOXINT_PASSWORD
mkdir -p media                # pre-create the media mount so Docker doesn't create it root-owned
docker compose up -d          # core: Postgres+pgvector, Redis, migrate, API, worker, beat
docker compose -f compose.yaml -f compose.gpu.yaml up -d   # + GPU model services
```

Everything publishes on `127.0.0.1` only. If a default port is already taken
on the host, override the published side in `.env` (`POSTGRES_PORT`,
`REDIS_PORT`, `API_PORT`); container-internal ports never change.

### Release images vs. building from source

The default compose files run the **pinned release images** from GHCR
(`ghcr.io/bengizmo/voxint*`), even on a `main` checkout. `VOXINT_IMAGE_TAG`
in `.env` overrides the pin. To run the code you actually checked out, layer
the build overlays (build first, then up; services that don't own the build
use `pull_policy: never` on the local tag and fail fast if it's missing):

```bash
# app image only (core stack):
docker compose -f compose.yaml -f compose.build.yaml build api
docker compose -f compose.yaml -f compose.build.yaml up -d
# app + GPU model services. The pyannote build needs the vendored checkpoints
# in place first (they are gitignored; sha256s in services/pyannote/models/provenance.json):
gh release download pyannote-models-v1 -R bengizmo/voxint \
   --pattern '*.bin' --dir services/pyannote/models
docker compose -f compose.yaml -f compose.gpu.yaml \
               -f compose.build.yaml -f compose.gpu.build.yaml \
               build api whisper pyannote titanet
docker compose -f compose.yaml -f compose.gpu.yaml \
               -f compose.build.yaml -f compose.gpu.build.yaml up -d
```

Exactly one service (`api`) declares the app `build:`; migrate/worker/beat
consume the tag it produces. Do not give several `build:` services a shared
`image:` tag: concurrent BuildKit writers race on it ("already exists").

### Offline / air-gapped hosts

Model weights are baked into the service images, and the whisper images set
`HF_HUB_OFFLINE=1` plus a sha-pinned `WHISPER_REVISION`, so **no model service
makes an outbound call at startup**, and the stack comes up on a host with no
internet access. (Earlier whisper images made an unadvertised Hugging Face
revision check at startup, which stalled on restricted networks.)
Network access is still required for URL ingestion (`yt-dlp`) and, if you
opt into the online diarizer path, for `DIARIZER_MODEL_NAME`/`HF_TOKEN`
downloads. On the metal tier, `voxint-metal.sh setup` downloads the pinned
weights once; the running services are offline-clean the same way.

### Running without an NVIDIA GPU (CPU tier)

Every model service also ships a **`-cpu` image flavor**: multi-arch
(amd64 + arm64), no GPU, no NVIDIA container toolkit. This is the supported
path for Apple Silicon (via Docker Desktop) and plain CPU servers (AMD-GPU
boxes have the faster ROCm tier below):

```bash
docker compose -f compose.yaml -f compose.cpu.yaml up -d
```

What changes relative to the GPU overlay, and what doesn't:

- **Speed.** CPU inference is orders of magnitude slower than GPU: transcribing
  a multi-hour recording takes **hours**, not minutes. Fine for overnight or
  batch use, and correctness-identical, but not an interactive experience.
- **Host RAM floor: ≥ 8 GB.** The CPU tier holds the models in RAM instead of
  VRAM: whisper alone is ~4.8 GiB resident (large-v2 int8 + CTranslate2 arenas)
  and the tier idles around ~6 GiB total. Give the container host at least
  **8 GB *including the core stack*** (Postgres, Redis, api, worker share the
  same VM). On **Docker Desktop (macOS/Windows) that means the VM's memory
  limit**, not the physical machine's. **16 GB is comfortable.** Under the floor
  the services are OOM-killed with an opaque exit, not a clear message.
- **`COMPUTE_TIER=cpu` matters.** The overlay sets it on the api and worker,
  multiplying the default inference timeouts, stage leases, and the Celery
  visibility horizon so a healthy 4-hour CPU transcription is never reclaimed as
  a hung task mid-stage (the reclaim would duplicate work). See
  [timeouts-and-leases.md](timeouts-and-leases.md). Timeout env vars you set
  explicitly are never scaled.
- **Same contracts, same quality.** `/v1/*` request/response schemas and the
  quality gates are identical. whisper runs the same faster-whisper/CTranslate2
  engine (int8) on CPU, pyannote runs the same pipeline on torch-CPU, and
  titanet runs on **ONNX Runtime** (`/healthz` reports `engine: onnxruntime`)
  under the **same embedding space id** (`titanet-large-v2`). That id must pass
  the three-level parity gate against the CUDA engine
  (see [gpu-contracts.md](gpu-contracts.md)). After the titanet image reports
  v2, matching ignores existing v1 vectors. Run
  `voxint speakers re-embed` (see [Upgrading the titanet embedding space](#upgrading-the-titanet-embedding-space)
  below) to regenerate them under v2; until that is done, enrolled speakers
  are not recognized on new runs.
- **No `HF_TOKEN` needed.** The diarization weights are vendored into the
  pyannote image (sha256-pinned from the `pyannote-models-v1` asset release).
- **Mixing tiers is fine.** The overlays are per-service compositions; an
  accelerated tier swaps individual services without touching the others. The
  ROCm tier below is exactly that (GPU whisper + CPU pyannote/titanet).

### Running on an AMD GPU (ROCm tier)

```bash
docker compose -f compose.yaml -f compose.rocm.yaml up -d
```

The ROCm overlay is a **hybrid tier**: ASR (whisper) runs on the AMD GPU via
the `-rocm` image; diarization (pyannote) and speaker embedding (titanet) run
the `-cpu` images. What that buys you, and its constraints:

- **What accelerates.** whisper keeps the exact faster-whisper/CTranslate2
  engine and code path; the `-rocm` image swaps only the CTranslate2 build
  (the 4.8.1 ROCm wheel, published as a GitHub release asset, absent from
  PyPI). Measured on an RDNA4 card (RX 9060 XT, gfx1200): **4.8× the CPU
  baseline** on the parity corpus clip. `/healthz` reports `device: "rocm"`.
- **Why pyannote and titanet stay CPU.** MIOpen convolutions fail on current
  AMD consumer GPUs (verified on RDNA4 in BOTH shipping torch-ROCm wheel
  lines, rocm6.4 and rocm7.2): everything conv-based dies at inference while
  GEMM-based engines like CTranslate2 work. titanet's CPU path is already far
  faster than real-time and does not need a GPU. Tracked upstream in
  issue #4. The overlay swaps per service, so a working pyannote `-rocm`
  can slot in later without touching the rest.
- **Host requirements: amdgpu kernel driver only.** No host ROCm install, no
  container toolkit; the `-rocm` image carries its own ROCm runtime
  libraries. The overlay passes `/dev/kfd` + `/dev/dri` through and adds the
  gid that owns them (allocated per host, so it cannot be a baked default).
  The installer detects and records it; **manual setups must set it in
  `.env`**: `VOXINT_RENDER_GID=$(stat -c %g /dev/kfd)`. A wrong gid shows
  up as the whisper service failing to open the GPU, not as a clear
  permission error. Do **not** set `HSA_OVERRIDE_GFX_VERSION` for
  natively supported GPUs; it corrupts kernel selection.
- **`COMPUTE_TIER=rocm`** scales timeouts/leases for the still-CPU stages
  (GPU-class timing for ASR; see [timeouts-and-leases.md](timeouts-and-leases.md)).
- **No `HF_TOKEN` needed**, same as every tier: the diarization weights are
  vendored into the pyannote image.
- **amd64 only** (the CT2 ROCm wheels are x86_64), and CI builds this image
  without a GPU; the real-GPU gate runs on maintainer AMD hardware before a
  release.

### Running on Apple Silicon (metal tier)

Prerequisites beyond Docker Desktop: **[Homebrew](https://brew.sh)** and
**[`uv`](https://docs.astral.sh/uv/)** (`brew install uv`); `voxint-metal.sh setup`
hard-fails without `uv`. Docker Desktop is required specifically (Colima/OrbStack/
plain `dockerd` break the `host.docker.internal` loopback the overlay depends on).

```bash
./scripts/install.sh                 # choose [M]; starts the Docker core stack
./scripts/metal/voxint-metal.sh setup   # venvs + sha-verified weights (~3.2 GB)
./scripts/metal/voxint-metal.sh up      # native services under launchd
./scripts/metal/voxint-metal.sh status  # whisper cpu / pyannote mps / titanet cpu
```

Docker Desktop on macOS has no GPU passthrough, so the Docker CPU tier
cannot touch the Apple GPU. The metal tier splits the deployment instead:
the core stack (postgres/redis/api/worker/beat) stays in Docker via the
`compose.metal.yaml` rewiring overlay, and the three model services run
**natively on the host**, bound to 127.0.0.1 and supervised by launchd
(`KeepAlive` restarts crashes, the native analogue of
`restart: unless-stopped`). api/worker reach them through
`host.docker.internal`, which is Docker-Desktop-specific; `voxint-metal.sh
doctor` verifies the loopback path from the worker container. What to
expect:

- **What accelerates: diarization only (v1).** pyannote runs on the Apple
  GPU via torch-MPS. The Phase 0 spike measured warm MPS diarization about
  **5× native-CPU speed** on an M1 Pro, with decision outputs identical to
  CPU. Whisper runs CTranslate2 on the host CPU (a native ASR Metal engine
  is a tracked follow-up), so end-to-end runs stay transcribe-bound: expect
  roughly 1.5–1.8× media duration overall against ~2.5× for the Docker CPU
  tier on the same hardware (Gate M confirms per chip). titanet runs the ONNX
  CPU EP, already far faster than real-time.
- **No silent device fallback.** The launcher forces `DIARIZER_DEVICE=mps`:
  if MPS is missing or fails the tensor-op sanity probe, pyannote refuses
  to start rather than quietly landing on CPU (`logs pyannote` shows why;
  `VOXINT_METAL_DIARIZER_DEVICE=cpu` overrides deliberately).
  `TITANET_ORT_PROVIDERS=CoreMLExecutionProvider` enables the CoreML
  experiment for titanet; requested providers must be verifiably active or
  the service fails at load.
- **Weights are fetched, sha-verified, never trusted blind**: the same
  release assets and provenance sha256s the images bake
  (`pyannote-models-v1`, `titanet-onnx-v1`), plus whisper large-v2 at the
  same pinned HF revision as the images with a local drift-detection
  manifest. No HF account or token.
- **Version skew is visible, not prevented**: native services run your
  working tree; the core runs pinned images. `voxint-metal.sh status`
  prints both (`git describe` vs `VOXINT_IMAGE_TAG`); pair a tagged tree
  with the matching image tag for supported runs.
- **`COMPUTE_TIER=metal`** keeps GPU-class timing
  ([timeouts-and-leases.md](timeouts-and-leases.md)). Gate M clocked v1's CPU
  whisper at 0.38–0.45× RT, well inside those budgets, so the choice is
  measured rather than a placeholder. Unusually slow Macs can still override
  individual timeouts via env (never silently scaled).
- **Memory budget (16 GB Macs)**: whisper int8 ~4 GB + pyannote/MPS ~3 GB +
  titanet ~1 GB run natively; cap the Docker Desktop VM around 4 GB, since it
  only runs the core stack.
- **Logs rotate themselves**: launchd never rotates `StandardOutPath`, and
  `KeepAlive` keeps services up for months, so `up` installs a fourth
  launchd job (`com.voxint.metal.logrotate`, daily) that copy-truncates any
  `~/.voxint-metal/logs/*.log` over 50 MB to a timestamped archive, keeping
  the newest 5 (`VOXINT_METAL_LOG_MAX_MB` / `VOXINT_METAL_LOG_ARCHIVES`
  override; `voxint-metal.sh rotate-logs` runs one pass by hand).
  Copy-truncate, not rename: the running service keeps its open fd, so a
  renamed log would just keep growing under the archive name.
- `voxint-metal.sh doctor` checks the lot: weights vs provenance, vendored
  config params, MEDIA_ROOT agreement with `.env` (physically resolved),
  port collisions (a leftover CPU-tier stack on 8021/8022/8024 is the
  classic one), the MPS probe, ORT providers, and worker→host loopback.

### GPU memory on a single, modest GPU (issue #96)

The default GPU overlay is tuned for headroom, not for the smallest card. On a
host with one modest GPU (for example a single 12 GB consumer card shared by
whisper, pyannote, titanet, and any co-resident LLM or synthdetect service), the
stock settings can exhaust VRAM. The synthdetect plugin
(`compose.plugin-synthdetect.yaml`) adds roughly 1.5 to 2 GB of resident
weights; on a 12 GB card already running the transcription suite plus a
GPU-offloaded bundled LLM, enabling synthdetect will likely OOM. Budget:
[setup.md](setup.md#3-choose-your-compute-tier). The first out-of-memory error can poison that service's CUDA
context, so every request after it fails with a cascade of
`CUDA error: out of memory` and then `invalid device ordinal` until the service
is restarted. Shrinking that first allocation is the fix.

> ⚠ A poisoned CUDA context does not recover on its own. If a GPU service starts
> reporting `invalid device ordinal`, restart it (`docker compose restart
> whisper`) to clear the context, then apply the settings below so it does not
> recur.

#### Whisper's out-of-memory retry (issue #838)

The whisper service decodes `BATCH_SIZE` speech windows at once (16 by
default), and each window carries the whole vocabulary prompt. A long
recording with a long vocabulary is the usual way to run a 12 GB card out of
memory: on maintainer hardware (a 12 GB card shared with pyannote and titanet)
a full-window vocabulary on 10-minute clips peaked at about 11.8 GB and failed
at batch 16 and 12, and completed at batch 8 (8.3 to 9.4 GB).

On the CUDA images, when a batched decode raises CTranslate2's `CUDA failed
with error out of memory`, the service:

1. discards everything the failed attempt produced;
2. clears the CUDA error the out-of-memory leaves pending on CTranslate2's
   worker thread (this is the `invalid device ordinal` that used to fail the
   next request; the service logs `Cleared a pending CUDA error after
   out-of-memory`);
3. transcribes the whole recording again, once, at half the batch size
   (16 becomes 8), while still holding the model.

The retried transcript is identical to one made directly with
`BATCH_SIZE=8`. Recordings that succeed at the first attempt are untouched.
Other errors are never retried, and `BATCH_SIZE=1` has nothing to halve. The
retry costs the failed attempt's time (about 5 to 8 seconds on the clips
above) on top of a batch-8 decode.

If the retry also runs out of memory, the run fails with `inference_failed`
and the console shows **GPU ran out of memory**. When a vocabulary was used it
adds that a long vocabulary can increase memory use and that a shorter one may
help, and that other programs using the same GPU can also cause this. Neither
is stated as the cause, because sampled peaks cannot tell them apart. Shorten the vocabulary, free the card, or set
a smaller `BATCH_SIZE` on the whisper service. A smaller `BATCH_SIZE` changes
every transcript slightly (batch size alone moves a word or two on some
recordings), so prefer it only when retries are common.

**Reading it.** Every successful transcribe attempt records how its decode
ran in that attempt's stage metrics, under `asr_batching`:

```json
{"v": 1, "batch_size_requested": 16, "batch_size_used": 8, "attempts": 2,
 "first_attempt_error": "CUDA failed with error out of memory",
 "first_attempt_wall_seconds": 6.5}
```

A first-attempt decode records `attempts: 1` with both batch sizes equal and
no `first_attempt_*` keys. A decode with VAD off, or from an older whisper
service, records nothing. To list retried runs:

```bash
docker compose exec postgres psql -U voxint -d voxint -c \
  "SELECT pipeline_run_id, finished_at, metrics->'asr_batching' FROM stage_runs
   WHERE stage = 'transcribe' AND (metrics->'asr_batching'->>'attempts')::int = 2
   ORDER BY finished_at DESC"
```

The whisper log also carries a warning line per retry (`after a GPU
out-of-memory retry: batch 16 -> 8`). The `decode config` hash on the run
detail page does not change on a retry: it identifies the deployment and its
configured `BATCH_SIZE`, while `asr_batching` says which batch produced this
transcript. The response field is documented in
[gpu-contracts.md](gpu-contracts.md#whisper-post-v1transcribe-port-8022).

#### How word timings are placed (issue #832)

The whisper service returns one flat list of words, and each segment says how
many of them it produced (`word_count`). The transcribe stage gives each
segment exactly those words. A whisper service older than #832 sends no
counts, and the stage then places each word in the segment it overlaps most
in time. That older method can put a word from an overlapping segment into its
neighbour, which leaves both lines without usable word timings. Keep the
whisper image on the same release as the rest of the stack.

Every transcribe attempt that stored word timings records the method in its
stage metrics, under `asr_word_partition`: `{"v": 1, "method": "service"}` or
`{"v": 1, "method": "time_overlap"}`. To find runs placed by the older method:

```bash
docker compose exec postgres psql -U voxint -d voxint -c \
  "SELECT pipeline_run_id, finished_at FROM stage_runs
   WHERE stage = 'transcribe'
     AND metrics->'asr_word_partition'->>'method' = 'time_overlap'
   ORDER BY finished_at DESC"
```

Runs stored before #832 have no entry and kept the time placement; they are
not rewritten. If the counts in a response do not add up, the run fails with
**transcription service sent inconsistent word timings** and nothing from
that attempt is stored. Retrying sends the same request to the same service,
so check the whisper image's version first.

#### The "possible missed speech" check (issue #837)

On a run transcribed with a vocabulary, the whisper service checks each VAD
window of the batched decode and the transcribe attempt stores the result under
`asr_missed_speech` in its stage metrics: every window with its span, speech
seconds, word count, rate, edge gaps and `reasons`
(`{"v": 1, "status": "checked", ...}`), or
`{"v": 1, "status": "malformed", "error": ...}` when the service sent a result
the client could not read. Runs without a vocabulary, on a service older than
#837, or with `vad_filter` off have no entry. The editor shows only
`low_word_rate` windows; `long_edge_gap` is stored for later scoring. Contract
details are in [gpu-contracts.md](gpu-contracts.md). To list runs with flagged
windows:

```bash
docker compose exec postgres psql -U voxint -d voxint -c \
  "SELECT pipeline_run_id, finished_at,
          (SELECT count(*) FROM jsonb_array_elements(metrics->'asr_missed_speech'->'windows') w
           WHERE w->'reasons' ? 'low_word_rate') AS flagged
   FROM stage_runs
   WHERE stage = 'transcribe' AND metrics->'asr_missed_speech'->>'status' = 'checked'
   ORDER BY finished_at DESC"
```

On the `ct2-legacy` engine (the default) the check decodes the audio and runs
VAD a second time after the decode, on prompted requests only. That extra pass
has not been timed separately: the #837 GPU runs recorded only the total wall
time of prompted and unprompted requests, which also includes the prompt's own
cost. If the check fails for any reason (that pass included), the service logs
an error and the response carries no `missed_speech` field; the transcription
is unaffected and the run shows no card.

#### What the installer applies automatically

On the GPU or ROCm tier, `scripts/install.sh` inventories every GPU on the host,
measures free VRAM, and classifies each device against built-in budget
thresholds. On multi-GPU hosts it presents a numbered list and lets you pick
which card to target. Based on the selected device, it writes a generated
`compose.hardware.yaml` with a conservative baseline and merges it into the
compose chain it launches.

**GPU inventory and classification.** The installer discovers NVIDIA GPUs via
`nvidia-smi` and AMD GPUs via `/sys/class/drm/card*/device` sysfs nodes. For
each device it reads total and free VRAM and classifies the result:

| Classification | NVIDIA threshold | ROCm threshold | Meaning |
|---|---|---|---|
| `recommended` | ≥ 8192 MiB free | ≥ 14336 MiB free | Comfortable headroom for the full suite. |
| `constrained` | 6144–8191 MiB free | 6144–14335 MiB free | Will work, but tight. The installer warns. |
| `insufficient` | < 6144 MiB free | < 6144 MiB free | Not enough for GPU inference. CPU tier suggested. |

The ROCm recommended threshold is higher because the ROCm whisper image peaks
at ~13 GiB VRAM under `BATCH_SIZE=16` (measured on real hardware).

When no GPU has enough free VRAM (for example, when a co-resident local LLM is
occupying the card), the installer recommends the CPU tier and explains why.
Just before writing the override, it re-reads VRAM to catch workloads that
started or stopped since the initial scan.

**Two read-only diagnostics** let you inspect the installer's view of your
hardware without changing anything:

```bash
./scripts/install.sh --gpu-check         # inventory + classification only
./scripts/install.sh --hardware-dry-run  # full preview: inventory, recommendation,
                                         # and the compose.hardware.yaml it would write
```

`--gpu-check` prints the GPU inventory table and the recommended tier with its
reasoning, then exits. `--hardware-dry-run` goes further: it also renders the
`compose.hardware.yaml` content for both the NVIDIA and ROCm paths, showing
device IDs, concurrency caps, and the profile comment.

**The generated override.** For any GPU that does not yet have a measured
per-card profile, the baseline caps two schedule-only levers:

```yaml
services:
  worker:
    command: celery -A voxint.worker.app worker --loglevel=INFO --concurrency=1
  whisper:
    environment:
      MAX_PENDING_REQUESTS: "1"
```

`--concurrency=1` serializes runs at the worker so the GPU services are never
asked to hold several transcriptions at once, and `MAX_PENDING_REQUESTS=1`
bounds whisper's own admission queue. Neither changes transcription output:
whisper serializes inference behind a single model lock, so concurrency and
queue depth set scheduling, not numerics. The baseline deliberately does **not**
set `BATCH_SIZE`, which does move whisper's output (it feeds the decode config),
so an automatic value has to come from a per-GPU profile that has passed the
parity gate and an out-of-memory soak on real hardware. Until such a profile
exists for your card, `BATCH_SIZE` stays at the image default and you tune it by
hand (below) if a run exhausts VRAM.

**Device pinning.** On multi-GPU hosts (or when you select a specific card
during the interactive prompt), the generated file includes per-device targeting.
For NVIDIA, that means `device_ids` with the GPU's UUID and the `!override` tag
so Compose replaces the base overlay's `count: 1` reservation rather than
appending to it. For ROCm, it pins the specific `/dev/dri/renderD*` node and
sets `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES`. This keeps model services
on your chosen card even when other GPUs are present.

The file is installer-owned: its first line carries a `# voxint:hardware-override`
marker, it is regenerated on every install run, and it is refreshed if you swap
cards. A `compose.hardware.yaml` you wrote yourself (no marker) is left untouched
and is not loaded.

Put your own hand-tuning in `compose.override.yaml`, not in the generated file.
The installer launches with an explicit file list, so it now merges your
`compose.override.yaml` last of all, letting it win over the base stack, the tier
overlay, and the hardware baseline. Precedence runs lowest to highest:
`compose.yaml`, the tier overlay (`compose.gpu.yaml`), `compose.hardware.yaml`,
then `compose.override.yaml`.

For overrides that are purely local to one host (port remaps to avoid conflicts
with other services on the same box), a gitignored `compose.local.yaml` keeps
deployment-specific details out of version control. Add it to your `.gitignore`
and append it to your `-f` chain after the other overlays so it wins last.

#### Multi-GPU hosts

The GPU overlay (`compose.gpu.yaml`) requests one GPU per model service with
`count: 1` and lets the Docker NVIDIA runtime pick which card. On a host with
several GPUs, the runtime may assign a card that is already under memory
pressure from other workloads.

The installer handles this automatically: it presents a numbered device list
and writes the selected GPU's UUID into `compose.hardware.yaml` as a
`device_ids` entry with `!override` (Compose v2.24+), so every model service
lands on the card you chose. If you need to change the pin after installation,
either re-run the installer or override it manually in `compose.local.yaml`:

```yaml
# compose.local.yaml (gitignored)
services:
  whisper:
    deploy:
      resources:
        reservations:
          devices: !override
            - driver: nvidia
              device_ids: ["2"]
              capabilities: [gpu]
  pyannote:
    deploy:
      resources:
        reservations:
          devices: !override
            - driver: nvidia
              device_ids: ["2"]
              capabilities: [gpu]
  titanet:
    deploy:
      resources:
        reservations:
          devices: !override
            - driver: nvidia
              device_ids: ["2"]
              capabilities: [gpu]
```

`device_ids` takes GPU indices (from `nvidia-smi`) or full UUIDs. Without the
`!override` tag, Compose appends to the existing `devices` list, producing two
reservation entries and unpredictable assignment.

#### Port conflicts with other services

The GPU overlay publishes each model service on `127.0.0.1` for local debug
access (`:8021` titanet, `:8022` whisper, `:8024` pyannote). If another service
on the host already occupies one of those ports, Compose fails with "port is
already allocated" and the container stays in `Created` state.

The model services communicate over the Docker network by service name, so the
host port binding is optional. Remap it in a local override:

```yaml
# compose.local.yaml (gitignored)
services:
  pyannote:
    ports: !override
      - "127.0.0.1:18024:8024"
  titanet:
    ports: !override
      - "127.0.0.1:18021:8021"
```

GPU pins and port remaps can share the same `compose.local.yaml`.

To watch the pressure these settings fight, run `voxint doctor` or read a
service's `/healthz`: both surface live per-GPU VRAM used against total,
temperature, and throttle state (see "Metrics & monitoring"). A card sitting
near its VRAM limit, or reporting a thermal or power throttle during a run, is
the signal to lower the levers below.

Three settings drive peak VRAM. Lower them when a single card is the constraint;
raise them for throughput when the card has room.

| Setting | Where | Default | What it does |
|---|---|---|---|
| Worker concurrency | worker `command:` (`--concurrency=N`) | host CPU count | How many runs the Celery worker processes at once. The stock command sets no `--concurrency`, so it defaults to the host CPU count and can drive many runs onto the GPU services in parallel. |
| `BATCH_SIZE` | whisper service `environment:` | `16` | whisper's CTranslate2 decode batch. Peak transcription VRAM is set by this, not by recording length, so it is the largest single lever. |
| `MAX_PENDING_REQUESTS` | whisper service `environment:` | `8` | How many requests whisper queues before refusing new work with `503`. A lower cap bounds how much the worker can pile onto whisper at once (see [gpu-contracts.md](gpu-contracts.md)). |

whisper reads `BATCH_SIZE` and `MAX_PENDING_REQUESTS` from the environment at
startup, so a compose `environment:` override changes them without rebuilding the
image. Worker concurrency is a command-line flag, so it is set by overriding the
worker `command:`.

To go beyond the installer's baseline, put your own settings in
`compose.override.yaml` (it merges last, so it wins). A fuller conservative
profile for one very small card also lowers `BATCH_SIZE`:

```yaml
services:
  worker:
    command: celery -A voxint.worker.app worker --loglevel=INFO --concurrency=1
  whisper:
    environment:
      BATCH_SIZE: "4"
      MAX_PENDING_REQUESTS: "1"
```

`--concurrency=1` serializes runs so the GPU services are never asked to hold
several transcriptions at once; `BATCH_SIZE=4` and `MAX_PENDING_REQUESTS=1` cap
whisper's own peak and queue. This trades throughput for stability: a run that
would have shared the card now waits its turn. whisper already serializes
inference behind a single model lock, so lowering `--concurrency` changes
scheduling, not the transcription result. On a card with spare VRAM, raise the
batch and concurrency back up.

`--concurrency=1` on a single worker also serializes the stages that never
touch the GPU: while one run's LLM enhancement is in flight, the card sits
idle and the next run cannot start transcribing. The two execution lanes (see
[architecture.md](architecture.md#execution-lanes-and-queues)) remove that
cost. Split the worker in the same override: the GPU lane keeps
`--concurrency=1`, and a second worker drains the `post` queue (LLM
enhancement, finalize, and the LLM-bound asset/research jobs) concurrently.
Translation and LLM clean-up jobs stay on the default `celery` queue, so the
GPU-lane worker runs them:

```yaml
services:
  worker:
    command: celery -A voxint.worker.app worker --loglevel=INFO -Q celery --concurrency=1
  worker-post:
    image: ghcr.io/bengizmo/voxint:${VOXINT_IMAGE_TAG:-0.38.0}
    pull_policy: missing
    command: celery -A voxint.worker.app worker --loglevel=INFO -Q post --concurrency=2
    restart: unless-stopped
    env_file:
      - path: .env
        required: false
    environment:
      DATABASE_URL: postgresql+psycopg://${POSTGRES_USER:-voxint}:${POSTGRES_PASSWORD:-voxint}@postgres:5432/${POSTGRES_DB:-voxint}
      REDIS_URL: redis://redis:6379/0
      MEDIA_ROOT: /data/media
    volumes:
      - ${MEDIA_ROOT:-./media}:/data/media
    depends_on:
      migrate:
        condition: service_completed_successfully
      redis:
        condition: service_healthy
```

The new `worker-post` service inherits nothing from the base `worker` service,
so the override must repeat its image, environment, volume, and dependencies.
With no `-Q` flag at all (the stock command), one worker consumes both queues
and behavior is unchanged; the split is purely a deployment choice.
If your existing worker command sets `-Q`, drop the flag or use
`-Q celery,post`; otherwise the `post` queue has no consumer.

The installer's conservative baseline (above) is the safe-by-default sizing from
issue #96 for the two schedule-only levers. Measured per-GPU `BATCH_SIZE` profiles
are still landing behind the parity gate; until one exists for your card, tune
`BATCH_SIZE` by hand when the stock overlay runs out of memory.

#### PyTorch allocator assert on a shared GPU (issue #111)

Under heavy VRAM pressure (for example a card that also serves another CUDA
workload), a titanet or pyannote request can fail with an internal PyTorch
assert instead of a plain out-of-memory error:

```text
RuntimeError: !block->expandable_segment_ INTERNAL ASSERT FAILED at "../c10/cuda/CUDACachingAllocator.cpp"
```

The service returns `500` for that request and the run fails at its current
stage. This is an upstream PyTorch bug in the `expandable_segments` allocator
mode, which both CUDA images enabled through 0.21.0. The reproduced case was
titanet on a card shared with another CUDA workload, where long recordings hit
the assert on every retry; pyannote shipped the same allocator mode and
carries the same exposure. Retrying the run or restarting the service does not
help while the mode is enabled.

Releases after 0.21.0 drop `expandable_segments` from both images and keep
the rest of each image's allocator tuning. On an affected image, apply the
same change without rebuilding by overriding the allocator mode in your
compose override:

```yaml
services:
  titanet:
    environment:
      PYTORCH_CUDA_ALLOC_CONF: "max_split_size_mb:256,garbage_collection_threshold:0.7"
  pyannote:
    environment:
      PYTORCH_CUDA_ALLOC_CONF: "max_split_size_mb:512,garbage_collection_threshold:0.8"
```

Then recreate the two services with your full compose file chain (the GPU
services are defined in `compose.gpu.yaml`, and using `-f` at all means the
override must be listed explicitly):

```bash
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.override.yaml up -d titanet pyannote
```

and retry the failed run (the **Retry** button on its page).

### Sharing the GPU with a local LLM (issue #748; off by default)

When the GPU cannot hold the model services and a local LLM server at the same
time, GPU sharing lets them take turns: Voxint borrows the GPU for
transcription and diarization, then hands it back for LLM work. It needs a
small broker on the host that stops and starts the other service, the
`compose.gpu-phase.yaml` overlay, and `GPU_PHASE_ENABLED=true`. The overlay's
`gpu-phase` service runs the phase task; without it the phase never changes and
recordings stay queued. While it is on,
model services stopped for the language model's turn are reported as off, not
as failures, and `voxint gpu-phase status|audio-now|release` shows and steers
the current phase. Setup, the broker HTTP contract, settings and failure
recovery: [gpu-sharing.md](gpu-sharing.md).

### Schema migrations

A one-shot `migrate` service runs `alembic upgrade head` after Postgres is
healthy; the API and worker only start once it exits successfully. `migrate`
showing `Exited (0)` in `docker compose ps -a` is the **success** state, not
a crash. It re-runs on every `docker compose up` and no-ops when the schema
is already at head. That is how you apply new revisions after pulling a new
image: `docker compose up -d` again. Note this is startup ordering, not a
zero-downtime upgrade protocol: an `up` that doesn't recreate an
already-running API/worker won't restart them around the migration.

Some revisions rewrite existing rows. Revision 0079 stores whether each
speaker is an unnamed voice Voxint saved by itself, and which recording and
label it came from, working both out from the ledger as it upgrades.

**Before upgrading to 0079, stop the worker and beat** (and the api). A worker
still running the old version saves new voices without the flag, and they read
as named people from then on:

```bash
docker compose stop api worker beat
docker compose up -d     # runs migrate, then starts the new api, worker and beat
```

The migration locks the speakers table while it works, and fails instead of
waiting if it cannot get the lock within 30 seconds; run it again once nothing
else is writing.

If an old worker did run during the upgrade, this lists the voices it saved
without the flag (a `Voice N` created by auto-enrollment that nobody has
named and that has no stored source):

```bash
docker compose exec postgres psql -U voxint -d voxint -c \
  "SELECT DISTINCT s.id, s.display_name FROM speakers s JOIN adjudication_decisions d ON d.speaker_id = s.id AND d.operator = 'system:auto_enroll' AND d.decision = 'auto_enroll' AND d.transcript_segment_id IS NULL AND d.created_at = s.created_at WHERE NOT s.is_placeholder AND s.source_label IS NULL AND s.display_name ~ '^Voice [0-9]+$' AND NOT EXISTS (SELECT 1 FROM speaker_name_events e WHERE e.speaker_id = s.id)"
```

and this stores what the new worker would have. It picks the recording and
label the way the upgrade does: when one pass ruled two labels onto the new
voice and its records can't tell which label saved it, the label stays empty.

```bash
docker compose exec postgres psql -U voxint -d voxint -c \
  "WITH creating AS (SELECT s.id AS speaker_id, d.pipeline_run_id, d.diarization_label, EXISTS (SELECT 1 FROM auto_enroll_evidence e WHERE e.pipeline_run_id = d.pipeline_run_id AND e.diarization_label = d.diarization_label AND e.decision = 'created' AND e.created_at = d.created_at) AND NOT EXISTS (SELECT 1 FROM adjudication_decisions later WHERE later.pipeline_run_id = d.pipeline_run_id AND later.diarization_label = d.diarization_label AND later.decision = 'auto_enroll' AND later.operator = 'system:auto_enroll' AND later.transcript_segment_id IS NULL AND later.created_at > d.created_at) AS proven FROM speakers s JOIN adjudication_decisions d ON d.speaker_id = s.id AND d.operator = 'system:auto_enroll' AND d.decision = 'auto_enroll' AND d.transcript_segment_id IS NULL AND d.created_at = s.created_at WHERE NOT s.is_placeholder AND s.source_label IS NULL AND s.display_name ~ '^Voice [0-9]+$' AND NOT EXISTS (SELECT 1 FROM speaker_name_events ev WHERE ev.speaker_id = s.id)), chosen AS (SELECT speaker_id, count(DISTINCT pipeline_run_id) AS runs, min(pipeline_run_id::text)::uuid AS run_id, CASE WHEN count(*) = 1 THEN min(diarization_label) WHEN count(*) FILTER (WHERE proven) = 1 THEN min(diarization_label) FILTER (WHERE proven) END AS label FROM creating GROUP BY speaker_id) UPDATE speakers s SET is_placeholder = true, source_media_id = CASE WHEN c.runs = 1 THEN r.media_item_id END, source_label = CASE WHEN c.runs = 1 THEN c.label END FROM chosen c LEFT JOIN pipeline_runs r ON r.id = c.run_id WHERE c.speaker_id = s.id"
```

Troubleshooting:

```bash
docker compose logs migrate            # why did it fail?
docker compose run --rm migrate        # run the migration step by hand
```

## Operating the pipeline

Media lives under `MEDIA_ROOT` (compose mounts `./media` by default). The
CLI runs inside the api/worker image or on a bare host with the same env:

```bash
docker compose exec api voxint submit path/to/file.mp3   # local path relative to MEDIA_ROOT; prints run id
docker compose exec api voxint fetch <url>               # yt-dlp URL ingestion (reads the URL from stdin if omitted)
docker compose exec api voxint status <run-id>           # run state + per-stage attempt ledger
docker compose exec api voxint requeue <run-id>          # re-enter a FAILED run at its failed stage
docker compose exec api voxint restart <run-id> [--from-stage STAGE] [--yes] [--acknowledge-label-risk]
docker compose exec api voxint list                      # recent runs, newest first (--status, --limit, --json)
docker compose exec api voxint export <run-id> --format srt   # export a transcript (see below)
docker compose exec api voxint doctor                    # read-only preflight for every dependency
docker compose exec api voxint fillers show              # filler presets, your add/keep lists and their sources
docker compose exec api voxint gpu-phase status          # GPU sharing phase and waiting work (docs/gpu-sharing.md)
docker compose exec api voxint stats                     # aggregate health/throughput (--since, --json)
docker compose exec api voxint watch <run-id>            # follow a run until it stops (--interval, --timeout)
docker compose exec api voxint speakers auto-enroll-backfill --dry-run  # preview auto-enrollment on existing runs
docker compose exec api voxint speakers dedup --dry-run               # report probable duplicate speakers (merge with --apply)
docker compose exec api voxint speakers reconcile --dry-run           # re-derive proposals for cold-start-affected runs (apply with --apply)
docker compose exec api voxint speakers name <run-id>                 # list a run's voices; add <voice> "<Name>" to name one (see below)
```

`submit` records the media item, creates a run, and enqueues it for the
worker; the CLI never executes a stage itself. `fetch` does the same for a
remote URL, recording it as `MediaItem.source_url`, and the worker's ACQUIRE
stage downloads it (see below). `status` shows the run's current state plus every
stage attempt with its error, straight from the persisted ledger. `list`
enumerates runs (the same query as the `/runs` page); `--json` prints a machine-
readable array.

`submit`, `fetch`, and `requeue` all commit the durable run **before**
publishing the broker task, and degrade cleanly if the broker (Redis) is down,
exactly like the HTTP API. The run id (or `requeued <id>`) is printed to
stdout *before* the publish, so a broker outage never costs you the id; the
publish failure is reported as a `warning:` on **stderr** and the command still
exits `0`, leaving the run `QUEUED` for the recovery sweep to re-enqueue once
the broker returns (see "Failure lanes and recovery"). A genuine bug in the
publish path still raises. With `submit --wait`, a deferred enqueue prints a
note that polling will wait for the sweep before the run advances.

**`voxint doctor`** probes every dependency without changing anything: Postgres
(`SELECT 1`), Redis (`PING`), and each model service's `/healthz` (reporting its
compute `device`, e.g. `rocm`/`cpu`) are **hard** checks, and the command exits
non-zero if any is down. The Hugging Face token (`HF_TOKEN`, validated via
whoami) and the LLM endpoint (only when `LLM_ENABLED`) are **advisory**: reported
but never failing the exit code, because the default install needs neither. No
credentials, tokens, or connection URLs are printed. When `YTDLP_ENABLED` is
true (the default), doctor also checks for Deno on `PATH`: yt-dlp's JS
challenge solver (`yt-dlp-ejs`) requires a Deno runtime, and sites like YouTube
will reject downloads without it. Docker images bundle Deno; native installs
should install it separately (`curl -fsSL https://deno.land/install.sh | sh`).
The advisory `filler list` line says where the add and keep lists come from,
for example `preset en-1; additions from settings (2), overriding the
environment; keeps: none`. It warns `could not read the saved settings; only
the environment's lists are known` when the saved settings cannot be read, and
warns when the saved list is not valid, because filler-dropping exports are
refused until it is saved again.
After the checks it prints an advisory hardware-telemetry section (aggregated GPU utilization, VRAM,
temperature and throttle state, plus each service's admission depth) read from
the same `/healthz` `resources` block described under "Metrics & monitoring". A
telemetry failure never changes the doctor verdict.

**`voxint watch <run-id>`** follows a run until it stops advancing, printing a
live status line to **stderr** (so the run id stays clean on stdout). It exits
`0` completed, `1` failed/cancelled, `2` on a missing run, `3` awaiting
adjudication (the automated stages finished and a human ruling is needed; the
state machine can still resume it, so it is not "success"), and `124` on
timeout. `--interval` (default 2s) and `--timeout` (default 3600s) tune the
poll; each poll opens a fresh session so it observes the worker's commits.
**`voxint submit --wait`** composes submit + watch: it enqueues, prints the run
id, then follows the new run with the same loop and exit codes.

### Domain packs (issue #11)

A **domain pack** supplies domain vocabulary, speaker name seeds, and LLM prompt
fragments (see `docs/domain-packs.md` for the manifest and what each field
shapes). The bundled `generic` pack is the zero-config default, so this is
optional. Two env knobs are the shipped operator surface:

```bash
# One default pack applied to every run:
DOMAIN_PACK_PATH=/data/voxint/packs/newsroom

# Or a library of named packs (one child folder each, resolved by manifest name):
DOMAIN_PACKS_DIR=/data/voxint/packs
```

With `DOMAIN_PACK_PATH` unset, only the bundled `generic` pack is used. Each run
**freezes** the pack it was submitted with (`pipeline_runs.domain_pack`, migration
0017), so editing a manifest on disk never changes a past run's transcription or
enrichment. A manifest change takes effect on the *next* run.

> Per-**folder** assignment (`{media_folder → pack_name}`) is editable in the
> console (issue #63): the setup wizard's media step and **Settings → Media
> folders** host a folder browser with a per-folder domain-pack picker. A
> per-**submission** pack override remains a backend-only capability. The default
> pack (`DOMAIN_PACK_PATH`) stays the installation-wide fallback.

**Deterministic corrections (epic #78).** A pack may also declare a `corrections:`
list of literal `find → replace` rules that the `enhance_match` stage applies with
no model, composed with the optional LLM enhancement through a raw-gated dual pass
(#82). An operator can author their **own** rules from **Settings → Corrections**
(#84) without editing a manifest; those live per deployment in
`app_settings.corrections` (migration **0029**) and, at submit time, are **unioned
onto the resolved pack and frozen** into the same `pipeline_runs.domain_pack`
snapshot, so one frozen pack drives both the correction and its review-console
provenance (#83). The per-segment trail the console reads back is
`transcript_segments.correction_trace` + `corrector_version` (migration **0028**).
A colliding operator rule is refused: at author time against the default pack,
and visibly at submit-time freeze for a differently-scoped folder pack (never a
silent drop; on the ingest routes this surfaces as a plain-language 422, on the
CLI as exit 2, and the watch-folder sweep logs-and-skips the offending file rather
than stalling). See `docs/domain-packs.md` for the rule schema and semantics.

### Metrics & monitoring

**`voxint stats`** prints an aggregate, read-only snapshot: run counts by status,
failed stage *attempts* per stage, average per-stage duration over finished
attempts, roster size, and runs created within a window. `--since` accepts a
relative span (`24h`, `7d`) or an ISO-8601 datetime (default 24h); `--json`
emits a stable object for scripting. It also appends the aggregated hardware
snapshot (see "Hardware resource telemetry" below), under a `resources` key in
`--json`.

```bash
docker compose exec api voxint stats --since 7d          # human table
docker compose exec -T api voxint stats --json           # machine-readable
```

The same aggregates are exposed for Prometheus at **`GET /metrics`** (text
exposition format 0.0.4). It sits on the authenticated router, so scrape it with
Basic Auth, which keeps the "everything but `/healthz` authenticates" invariant
with no extra flag or token. Every `RunStatus`/`Stage` series is zero-filled so a
series never vanishes between scrapes; the one windowed gauge names its window
(`voxint_runs_created_24h`). A scrape config on the monitoring host:

```yaml
scrape_configs:
  - job_name: voxint
    metrics_path: /metrics
    basic_auth:
      username: ${VOXINT_USER}
      password: ${VOXINT_PASSWORD}
    static_configs:
      - targets: ["voxint-host:8090"]   # the operator's voxint API address
```

Exposed series (all gauges, recomputed from the database per scrape, so none
carry a counter-style `_total` suffix): `voxint_runs{status}`,
`voxint_stage_failures{stage}`, `voxint_stage_duration_seconds{stage}` with a
companion `voxint_stage_duration_attempts{stage}` (so "no finished attempts" is
distinguishable from a genuinely 0-second average), `voxint_roster_speakers`, and
`voxint_runs_created_24h`.

For a human at the console, the **Home** page (`GET /`) leads with a task-first
spine: needs-attention cards for **Continue review** (the canonical
review-backlog count), **Unidentified voices**, and **Failed runs** (each count
derived from the queue or figures it links to, so they cannot disagree), then
quick actions and the activity counts (**media added, runs started, speakers
enrolled**) with an hour / day / week / all-time window switch. The counts share
their query functions with `voxint stats`, so the two surfaces agree for the
same cutoff; a malformed `?window=` degrades to the day window and says so. A
recent-activity list (runs started, runs finished or failed, speakers enrolled)
closes the page. The cards render on page load and refresh only on a full
reload, so every count is a plain figure, never styled as live.

The old `/dashboard` page folded into Home and now issues a permanent redirect
to `/`. Its per-status and stage-timing HTML tables are retired; the same
figures remain on `GET /metrics` and `voxint stats` (raw identifiers there,
plain language in the console).

#### Hardware resource telemetry

Separately from the database aggregates above, each model service reports its own
hardware state on `GET /healthz` as an additive `resources` block: GPU
utilization, VRAM used against total, temperature, throttle state and decoded
reasons, an `admission` block (in-flight and rejected request counts), and a
host-visible CPU advisory. The full wire shape and its guarantees are in
[gpu-contracts.md](gpu-contracts.md); the two service-side knobs are:

| Env var | Where | Default | What it does |
|---|---|---|---|
| `VOXINT_TELEMETRY_ENABLED` | model service `environment:` | `1` | Set to `0` to turn the background sampler off; GPU telemetry then reports `disabled`. |
| `VOXINT_TELEMETRY_INTERVAL_SECONDS` | model service `environment:` | `5` | Background sample cadence, clamped to 0.5-3600. `/healthz` always serves the cached sample, never a live probe. |

Telemetry is fail-soft and never affects readiness: with no NVIDIA GPU or no NVML
the GPU fields report `unsupported`, and a healthy model still answers `200`. The
GPU is resolved by UUID, so three services sharing one physical card report the
same device rather than three.

The app aggregates the three services' blocks into one view (deduplicating a
shared GPU by UUID) behind a short single-flight cache, so a browser poll across
several tabs never fans out concurrent live probes. One app-side knob controls
the cache:

| Env var | Default | What it does |
|---|---|---|
| `RESOURCE_STATUS_TTL_SECONDS` | `10` | How long the aggregated resource view is cached before the app re-probes the services. `0` probes live on every read. |

This one aggregated snapshot renders on every surface: `voxint doctor` and
`voxint stats` print it (the per-GPU readout plus each service's admission
depth), `voxint stats --json` carries it under a `resources` key, `GET /metrics`
appends `voxint_gpu_*` and `voxint_service_admission_*` gauges, and the console
renders it in two places.

The **Resources** page (sidebar: **Hardware**) opens with a compact hardware
strip, refreshed on its 15s poll. It is deliberately quiet: it shows each GPU's activity
(idle / working / busy, never an alarm, since 100% during a transcription is
healthy) and raises an amber warning only for the two conditions an operator can
act on, each with one plain-language remedy:

- The driver reports the GPU is thermally throttling (improve airflow, let it
  cool). A high temperature that is not throttling is shown on the resource page
  but does not warn.
- A service's admission queue is currently full (wait for current work to
  finish). A past rejection with a now-idle queue does not warn.

High VRAM is not a warning: the models hold a resident footprint, so a
percentage is not an honest predictor of an out-of-memory failure. When no
service reports telemetry the strip says "hardware status unavailable" rather
than claiming all-clear.

The **Status** page (`GET /settings/status`, authenticated, 15s htmx refresh) is
the fuller live view behind the strip. It shows up to five hardware gauges:
Processor (load-average percentage), Memory (used / total), and Disk (media
root partition used / total) are always present; Graphics card (GPU
utilization) and Graphics memory (VRAM used / total) appear when a GPU is
available. CPU, memory, and disk are read from the host without extra
dependencies (`os.getloadavg`, `shutil.disk_usage`, and memory from
`/proc/meminfo` on Linux or `sysctl hw.memsize` plus `vm_stat` on macOS, where
free and inactive pages count as available); GPU metrics come from
the model services' `/healthz` telemetry. A "Parts of Voxint" component
list shows live health for the console, each model service, the database, the
job queue, and the two AI lanes as separate rows: "Bundled AI model" (the
optional local model, probed only when active) and "Your own AI endpoint"
(probed only when a deliberate endpoint is configured; an untouched default
reads "not configured" rather than raising a false alarm, with a primary
"Turn on" or "Set up" button as applicable). The banner includes an install summary with GPU acceleration status
and a "Check for updates" link to the GitHub releases page. The page is
reachable from the sidebar "Hardware" shortcut; the older `GET /resources`
address still works and redirects here. Warnings are warn-only in v1; the NVIDIA
driver already protects the hardware, so Voxint advises rather than pausing
work.

### Exporting transcripts

Every run's speaker-attributed transcript exports in six formats, from the CLI
or over HTTP. Both paths share the same formatters, so a downloaded file and a
piped export are byte-identical.

**Voice names that clash (#846).** Every reader of a run's speaker names (the
transcript, the editor and its JSON, every export format except `rttm`, the run
assets' source and hash, the search index, `/api/v1`, `voxint speakers
name`, Explore search results and their CSV, and saved quotes and their CSV)
goes through one function, `voxint.adjudication.voice_names`. When two
voices in one run would read the same, compared with `str.casefold`, it adds a
qualifier to the roster side. Before that, an unnamed auto-saved placeholder
that a label of the run resolves to shows that recording's own `Voice N`, not
its stored name (#880): when several labels resolve to it, the label the
auto-enroll ruling is on, else the lowest-numbered one. The label payloads send
that number as `speakerName` and never show the stored name: they mark the
voice with `unnamedSaved`, name the recording it was saved from in `savedFrom`
when that is another recording still in the library, and keep the stored name
in `speakerSearchName` only so a picker finds the voice by it (#935). The
naming plan carries the shown name as `shownName`, and once a person renames
it, it shows its name. A placeholder
that only a per-line override names keeps its stored name and the rule below.
Readers that list lines from many runs (Explore, the quote board, both CSV
files) call `line_names`, which loads every input for all of a page's runs at
once (a fixed number of queries however many recordings the page hits), and
carry the recording it was saved from as `speaker_saved_from`. A saved quote's `speaker_name` column keeps
what the result showed when it was saved; the board and its CSV show the line's
current name instead, so renames show there. Both CSV files end with a
`speaker_list_name` column: the resolved speaker's speakers-list name
(`Speaker.display_name`), empty when the line has no speaker. One saved voice
has the same value in every recording, but it is not a key: display names are
not unique, and a split-line hit that covers several voices joins their names
(`Ada / Priya`). `speaker_name` is the on-screen name, which two voices from
different recordings can share. On a split line, a hit or quote takes the name
of the piece that holds it, as the transcript shows that piece. A hit that
crosses pieces with different voices lists each one, such as `Ada / Priya`, and
so does a hit that cannot be placed (the text was corrected after the split)
on a line whose pieces' voices differ. Each hit's `speaker_id` is the resolved (canonical) speaker, and the
Explore speaker filter follows the same resolution in SQL: the line's
whole-line ruling, else the label's effective ruling with undone rulings
skipped, else a grounded voice match, with merged speakers included. A split
line also matches when one of its pieces is ruled to the speaker; the page then
keeps only hits in that speaker's piece. The same happens for a line whose
newest piece ruling is left over from a split that was since joined: the SQL
still matches it, but the line now reads as one voice, so the hit is dropped.
Either way the post-filter runs after the page's limit and offset, so the
match count and the pager can include such lines, and a filtered page can
hold fewer hits than the page size, or none.

| Voices that read the same | Shown |
|---|---|
| An unnamed label ("Voice 2" from `SPEAKER_01`), or a placeholder shown by its label, and a roster speaker named "Voice 2" (a person's chosen name, or a placeholder only an override names) | the label keeps `Voice 2`; every such roster speaker shows `Voice 2 (saved voice)` |
| Only roster speakers, an unnamed auto-saved placeholder only an override names among them (stored names are unique, so they differ in case) | the placeholder shows `(saved voice)`; a name a person chose stays plain |
| Only roster speakers a person named, differing in case | no qualifier (the text already differs) |
| A roster speaker whose stored name already ends in ` (saved voice)` (saved before such names were refused), beside another voice that reads the same once that ending is set aside | it gets the qualifier too: `Voice 2 (saved voice) (saved voice)` |
| A voice ruled Not a person or Can't tell (`Voice 2 (not a person)`, `Voice 2 (can't tell)`) | not a clash |

A run's voices are its label states, every label its lines carry that has no
state (it still prints `Voice N`), and every speaker an active per-line or
word-range override names where that override still shows: a word-range
override whose range is no longer a piece of its line, or a whole-line
override every piece hides, is not a voice. Labels resolving to one speaker are
one voice. Qualified names carry one ` (saved voice)` and the stored-ending case
carries two or more, so no two voices' shown names can match. The
rule reads who the voices are, never their order. Stored names never change and
there is no migration. A run with no clash renders byte for byte as before;
a clashing run's text and its run-asset source hash change once, so its
summaries and topic lists show as out of date until regenerated, and change
again when the clash ends.

```bash
docker compose exec -T api voxint export <run-id> --format srt   > out.srt
docker compose exec -T api voxint export <run-id> --format vtt   > out.vtt
docker compose exec -T api voxint export <run-id> --format json  > out.json
docker compose exec -T api voxint export <run-id> --format rttm  > out.rttm
docker compose exec -T api voxint export <run-id> --format txt   > out.txt
docker compose exec -T api voxint export <run-id> --format txt --style reading > reading.txt
docker compose exec -T api voxint export <run-id> --format txt --style clock   > timed.txt
docker compose exec -T api voxint export <run-id> --format md    > out.md
docker compose exec -T api voxint export <run-id> --format md --no-timestamps > reading.md
docker compose exec -T api voxint export <run-id> --format md --style blocks > blocks.md
```

- `--format`: `srt` (SubRip), `vtt` (WebVTT), `json` (array of
  `{start_seconds, end_seconds, speaker, text}`, plus `voices` on a segment
  with an in-line speaker change; see "Speaker changes inside a segment"
  below), `rttm` (NIST diarization
  format), `txt` (bracketed plain text), or `md` (Markdown laid out as speaker
  turns, `[HH:MM:SS] **Name:** text`, under a title heading; see "The `turns`
  Markdown style" below). Default `txt`.
- `--text corrected|enhanced|raw`: which transcript variant to render (default
  `corrected`, the operator-effective text with review corrections applied over
  the enhanced or raw fallback; `enhanced` is the LLM-cleaned pipeline text
  before corrections; `raw` is the immutable ASR output). Ignored for `rttm`,
  which carries raw diarization labels, not attributed text.
- `--no-timestamps`: drop the per-line time column (default `txt`), or the
  paragraph timestamps and minute markers (`md`, and `txt` with `--style turns`),
  for a clean reading copy. Ignored for the other formats, whose timing is
  structural, and for `txt --style reading` and `txt --style clock`, which fix
  their own timing.
- `--style turns|blocks|reading|clock`: the layout, for `md` and `txt`. On
  `md`, `turns` is the default and is described below. `blocks` is the layout
  from before 0.51: a `##` speaker heading per contiguous same-speaker run over
  a `>` blockquote paragraph, with a per-paragraph `[start-end]` time range
  gated by the timestamps flag. On `txt`, the styles are `turns` and the two
  named profiles `reading` and `clock`, and none of them is the default: without
  `--style`, `txt` keeps its one line per segment with bracketed seconds. See
  "Plain text in the `turns` layout" and "Named plain-text profiles" below.
  Passing `--style` with any other format is an error (`style applies to the md
  and txt formats only`), and so is a style the format does not take, such as
  `--style blocks` with `txt` (`unknown style 'blocks' for txt; valid: turns,
  reading, clock`) or `--style reading` with `md` (`unknown style 'reading';
  valid: turns, blocks`).
- `--drop-fillers`: remove standalone English fillers from a turns export
  (`--format md`, or `--format txt` with `--style turns` or `--style reading`).
  See "Fillers" below.
- `--drop-repeats`: remove an immediately repeated English function word or word
  pair, such as `the the`, from a turns export (`--format md`, or
  `--format txt` with `--style turns` or `--style reading`). See "Repeats"
  below.
- `-o PATH`: write to a file instead of stdout (refuses to overwrite an
  existing file unless `--force`).

The same exports are available over HTTP at
`GET /review/{run_id}/export.{txt,md,srt,vtt,json,rttm}` (add `?text=raw` for the
raw variant, `?timestamps=false` on `txt`/`md` for the reading copy, or
`?style=blocks` on `md` for the older layout, `?style=turns` on `txt` for
plain-text paragraphs, `?style=reading` or `?style=clock` on `txt` for the
named profiles, or `?fillers=drop` and `?repeats=drop` to remove fillers
and repeated words from a turns export, or `?marks=apply` to leave out only
the words marked Omit, in any of the five transcript formats; see "Word
marks" below). The
`/api/v1/runs/{run_id}/transcript` route takes the same `style`, `fillers` and
`repeats` parameters with `format=md` or `format=txt`. `keep` is the default
for both filters. For an existing run, on either route, these return 422:

| Request | Message |
|---|---|
| `style` with `srt`, `vtt`, `json` or `rttm` | `style applies to the md and txt formats only` |
| a `txt` style other than `turns`, `reading` or `clock`, including two joined (`reading,clock`) | `unknown style 'blocks' for txt; valid: turns, reading, clock` |
| an `md` style other than `turns` or `blocks` | `unknown style 'reading'; valid: turns, blocks` |
| a non-empty `fillers` or `repeats` outside a turns layout (including `txt` without a style and `txt` with `style=clock`) | `fillers applies to md turns, txt turns and txt reading only` (or `repeats ...`) |
| `fillers=drop` or `repeats=drop` with `lang` | `fillers cannot be combined with a translation` (or `repeats ...`) |
| `text=cleaned` with `lang` (console routes only) | `a translation cannot be combined with the cleaned variant` |
| `text=cleaned` with `fillers=drop` or `repeats=drop` (console routes only) | `fillers cannot be combined with the cleaned variant` (or `repeats ...`) |
| a `marks` value other than `ignore` or `apply` (console routes only) | `unknown marks value 'yes'; valid: ignore, apply` |
| `marks=apply` on `rttm` (console routes only) | `marks apply to the transcript formats only, not rttm` |
| `marks=apply` with `lang` or `text=cleaned` (console routes only) | `marks cannot be combined with a translation` (or `with the cleaned variant`) |

Releases up to 0.51 worded the first and third messages as `style applies to
the md format only` and `fillers applies to the md turns style only`. Before
the named profiles, the second read `valid: turns` and the filter message
`fillers applies to md turns and txt turns only`.
RTTM uses the run's UUID as the file id and the raw diarization labels
(`SPEAKER_00` …), so it round-trips against diarization scoring tools, and it
deliberately does **not** substitute adjudicated speaker names.

#### The `cleaned` text variant (issue #758; needs the LLM)

`text=cleaned` exports the run's current LLM clean-up: a deletions-only copy of
the corrected text, generated on demand from the LLM clean-up page
(`/runs/{run_id}/cleanup`, see
[Clean up with the LLM](how-to/cleaning-up-with-the-llm.md)). It is accepted
only by the console routes, `GET /review/{run_id}/export.{txt,md,srt,vtt,json}`.
The `/api/v1` transcript route and `voxint export --text` refuse it, and it is
never a default or a fallback, so every other export is byte-identical whether
or not a clean-up exists.

- Segment formats (`txt` without a style or with `style=clock`,
  `md --style blocks`, `srt`, `vtt`, `json`) substitute each line's stored
  cleaned text. Cue timing is unchanged.
- Turns layouts (`md`, `txt` with `style=turns` or `style=reading`) apply the stored deletions
  as word-level omits through the same projection as the reviewed turns
  export, so speaker attribution matches it exactly. The #757 word marks and
  the filler list are not applied.

Besides the 422s above, the export returns 409 when:

| Situation | Message |
|---|---|
| no clean-up exists | `This recording has no LLM clean-up yet. Generate one on the LLM clean-up page first.` |
| the only clean-up is being generated | `The LLM clean-up is still being generated. Try again when it finishes.` |
| the transcript text changed since the clean-up was made (an edit or split; a speaker rename, filler-list change or word mark does not count) | `The LLM clean-up is out of date because the transcript changed after it was made. Generate it again on the LLM clean-up page, then try again.` |

A current clean-up stays exportable while a regeneration runs. The freshness
check and the render read one `REPEATABLE READ` snapshot. Generation details
(validation, protected words, the worker task) are under
"LLM clean-up" below.

#### Media metadata backfills

`voxint media backfill-hashes` fills missing content hashes from source files.
`voxint media backfill-recorded-dates [--dry-run]` fills missing recording dates
from each source file's Apple creation date tag. It checks only rows with no
recording date and skips purged media. Missing files are listed, and files with
no usable tag stay empty. Each date is committed separately, so an interrupted
sweep keeps its progress. Use `--dry-run` to list the media IDs and dates that
would be set without writing anything. Existing dates are kept.

#### Speaker changes inside a segment

The word-level speaker projection behind the `turns` style (below) can find a
speaker change inside one whisper segment. Every export gives each word range
to its own voice (#872), so the formats agree:

| Format | A segment with an in-line speaker change |
|---|---|
| `txt` (default), `txt --style clock`, `md --style blocks` | One line (or paragraph share) per voice. |
| `txt --style turns`, `txt --style reading`, `md` (turns) | Unchanged: these layouts were already per word. |
| `srt`, `vtt` | One caption per voice at least; a speaker change always starts a new caption. |
| `json` (`/review/{id}/export.json`, `/api/v1/runs/{id}/transcript`, the `segments` of `/runs/{id}/export.json`) | The segment object keeps its four keys and values, and gains `voices`: an ordered array of `{start_seconds, end_seconds, speaker, text}`, one per voice. |

The JSON form is additive on purpose: a consumer that ignores `voices` reads
exactly what it read before, and `schema_version` stays 2. A segment without a
speaker change has no `voices` key, so its bytes are unchanged.

Timing of the parts: the first part starts at the segment's start and the last
ends at the segment's end. In between, a part starts at its first word's
recorded start and ends at its last word's end, clamped so parts never overlap
or leave the segment. Part text is the words joined with outer whitespace
trimmed.

What divides a segment is the projection's E5 rule: only a whole segment with
two or more word identities and text that maps onto the words (T1 or T2). A
segment you ruled as a whole (**Just this segment**), a split child, a segment
without usable word timings and reworded text all stay whole. Translations and
the LLM clean-up variant replace the text, so their segment-level exports keep
every segment whole. In `md --style blocks`, a neighbouring segment by the same
voice joins the split part's paragraph (the layout's normal merge), so its block
and time range change too. The segment layouts refuse `fillers` and
`repeats` (422). With `marks=apply`, a divided segment's parts drop the Omit-marked
words and take the kept words' times: a part left with no word drops, and
neighbouring parts by the same voice then join. When only the segment's own
speaker is left, the segment is an ordinary line with no `voices`; when only
another voice is left, `voices` holds that one part and the segment prints under
it. Captions are cut from the kept words only. When the marks-applied text no
longer maps onto the kept words, the segment stays whole under its speaker. Highlights and their pull quotes still resolve against
whole lines.

#### Subtitle captions

`srt` and `vtt` cut each line (or voice part) into captions. The limits are
constants in `src/voxint/export/captions.py`, not settings:

| Constant | Value | Meaning |
|---|---|---|
| `MAX_LINE_CHARS` | 42 | Characters per caption row, the inline speaker name included. |
| `MAX_CAPTION_LINES` | 2 | Rows of caption text. |
| `MAX_CAPTION_SECONDS` | 7.0 | Longest time a caption is shown. |
| `MIN_CAPTION_SECONDS` | 1.0 | Shortest a caption is held when the next one allows it. |

Rules:

- A line whose text fits the rows and whose span is at most 7 s is one caption
  with the line's own start and end.
- Otherwise words are added until the next one would break a limit. The cut then
  moves back to the last sentence end, else the last `,` `;` or `:`, when that
  keeps at least half the caption's text. Words are the projection's word units,
  so a glued token never splits from its word.
- The first caption starts at the line's start (at its first word instead
  when that word alone would end more than 7 s after the line's start), later
  ones at their first word's start. A caption runs until the next one starts (the line's end for the
  last) when that is within 7 s; otherwise it ends at its last word, held to at
  least 1 s when the gap allows and capped at 7 s. Captions never overlap.
- Every cut caption gets at least 1 s before the next one starts. A caption
  that would get less joins the caption before it (else the one after) when
  the joined words still fit 2 rows of 42 characters and 7 s. When no join
  fits (fast speech, many words on one instant, times running backwards, or a
  word too long to share a caption), the line stays one caption instead. A cue whose start equals
  its end (a zero-length line) is held for 1 s, never past the next cue's
  start. Every cue therefore has a positive, non-decreasing interval.
- A last caption shorter than 1 s takes words from the one before while they
  still fit.
- A line without words that map onto its text (any correction that changes a
  word, translations, the LLM clean-up variant, no stored word timings) is cut
  by characters (#901). Text that fits one caption stays whole with the line's
  own times. Longer text is cut at the word boundaries nearest even shares of
  its characters. A word longer than one row (a sentence in Chinese, Japanese,
  Thai or another script written without spaces) is broken between its
  characters with no space added; a combining mark stays with the character
  before it. Each character counts as one column, so a row of wide CJK
  characters can print wider than 42 Latin ones. The caption count starts at
  `max(2, ceil(span / 7), ceil((name + text) / 86))` and grows (by 1 up to 50,
  then by 2%) until every caption fits 2 rows of 42 characters and gets 1 to
  7 s. Even shares are not the tightest packing, so a line can get a caption
  or two more than the fewest possible (up to 2% more past 50). The line's
  span is shared in proportion to the captions' characters (the inline name
  excluded): the first starts at the line's start, the last ends at its end,
  and each starts where the one before ends. These times are estimates, not
  word timings. When no count gives every caption at least 1 s (the text is
  too long for the span), the line stays one caption with its own times,
  wrapped onto as many rows as it needs, as with a timed line whose cuts come
  too fast. A caption of one word may run past 7 s. A zero-length line stays
  one caption.
- Speaker names: a turn is a run of captions by one speaker, across lines. Its
  first caption opens with `Name: ` inline, counted inside the first row and
  glued to the first word so it never breaks across rows; later captions of the
  turn carry no name. When the name and the first word exceed one row, the
  name takes the first row alone (cut to 40 characters plus `…` when longer)
  and the text gets the one row left. There is no separate speaker row, and the files use no
  WebVTT `<v>` voice tags (they never did), so `srt` and `vtt` carry the same
  rows.
- Text is whitespace-collapsed (line breaks included) and trimmed, then two rows
  are balanced at the word boundary that makes the longer row shortest, with a
  shorter first row on ties. `-->` still becomes `->`.

#### The `turns` Markdown style

The `blocks` style gives each transcript segment one speaker. A segment is 25 to
50 seconds of audio, so when two people trade short remarks inside one segment,
both end up under one name. The `turns` style, the default since 0.51, assigns
speakers word by word and lays the transcript out as a conversation under a
title heading (the recording's title from its sidecar, else its file name).
When a recording date is known, it follows the title after a pipe, which the
export escapes as `\|` like any other Markdown character:

```markdown
# Planning call \| 2 Oct 2026

[00:00:12] **Alex:** Thanks for making time today.

[00:00:15] **Sam:** Of course. Where should we start?

[00:01:40] A later paragraph of a long turn has a timestamp and no name.
```

How it is built:

- **Recording date.** Taken from the sidecar `recorded:` key when present,
  else the source file's creation date tag written by Apple devices
  (`com.apple.quicktime.creationdate`, the date as written at the device's own
  UTC offset). Files with only a UTC `creation_time` get no date because it can
  be a day off. The first value found is kept. The date is only used in the
  Markdown turns heading.
- **Speakers per word.** Each word takes the speaker of the diarization turn it
  overlaps most. This is computed when you export, and nothing stored changes.
  Since #872 the segment-level formats use the same word speakers (see
  "Speaker changes inside a segment" below).
- **Your rulings win.** A segment you assigned to a speaker, and each piece of a
  segment you split, stays whole under the speaker you chose. A voice you ruled
  Not a person or Can't tell keeps its note, as in `Voice 3 (not a person)` and
  `Voice 3 (can't tell)`.
- **Edited text.** Word timings belong to the raw transcript. If the enhanced or
  corrected text differs from the raw text only in punctuation and
  capitalization, the words still line up and the segment is split by speaker.
  If the text was reworded and the segment holds two speakers, that segment
  stays whole under its segment-level speaker, as in the `blocks` style.
- **Paragraphs.** A turn starts a new paragraph after a pause of 3 seconds, and
  after a sentence end once the paragraph has reached 20 words.
- **Minute markers.** A paragraph that runs past a minute boundary carries an
  inline `[HH:MM:00]` marker before the first word that starts in the new
  minute.
- **Fillers.** `--drop-fillers` or `?fillers=drop` removes standalone `um`, `uh`,
  `umm`, `uhh`, `uhm` and `erm`, ignoring case. A following comma, semicolon or
  colon goes with the word. A following period, question mark or exclamation
  mark moves to preceding text when needed. When commas set a filler off on
  both sides, both go: `I think, um, that` becomes `I think that`. The first
  comma stays after the opening word of a sentence (`So, um, I` becomes `So,
  I`), after a short word such as `yeah`, `okay` or `well`, between two numbers
  and inside a quotation. A semicolon or colon before a filler stays. Per-word
  omits and the LLM clean-up text follow the same rules. When a filler starts a sentence,
  the next word is re-capitalised. An utterance made only of fillers disappears.
  A filler directly followed by a closing quotation mark is a quoted word and
  stays. This is English only: `uh-huh`, `mm-hmm`, `hmm`, `like` and `you
  know` stay with the default list.
  The run's detected language (`pipeline_runs.detected_language`, #124) selects
  the preset (#756). Only English (`en`) has one. A run with no detected
  language (transcribed before #124 stored it) keeps the English preset, as the
  LLM clean-up does. A run detected in any other language gets no preset
  entries and no environment entries: only the saved settings entries under its
  own language code (`fillers_add["de"]`, say) apply, and the saved English
  lists do not. The console has no editor for those entries yet. Every surface
  states the reason, so nothing falls back to English silently:
  the md comment reads `<!-- Filler words left out: 0. No built-in filler list
  for German (de) yet, so no filler words were removed. The saved transcript is
  unchanged. -->`, or `...; only your own additions are removed: äh. ...` when
  that language has saved additions; `voxint export --drop-fillers` prints
  `Left out 0 filler words. No built-in filler list for German (de) yet, so no
  filler words were removed.`; read mode adds the same sentence; and the media
  editor detects no filler to keep. A new language is enabled in
  `src/voxint/export/filler_lists.py` together with native-speaker reviewed
  fixtures, pinned by `tests/contracts/test_filler_language_registry.py`.
  `VOXINT_FILLERS_ADD` and `VOXINT_FILLERS_KEEP` accept comma-separated English
  entries, applied to English and undetected runs only, and default to blank. Use letters, apostrophes and single inner hyphens,
  with at most 5 words and 40 characters per entry and 100 entries per list.
  A list saved on the settings page wins over the corresponding environment list;
  an unset list inherits it. The API reads these variables at start-up, so restart
  the API process after editing them.
  The **Filler words** section on the Settings General tab (`POST
  /settings/fillers`, `CSRF_SETTINGS`) edits the saved lists. The twelve tier 2
  suggestions are checkboxes that write into the add list: a ticked box is an
  add entry, there is no separate tier 2 state, and the server validates each
  submitted suggestion like any other add entry. The add textarea holds the other add
  entries and the keep textarea the keep entries, one per line. The fields show
  only what is saved in the database: when a list inherits the environment, the
  fields are empty and the section shows the environment entries read-only, so
  saving an untouched form keeps inheriting. An empty field saves SQL NULL (the
  `en` key is removed and any other language keys are kept). The section also
  shows the effective list and any keep entries with no effect. An invalid entry
  returns 422 with the submitted text kept, and nothing is written. When both
  lists are invalid, the message names both. The error
  renders on the General tab (or on the single settings page when
  `CONSOLE_SETTINGS_ENABLED` is off). If the saved row is not valid, the section says so and a valid save
  replaces it.
  When the list in effect differs from the preset, an md turns export with
  fillers dropped ends with one HTML comment line, after a blank line, on every
  surface:
  `<!-- Filler words left out: 12. Preset en-1; also removed: you know, I mean; kept: um. The saved transcript is unchanged. -->`.
  "Also removed" names the added entries in effect for the export, whether or not
  this recording contains them, and "kept" names the keep entries that took a
  word off the list. Either clause is left out when it
  is empty. The default list adds no comment, and `txt` never gets one.
  With `--drop-fillers`, `voxint export` prints the count to stderr, for example
  `Left out 12 filler words (preset en-1, 2 added, 1 kept).` The added and kept
  numbers count the same entries the comment names. Stdout carries only
  the document (or the `wrote PATH` line with `-o`).
  `voxint fillers show` prints the English preset version, tier 1, the tier 2
  suggestions (`*` marks the added ones), the add and keep lists with their
  sources, any keep entries with no effect, and the effective list. It reads the
  saved lists from the database and exits 2 if the database is unreachable or
  the saved list is not valid.
  Nothing stored changes. Filler removal is not available with a translation
  or the `blocks` style. It works on `md` turns, `txt` with `style=turns` or
  `style=reading`, and read mode.
- **Word marks.** The review console's clean-up mode (#757) records two
  per-word rulings. **keep** protects a word the filler list would remove;
  **omit** leaves out any word. Both apply where fillers are dropped (`md`
  turns, `txt` with `style=turns` or `style=reading`, read mode, each with
  `fillers=drop`). The console export routes also take `marks=apply` (#872),
  which applies the omit marks alone, with no filler list, in every transcript
  format: the turns layouts run the filler pass with every filler kept, and
  the segment layouts (timed `txt`, `style=clock`, `md` blocks, `srt`, `vtt`,
  `json`) remove the marked words from each line under the same punctuation
  and capitalisation rules. When a line's first or last words go, its times
  move to the kept words' timings, as the turns layouts time a turn by its
  words, so a subtitle cue, a timed line and the JSON `start_seconds` and
  `end_seconds` match "Markdown with times". A split piece or a line with its
  own speaker ruling keeps its interval in every layout. A line or turn left
  with no words is dropped, and `srt` cues are numbered again. Keep marks change nothing without a filler
  list. With `fillers=drop` the marks apply already, so adding `marks=apply`
  changes nothing. A run with no omit mark gives the same bytes with or without
  it. The download menus in the editor and in read mode (#880) add
  `marks=apply` to their reviewed text links and say how many words they leave
  out (a read-only viewer gets the counts without the editing advice); the
  enhanced and raw variants, RTTM and translations take no marks, and neither
  menu adds `fillers=` or `repeats=` to their links. Read mode's page text on
  `text=corrected` always applies the omit marks; with `fillers=drop` it
  applies every effective mark with the filler list. Either way it skips a
  mark the shown text cannot place. `text=raw` and `text=enhanced` read mode
  applies no marks (the filters still work on screen). The editor's menu also has a "Remove filler words" checkbox,
  off on each page load, that adds `fillers=drop` to the reviewed reading
  `txt`, the two reviewed `md` links and "Read on screen" only; it is hidden
  until the editor island loads. Read mode's menu mirrors that page's own
  filler toggle instead of offering a second one. `/api/v1` and `voxint export` do not take
  the option. Every export without `fillers=drop` or `marks=apply` is
  unchanged, and the stored text never changes. Marks live in the append-only `segment_word_marks` table
  (keep, omit, clear and undo rows, each naming its operator; the database
  refuses updates and deletions other than the cascade from a deleted
  segment). A mark is anchored to the parent segment's word-token range, so a
  split leaves it in place. With marks in effect, the Markdown comment and the
  read-mode note add `words you left out: N` and `fillers you kept: N`.
  - A segment is markable only when its shown text maps to its stored words
    verbatim or token for token (case, quotes and edge punctuation aside). Any
    other change, including a domain-pack substitution, makes it unmarkable;
    the write route returns 409 with that reason.
  - A text correction that no longer maps clears that segment's marks in the
    same transaction (`marksCleared` in the `/text` response). A split inside a
    marked word returns 409 "This word has a clean-up mark. Clear it first,
    then split."
  - An export with `fillers=drop` that cannot place an effective mark on the
    requested text variant is refused: HTTP 409 on the console and `/api/v1`
    routes, a non-zero exit with no file written from `voxint export`. The
    message names the segments by clock time: "The requested text cannot place
    the clean-up marks on segments at 1:05. Clear the marks in the review
    console, or export with fillers kept." The times read like the console's
    (`m:ss`, or `h:mm:ss` from an hour). The console lists such a stale mark
    on its line with **Clear**. `marks=apply` never refuses: it skips an omit
    mark the requested text cannot place, so that word stays in the file, and
    applies the marks that still fit. With `fillers=drop` and `marks=apply`
    together (what the console menus send, #880), an unplaceable keep or omit
    mark is skipped the same way; `fillers=drop` alone still refuses. The editor's download menu says how many
    marks were skipped.
  - Effective marks count as editorial work in every restart warning.

  | Route | Purpose |
  |---|---|
  | `GET /review/{run_id}/word-marks[?segment=<id>]` | What `fillers=drop` removes or protects per word, effective and stale marks, offsets into the shown text, and a `version`. With `segment`, every word of that parent segment. One repeatable-read snapshot. |
  | `POST /review/{run_id}/segments/{segment_id}/word-marks` | Form `token`, `nonce`, `action` (`keep`, `omit`, `clear`), `start`, `end` (one whole word). Claim-gated. Returns the payload plus `undo`. |
  | `POST /review/{run_id}/undo/word-mark` | Form `token`, `csrf_token`, `mark_id`. Undoes a fresh mark; 409 when it is no longer the newest for its word or the undo window has passed. |

  On a long recording the `GET` recomputes the whole run: about 0.6 s for
  2,000 segments on maintainer hardware.
- **Repeats.** `--drop-repeats` or `?repeats=drop` removes the second copy of a
  word or word pair said twice in a row: `go to the the store` becomes `go to
  the store`, and `we were we were going` becomes `we were going`. It is a
  separate option from fillers. With both, fillers go first, so `the um the`
  inside one turn becomes `the`. The rules are narrow on purpose:
  - Both copies must be English function words: pronouns, auxiliaries,
    determiners, prepositions and conjunctions, plus `what`, `who` and their
    contractions (`I'm`, `don't`). Content words stay, so `going going` and
    `we went we went` are kept.
  - Only whitespace may separate the copies, and no punctuation may touch
    either copy. `No, no`, `We were, we were going` and `the the.` stay.
  - Exactly two copies. `I I I` and `we were we were we were` stay.
  - A word repeated alone is never removed when the double can be grammatical
    or meaningful: `that that`, `had had`, `is is`, `was was`, `do do`,
    `did did`, `her her`, `no no` and `so so` stay. `can` and `will` are not
    on the list at all.
  - The copies must be in the same turn and the same transcript segment, and
    not split by a turn that filler removal dropped. A repeat inside quotation
    marks stays. A repeat whose removal would leave a pause of 3 seconds or
    more between the surviving words stays, so paragraphs do not move.
  - A capitalised first copy matches a lowercase second copy only at the start
    of a sentence (`The the cat` becomes `The cat`).

  Whisper often puts a comma between the copies of a restart, and those stay.
  On the maintainer's English test recordings this left about half of the
  doubled function words in place. The word lists are English and apply
  whatever the transcript's language, so a word in another language that is
  spelled like one on the list (French `on on`) can be shortened too.
  Nothing stored changes. Repeat removal is
  not available with a translation or the `blocks` style. It works on `md`
  turns, `txt` with `style=turns` or `style=reading`, and read mode.
- **Translations.** With `?lang=`, each translated line stays whole under its
  line's speaker. Translated text has no word timings.

Limits:

- The diarizer discards turns shorter than 0.5 seconds before they are stored,
  so a one-word interjection inside another person's sentence can stay with
  that person.
- Word-level turns need text with spaces between words. Other scripts fall back
  to one speaker per segment.
- The style was validated on two-speaker recordings. Recordings with three or
  more speakers are covered by synthetic tests only.
- Word-level attribution is model output. It follows the stored evidence more
  closely than the segment-level view, and it can still be wrong.

The transcript view route serves the same turns as an on-screen **read mode**:
`GET /runs/{run_id}/transcript?read=1` renders the transcript as prose, one
paragraph per speaker turn with the name in bold, server-side with no
JavaScript, gated by `&timestamps=false` for a view without clocks or minute
markers. Read mode and the default `turns` Markdown export use the same `layout_turns`
paragraphs.

Read mode takes the same two filters as query parameters, `&fillers=drop` and
`&repeats=drop`, and shows a link for each ("Remove filler words" / "Show
filler words", "Remove repeated words" / "Show repeated words"). The filtered
paragraphs come from the same code path as the `turns` exports, so the page and
a download with the same options hold the same words. With a filter on:

- One line under the menu says how many words were left out, for example "Left
  out 4 filler words and 1 repeated word. The saved transcript is unchanged."
  The count is of words: punctuation that went with a filler is not counted.
  Repeats are counted after fillers are removed. When the filler list in effect
  differs from the preset, the line adds "Filler words are matched using your
  filler list." with a link to the settings section (`/settings#fillers`). For
  a run whose language has no preset, the line instead adds the reason, for
  example "No built-in filler list for German (de) yet, so no filler words were
  removed." In a
  multi-user install, only an admin sees the link; others see plain text,
  because Settings is admin-only.
- If the filters remove every word, the page says "The filters left out every
  word. The saved transcript is unchanged." With a changed filler list it reads
  "The filters left out every word, using your filler list." and links the same
  way.
- The Download transcript menu's Markdown links and reading-copy `txt` links
  carry the active filters, and those `txt` links ask for `style=reading`.
  "Read on screen" keeps the filters too. The timed `txt` (`style=clock`),
  subtitle, `json`, `rttm` and
  translated links are unchanged. The menu's main links always download the
  reviewed (`corrected`) text, whichever tab the page shows. To download the
  `enhanced` or `raw` text the page shows, use "Other text variants", whose
  reading copies carry the filters too.
- An unknown value (`fillers=bogus`) returns 422.

#### Plain text in the `turns` layout

`--format txt --style turns` (`?style=turns`) writes the same paragraphs as the
Markdown `turns` style as plain text: `[HH:MM:SS] Name: text`, one paragraph per
line with a blank line between paragraphs, no title line and no Markdown
escaping. `--no-timestamps` removes the clocks and minute markers. With a
console translation (`?lang=`), the translated turns are written the same way.

This layout differs from the default `txt` in more than line breaks. The default
gives each transcript segment to one speaker and prints its start and end time.
The `turns` layout assigns speakers word by word and prints each paragraph's
start clock. A diff between the two shows layout and attribution changes on top
of any words a filter removed. That is why a filter on `txt` needs an explicit
`style=turns` (or `style=reading`): a filter never changes the layout on its own. If every word is
filtered out, the file is empty.

#### Named plain-text profiles

Two named `txt` profiles (#833) give a person reading the file a friendlier
layout. They are opt-in: `txt` without a style keeps its bracketed-seconds
bytes on every surface, and `style=turns` is unchanged. The console's Download
transcript menu picks them: its reading-copy `.txt` links ask for `reading` and
its timed `.txt` links for `clock`. The CLI (`--style reading`,
`--style clock`) and `/api/v1/runs/{run_id}/transcript?format=txt&style=...`
take them too.

`--style reading` (`?style=reading`) writes the recording's name on the first
line, a blank line, then the speaker turns exactly as `--style turns
--no-timestamps` writes them:

```text
Board meeting notes

Alex: Hello there.

Sam: Hi.

Alex: Later on.
```

The name is the one the read-mode page shows as its heading: the frozen
sidecar title, else the source file name (percent-decoded). Runs of whitespace,
line breaks included, become one space, so the title is always one line, and
the same run always gets the same title. Unlike the Markdown title, it carries
no recording date. If filters leave no words, the file is the title line alone.

`--style clock` (`?style=clock`) writes one line per transcript segment, the
same lines as the default `txt`, with the start time in the form the console
shows it:

```text
[0:07] Alex: Hello there.
[1:05] Sam: Hi.
[1:02:05] Alex: Later on.
```

Times are `m:ss` below an hour and `h:mm:ss` from an hour, rounded down to the
whole second, as the console's player rounds them. A line break inside a
segment's text becomes a space, so each segment stays on one line. There is no
title, and a run with no segments gives an empty file. The clock is for reading
along. For timing work, use the default `txt` (start and end seconds to two
decimals), `srt`, `vtt` or `json`.

The rules both profiles share:

- **One style per request.** A profile is complete and does not combine with
  `turns`, with the other profile, or with `--no-timestamps`/`timestamps=`,
  which both ignore. `style=reading,clock` and similar values return the
  unknown-style 422. md takes neither profile.
- **Text variants.** `text=corrected|enhanced|raw` works as for every format.
  On the console, a translation (`lang=`) and the LLM clean-up
  (`text=cleaned`) work too: `reading` follows the turns path and `clock` the
  segment path.
- **Filters.** `reading` takes `fillers=` and `repeats=` like `turns`. `clock`
  is a segment layout, so it refuses them with the same 422 as the default
  `txt`.
- **File names.** A console download of `reading` is named
  `<recording> - reading.txt` and one of `clock` `<recording> - timed.txt`,
  whatever `timestamps` says. A console `txt` or `md` download with
  `fillers=drop` adds `, no fillers` (#880): `<recording> - reading, no
  fillers.txt`, `<recording> - timed, no fillers.md`.

### Checking a run's LLM clean-up over the API

`GET /api/v1/runs/{run_id}`, `GET /api/v1/runs` and the replies to
`POST /api/v1/runs/{run_id}/cancel`, `/pause` and `/resume` carry an
`enhancement` field (#830). It says whether the language model's clean-up
pass (Enhance + match) processed every segment. It reads the same attempt
the console's "AI clean-up is incomplete" notice reads, so the two agree.

```json
"enhancement": {
  "complete": false,
  "stopped": "circuit",
  "segments": {"total": 120, "succeeded": 96, "failed": 6, "skipped": 18},
  "unprocessed": [
    {"start_seconds": 81.2, "end_seconds": 93.0, "segments": 6},
    {"start_seconds": 210.4, "end_seconds": 251.7, "segments": 18}
  ]
}
```

- `enhancement` is `null` when there is no outcome to report: the language
  model was off, the run has not reached Enhance + match, a retry of it is
  running or failed, or the stored record is unreadable.
- `complete` is `true` when the model processed every segment.
- `stopped` is `circuit` (the model stopped answering), `budget` (the run's
  time budget ran out) or `null` (the pass reached the last batch). Some
  batches can fail without stopping the pass, so check `complete`, not
  `stopped`.
- `segments.succeeded` counts segments in batches whose reply was accepted.
  It does not mean the model changed their text.
- `unprocessed` lists each stretch of consecutive segments the model did not
  process, in transcript order: the first segment's start time, the last
  segment's end time (both in seconds) and how many segments it covers. A
  time is `null` only if that segment no longer exists. Internal segment
  numbers are not part of the API.

The `unprocessed` list is not capped. Neighbouring stretches merge, so there
are at most half as many as there were batches, rounded up: about 40 for a
three-hour recording at the default 32 segments per batch. The batches a
circuit or budget stop skipped form one stretch at the end. A listing reads
every run's outcome in at most two extra database queries, however many runs
the page holds.

The retry is a restart from Enhance + match on the run page (the Restart menu's
**From the clean-up and speaker matching**); see
[quality-gates.md](quality-gates.md) for how the clean-up fails and retries.

### The browser console

The same API serves a browser console (HTTP Basic, `VOXINT_USER` /
`VOXINT_PASSWORD`) for operators who prefer not to shell into a container:

- **`GET /runs`**: the canonical lifecycle browser, keyset-paged
  (`RUNS_PAGE_SIZE`, default 50), with `view=needs_attention|active|failed|all`
  tabs, a collapsible filter bar, a pipeline health summary, and filters `status=`,
  `review=needed|resolved|claimed`, and `language=` (an exact match on the
  language whisper detected, its options limited to codes some run actually
  carries; #124). Each row carries a **Language** column showing the detected
  language, or a dash for a run not yet transcribed or one that predates the
  feature. A running row's **STATUS** chip shows the current pipeline stage and
  an estimated percentage drawn from recent completed attempts of that stage (or
  from a default duration until enough history exists); the chip reads "taking
  longer" once elapsed time passes the estimate, and stays plain "Running" when
  no estimate is possible (#475). A **TOOK** column shows each finished run's
  processing time (summed across stage attempts, excluding queue wait and retry
  gaps); running rows show time so far as of page load.
  **`GET /runs/{id}`** is a pure technical job record: stages, timing, errors,
  restart, archive, and technical details, with the per-stage attempt
  ledger inside the collapsed **Technical details** section (the same data as
  `voxint status`), with
  transcript and audio links when present. Source metadata, operator notes,
  enrichments/run assets, speaker timeline, and translation are on
  `/media/{id}/editor` (#567). A **Pipeline models** block renders
  the per-attempt model identity recorded for the transcription and diarization
  stages (from each stage's latest completed attempt, so a retried stage shows
  the model that produced the result); runs that predate this provenance read
  "Not recorded". A **Detected language** block names the language and, when one
  was recorded, whisper's own **language-detection score**, labelled as the
  model's confidence in its own guess rather than a measure of transcript
  accuracy; runs from before the feature read as unrecorded. A **Vocabulary
  applied** block shows the exact bounded vocabulary hint whisper decoded with for
  that run (the operator glossary unioned with the run's domain-pack words, as
  the whisper service submitted it to the transcriber after fitting it to the
  2000-character cap and the transcriber's prompt token window, #743; from the
  `pipeline_runs.initial_prompt` column stamped once the transcribe stage
  succeeds; #123); a run not yet transcribed, one with no vocabulary, or one that
  predates the column shows an honest empty state. See
  [Changing pipeline models](how-to/changing-pipeline-models.md).
- **`GET /search`**: now a redirect to `/explore` (#331). Ranked
  **meaning search** (#121) is served to the header Search palette by
  `GET /palette/passages` through the same query. It ranks passages from across
  the whole corpus by a reciprocal-rank fusion of pgvector cosine similarity, a
  `simple` full-text arm, and an exact-quote arm (a `"quoted phrase"` is matched
  verbatim and floated to the top), reading `segment_embeddings` directly in one
  `REPEATABLE READ` transaction. Each hit deep-links the transcript at the passage
  start. The page reports its own state honestly: `off` (semantic search disabled),
  `unavailable` (the embedding weights are not installed), or `indexing` (on, but
  nothing indexed yet, pointing at `voxint embed backfill`). See
  [semantic-search.md](semantic-search.md).
- **`GET /review`**: redirects (303) to the Media library (`/media`).
  `GET /review/{run_id}` and `GET /review/{run_id}/transcript` redirect (302)
  into that run's media editor (`/media/{media_id}/editor?run=…`), where review
  happens.
- **`POST /media/submit`**: a bounded **file upload** from the Media library.
  `UPLOAD_MAX_BYTES` (default 5 GiB) is enforced *while streaming* (never a single
  unbounded read); the file lands under a server-issued, uuid-namespaced
  `incoming/{submission_id}/…` path, so re-uploading a name yields a distinct
  immutable media item and never overwrites history. A hidden `submission_id`
  makes form replay idempotent.
- **`POST /media/fetch`**: the browser equivalent of `voxint fetch` (URL
  ingestion), from the Media library. The legacy `POST /submit` and `POST /fetch`
  routes were removed in #682 and return 404.
- **`POST /runs/{id}/requeue`**: an exact-revision (CAS) requeue of a FAILED run,
  the browser equivalent of `voxint requeue` (covers failed downloads).
- **`POST /runs/{id}/pause`**: an exact-revision (CAS) pause of a `QUEUED` or
  `RUNNING` run, from a button on the run detail page. Pausing is **cooperative
  and pure DB state**: it drives the run to `PAUSED`. A `QUEUED` run paused
  before dispatch never starts; a `RUNNING` run finishes its current stage
  first (the worker observes the transition via `StaleRevisionError` at the
  next stage boundary), then no further stages begin. The run detail page shows
  an amber `PAUSED` pill with **Resume** and **Cancel** buttons.
- **`POST /runs/{id}/resume`**: an exact-revision (CAS) resume of a `PAUSED`
  run. Drives the run from `PAUSED` to `QUEUED` and re-enqueues it for worker
  pickup; the run continues from the stage it was paused at.
- **`POST /runs/{id}/restart`**: an exact-revision (CAS) restart of a
  `COMPLETED`, `FAILED`, or `CANCELLED` run. Accepts an optional `from_stage`
  form field (a stage name like `enhance_match`); when omitted, restarts from
  ACQUIRE (full restart). Each restart bumps `processing_cycle` so retry
  budgets reset.

  **Stage-aware restart** (`from_stage` set): upstream outputs are preserved;
  downstream outputs are eagerly deleted in the same transaction before the run
  is re-queued. Prerequisite validation checks that the upstream stage completed
  and its data exists (e.g. preprocessed audio for TRANSCRIBE, transcript
  segments for DIARIZE_EMBED). Returns 409 with a
  `RestartPrerequisiteError` message when prerequisites are missing, including
  a hint for the earliest viable restart stage. Returns 422 for an unknown
  stage name.

  **Blocker matrix** (stage-aware):

  | Restart from | Segment-scope blocked? | Enrichment blocked? | Label-scope risk? |
  |---|:---:|:---:|:---:|
  | ACQUIRE / PREPARE / TRANSCRIBE | yes | yes | yes |
  | DIARIZE_EMBED | no (segments survive) | no | yes (label rulings cleared) |
  | ENHANCE_MATCH / FINALIZE | no | no | no |

  The segment-scope column counts only overrides still in effect: a segment
  or word range whose newest ruling is an `assign`. A line whose speaker
  change was undone, or that was reset to follow its label, blocks nothing.
  A word-range ruling still counts after a later split stops matching it,
  because it applies again if that boundary comes back. Joining a line back
  appends an `inherit` in each such range, so after a join they block nothing.
  The restart still voids those older rows before it deletes the segments,
  so the ledger keeps them as history.

  A DIARIZE_EMBED restart voids the run's label-scope rulings (REVOKE rows
  from `system:restart-void`, the same prefix a Transcribe restart uses) and
  deletes the voice samples taken from its labels, because the new pass can
  give a label to a different voice. Segment-scope rulings stay (the lines
  survive), except those naming an unnamed "Voice N" this run's auto-enrollment
  created, which lose their only sample here and would otherwise make the new
  pass save the same person twice. Unnamed placeholders left with nothing are
  archived; a person you named stays on the roster, so naming the new voice
  again reuses them. Auto-enrollment then matches the new labels again.

  ENHANCE_MATCH and FINALIZE restarts are never blocked, including on runs
  with adjudication decisions. This is the common case ("I updated the roster,
  re-match").

  DIARIZE_EMBED and ENHANCE_MATCH restarts delete no review work, but both
  clear and rewrite the clean-up text of every segment (a Diarize + embed
  restart reruns Enhance + match after it, #830). A line the operator
  verified, split, marked or highlighted can end up under different text: its
  splits stop applying, its clean-up marks and highlights may need redoing,
  and a verified line may show new clean-up text. So these restarts count the
  lines that carry any of that work (a verified mark, an active split cut, an
  effective clean-up mark, or a live highlight covering the line) and, when
  there are any, require the same editorial acknowledgement as a restart that
  deletes corrections: the `acknowledge_editorial` form field, the checkbox
  under the stage selector, or `voxint restart --acknowledge-editorial`.
  Without it the route returns 409, and `voxint restart --yes` exits 2 without
  restarting (bulk mode skips the run as editorial-loss), so scripts that
  restart reviewed runs need the flag. Text corrections do not exempt a line,
  because splits and the Enhanced view read the pipeline text. A run with no
  such work restarts with no checkbox. The earlier stages delete the segments,
  so they report the lost corrections, verifications and marks instead and
  never show this warning as well.

  Only the run-detail page shows a **stage selector dropdown** next
  to the restart button; the editor has a **Run details** link to that page.
  Each option in the dropdown reflects the stage-aware
  impact: blocked stages are disabled with a "(blocked)" suffix, stages with
  label-scope risk show "(clears voice choices)" and require a checkbox
  acknowledgment, stages that must void decisions show "(clears your speaker
  choices)", or "(suggestions lose their links)" when the run has no speaker
  choice and only suggestion links force the void, stages that delete corrections, verifications or clean-up marks
  show "(deletes your edits)", DIARIZE_EMBED and ENHANCE_MATCH over reviewed
  lines show "(reviewed lines may change)" (with label risk too: "(clears voice
  choices, reviewed lines may change)") and require the editorial checkbox, and
  ENHANCE_MATCH and FINALIZE are always available. The warning sentences
  beside each checkbox come from the same helpers in `voxint.ingest.service`
  as the 409 detail and the `voxint restart` warnings
  (`restart_void_text`, `restart_label_risk_text`,
  `restart_editorial_loss_text`, `review_lines_rewritten_text`), so the three
  surfaces say the same thing (#872). The options name each stage in plain
  words (#893, `RESTART_POINT_LABELS`): "From preparing audio", "From
  transcribing", "From separating voices" (DIARIZE_EMBED), "From the clean-up and
  speaker matching" (ENHANCE_MATCH) and "From the last step only" (FINALIZE).
  ACQUIRE is not listed separately, because restarting from it is the full
  restart. The default "From the start (redo everything)" option applies the
  full-restart blocker matrix.
  Selecting a later stage and clicking Restart posts the `from_stage` field to
  the existing endpoint.

  The publish path routes through `pipeline_task_for_stage(from_stage)`, so a
  restart from ENHANCE_MATCH dispatches directly to the POST lane without
  touching the GPU queue.
- **`POST /runs/{id}/cancel`**: an exact-revision (CAS) cancel of a *live* run
  (`QUEUED` / `RUNNING` / `PAUSED` / `AWAITING_ADJUDICATION`), from a button
  on the run detail page. Cancellation is **cooperative and pure DB state**: it
  drives the run to `CANCELLED` and publishes nothing. A `QUEUED` run cancelled
  before dispatch never starts; a `RUNNING` run's currently executing stage
  finishes first (cancel is not an immediate process kill), then no further
  stages run. Re-cancelling an already-cancelled run is an idempotent success,
  not an error. Cancelling leaves media and any partial results in place;
  **delete/archive is a separate action** (below).
- **`POST /runs/{id}/archive`** and **`POST /runs/{id}/unarchive`**: soft-archive
  a *terminal* run (`COMPLETED` / `FAILED` / `CANCELLED`), from the run detail
  page. Archiving stamps `pipeline_runs.archived_at` and **hides** the run from
  `/runs` and the `/review` queue while keeping **every row intact** (including
  the append-only adjudication ledger); un-archive reverses it. Archive
  is operator-visibility metadata: last-write-wins, orthogonal to `status`, no
  CAS/revision bump (like operator notes), and idempotent. A *live* run refuses
  archive (`409`, cancel it first), and an **archived run refuses requeue/claim**
  so a stale tab can't drive a hidden run back to live. The guard is enforced at
  both the route level (API) and the service level (`RunArchivedError` in
  `requeue_failed_run`), so the CLI path is also covered. `/runs` hides archived by
  default; `?archived=1` shows the archived-only view. Home, `/metrics`, and
  `voxint stats` exclude archived runs from their counts.
- **`POST /projects/{id}/archive`** and **`POST /projects/{id}/restore`**:
  archive or restore a project from its detail page's overflow menu. An archived
  project keeps its folders, history, and insights viewable but becomes inert:
  settings are read-only, new runs in its folders inherit no project config
  (folder/global fallback applies), learned-corrections capture stops, and new
  quote saves are refused. Existing quotes remain editable and folders stay
  linked. Restore reverses archive with no data loss. The list page shows
  archived projects in a collapsed section; the Explore and media folder pickers
  label them "(archived)". Hard delete is not supported; this is reversible
  soft-archive only. **Rollback note**: downgrading past migration 0064 drops
  the `archived_at` column; archived projects come back active under the old
  code, and a re-upgrade leaves them with `archived_at` NULL (active).
- **`POST /runs/{id}/media/delete`**: **destructive**, terminal-only. Deletes
  only *this run's* derived audio (its `AudioArtifact` + `AudioChunk` rows and
  files) to reclaim disk; files are unlinked **after** the DB delete commits,
  path-confined under `MEDIA_ROOT`, and the operation is idempotent (an
  already-gone file is not an error). It **never** touches the original
  `MediaItem.source_path`: that file is shared by every run of the media item,
  so removing it is a separate, refcount-guarded action (a future slice). The
  evidence ledger (adjudication / transcript / diarization rows) is untouched.
  This is the **manual** counterpart to the scheduled media-retention GC (issue
  #15, below): the manual action deletes the rows and files on demand, while the
  GC sweep keeps the `AudioArtifact` row and stamps `reclaimed_at` for audit.
  Use whichever fits, they compose (deleting a run already GC-reclaimed just
  finds its file already gone).

**Media library file management** (`/media`; ADR 0007). The library page offers
three file operations through a journaled
operations system that survives crashes at any filesystem boundary:

- **Trash** (`POST /media/trash`): bulk-moves selected files into a managed
  `_trash/` tree inside `MEDIA_ROOT`. The file stays playable (playback resolves
  `current_path`, which follows the move). The watcher skips the trash tree.
  `media_items.trashed_at` is set on completion. The library links to the trash
  view (**Trash →**) even when every file has been trashed.
- **Restore** (`POST /media/restore`, from the trash view): moves each file back
  to its original location. Refuses if the destination is occupied (an honest
  "destination occupied" error, never an overwrite).
- **Empty trash** (`POST /media/empty-trash`): permanently deletes every trashed
  recording: its file and derived audio (preprocessed WAV, chunks, peaks, clips),
  then everything of it in the database (runs, transcripts, rulings, quotes,
  assets, translations, clean-ups, search indexes and the voice samples taken
  from it). The button asks for confirmation before it submits.
  Builds a durable per-file manifest first, deletes children one at a time with
  per-child commits, then deletes the database rows and sets `purged_at` in one
  transaction. A partial purge is recoverable (the reconciler retries failed
  children on the next sweep). A recording still in use (a run processing, an
  editor open on it, or a clean-up, translation, summary or research job
  running) is skipped and stays in the trash. One that becomes busy after its
  files are deleted is reported as "not finished yet" and the reconciler
  deletes the rest once it is free.
  Named speakers, their samples from other recordings, accepted profile values
  and name history stay; an unnamed "Voice N" only this recording used is
  archived. ADR 0007's amendment lists every table. Backups keep their copies.
- **Finish older purges** (`voxint media finish-purges`): recordings emptied
  from the trash before this rule kept their transcripts hidden in the
  database. This command deletes them the same way, after a prompt (`--yes`
  skips it). Run `voxint backup` first if you may want them back.

Each operation is recorded in the `media_operations` journal. The route plans the
operation (committing the journal row), then executes it inline. If execution is
interrupted (crash, I/O error), the `voxint.media_reconcile` beat task drives the
operation to a consistent terminal state on its next sweep.

The active library view hides trashed and purged items. The trash view
(`/media?trashed=1`) shows trashed-not-yet-purged items. A "File missing" badge
appears on any library row whose `current_path` does not resolve to a regular file
on disk.

A trashed or purged recording's runs and transcripts are hidden everywhere else
too: Explore (word and meaning search, "more like this", the map, term and tag
counts), the quote board and its CSV, the project page, a speaker's "Heard in"
list and insights, voice suggestions, the Runs list and its jobs panel,
`GET /api/v1/runs`, and Home's activity feed. Opening its editor or run page
shows a short page saying the recording is in the trash (with a link to the
trash view) or was permanently deleted. Every route addressed by a run id
(exports, assets, translation, clean-up, audio, the review endpoints and
`/api/v1/runs/{id}`) answers 404 for a trashed recording and 410 for a purged
one, with no content, and refuses writes (Restart, Retry, generate, save) with
409. Cancelling an open job (still listed on the Runs jobs panel) and
releasing an editor claim still work. Emptying the trash deletes the recording
from the database too, so its run pages then answer 404; restoring a trashed
item brings everything back. A speaker's lifetime numbers still count a trashed
recording.

Beyond these, the console stays **append-only** for evidence: archive hides but
never deletes rows, media-delete only removes re-derivable audio files (never the
ledger), and there is no speaker-roster editing from these pages (roster changes
happen only through adjudication). The pipeline-state surface (`/runs*`) and the
adjudication surface (`/review*`) stay separate.

**Verify-and-advance transcript review** (in the media editor; the old
`GET /review/{id}/transcript` URL redirects there). A keyboard-first loop for confirming the transcript
one segment at a time: **`v`** verifies the current segment and jumps to the next
unverified one (segments faster-whisper was uncertain about carry an "uncertain"
chip so they draw the eye first), **`e`** edits its words in an inline box (save
with `⌘/Ctrl+Enter`), **`n`** skips, **`p`** replays the segment's audio; a live
"N of M verified" readout tracks progress. Keys are typing-guarded (they never
fire while you are typing, and Space/scroll keys stay with the native player). A
correction is stored **beside** the immutable `raw_text` and clears that
segment's verified mark (edited text must be re-checked); reverting to the
pipeline wording removes it. All writes are claim-gated and carry the workbench's
claim token; the page never re-claims (a fresh claim would evict the workbench
tab). With JavaScript off the same page lists every segment, with a plain
**Verify** form on each one still unverified (inline editing needs the browser
island, stated plainly), and it renders read-only with a prompt to claim when
this tab does not hold the run's claim.

**Split a segment at a word boundary.** When faster-whisper merges two speakers'
words into one segment, the review page can cut it at a word. Press the **⎇ Split
at a word** button to enter split mode; the segment under the review cursor then
shows its individual words, and clicking a word cuts the segment *before* it (you
cannot cut before the first word). The cut is stored as an append-only boundary
on the immutable segment (the original `raw_text` and its word timings are never
altered), and the segment renders from then on as the derived child lines, each
inheriting the parent's speaker and review state. A split is only offered when the
segment's words reconcatenate exactly to its `raw_text` and its text has not been
materially enhanced; otherwise split mode reports plainly that the segment cannot
be split rather than guessing at boundaries. Splitting and inline editing are
**mutually exclusive**: a segment that has been split cannot then be edited (and a
segment with an operator correction cannot be split): the box is disabled with a
note to join the line back, edit it, then split it again, because a split's text
is word-derived and a free-form edit would have nowhere faithful to live. On an
edited line, `GET /review/{run}/segments/{seg}/words` answers `splittable: false`
with `blockedBy: "edited"` (null otherwise) and a plain reason, and the console
offers **Undo my edit so I can split**, which posts an empty text to
`/segments/{seg}/text`: the same revert as saving an empty box. It clears the
verified mark, because the restored words are not the ones the operator checked
(and a new cut clears the mark anyway). `blockedBy` is only set when the edit is
the sole obstacle, so a line with no usable word timings never offers the undo. A
segment can have one active cut (two children); a second, different cut is
refused until the line is joined back.

Review state around a split (issue #833): a new cut clears the parent's verified
mark. Verification stays parent-scoped: the walk stops on every piece of an
unverified line, the earlier pieces offer **Next piece** (no write), and the last
piece offers **Verify this line (all pieces)**, which posts the parent's
`/verify`. The `N of M` counter counts parent segments, so a split line counts
once. The split request carries an optional `nonce` (stored as the cut's
`idempotency_key`). A known nonce adopts the split it made before any other
check, so a retry never cuts again or fails, even after a join, a text
correction, or a different re-split. A new nonce for a word that another request already cut is a 409
("already split at that word"), so a success is never returned without its key
stored. A whole-line speaker ruling (`/relabel` without a word range) on a split
line is a 409 too, matching the console, which offers only the per-piece
pickers there. A retry of a whole-line ruling that succeeded before the split
(same nonce) adopts it. Undoing such a ruling once the line is split is refused,
since the undo would write a whole-line ruling. A whole-line ruling made before
the split still applies to the pieces and to the joined line.

**Join a split back** with `POST /review/{run}/undo/split` (claim token, claim
CSRF token, `segment_id`, `revision`, `nonce`). It is both the split's undo toast
and the line's **Join back into one line** control, and it has no grace window.

| Field | Meaning |
|---|---|
| `revision` | The piece's `splitRevision`: a digest of the line's active cut ids and its segment-scope rulings. Any newer cut or speaker ruling on the line makes the join a 409, and nothing is written. |
| `nonce` | The join's idempotency key. The console sends `join:<revision>` from both controls, so a retry adopts the first join; the same key on another line is a 409. |

The response is the label-states shape every undo returns, plus `joined`: true
when the line has no active cut afterwards. A replayed join after the line was
split again returns 200 with the current, split state and `joined: false`; the
console only announces a join when `joined` is true. The revision does not cover
label-scope rulings: relabelling the whole voice changes what the pieces follow
but not the pieces' own rulings, which are all a join resets.

A split line whose text is later re-enhanced (its words no longer derive pieces)
renders whole but keeps its active cut and its `splitRevision`. The console
treats it as split (no text edit, no whole-line speaker), says why, and offers
the join; the join's resets retire the held word ranges without needing a word
count.

A join never deletes the cut. It stamps the write-once tombstone `joined_at`,
`joined_by`, `join_key` (revision 0074, trigger-enforced; every other column is
immutable), and only active cuts derive children, so the same word can be cut
again later as a new row. In the same transaction it appends an `inherit` in
every word range of the segment whose newest ruling is an `assign`, so no later
split, at the same word or a different one, revives a piece's old speaker; a
ruling made after the join is newer and wins. The parent's verified mark survives
the join only when no reset was needed. Downgrading past revision 0074 refuses
while any joined cut exists, since 0073 cannot represent one; delete those rows
by hand first only if losing that history is acceptable. Clean-up marks and highlights are stored
on the parent's word coordinates, so a split and a join neither move nor
duplicate them. A mis-split can also still be cleared by re-transcribing the run. Like
inline editing, splitting needs the browser island: with JavaScript off the
transcript still lists any already-derived child lines, but no new split can be
made.

**Reassign a split child to the right speaker.** A split writes only the cut,
never a speaker ruling. A child with no word-range ruling of its own and no
whole-segment ruling on its parent is projected like a whole line, over its own
words only (#901, `voxint.adjudication.turns.project_turns`): every export
gives each of its words to the voice of the diarization turn it overlaps most,
and the island's `exportTurns` for that child (keyed per child, and in the
word-marks payload as `"<segment id>:<word_start>"`) lists those voices
whenever any differs from the parent's own label, even a single one. A child
whose words all belong to one such voice is exported as an ordinary line under
that voice (json `speaker` is that voice, with no `voices`); a child holding two
or more voices keeps the parent's `speaker` plus `voices`, as a whole line
does. The
child's picker then reads "Automatic, from who spoke each word: <names>". With
a whole-segment ruling on the parent the child stays one coarse piece under
that ruling and the picker reads "Same as the line: <name>" (the island's
`lineSpeaker`). Pick a speaker to reassign just that child, or pick the
picker's reset option (an `inherit` ruling: **Automatic, from who spoke each
word**, or **Follow the line's speaker** under a whole-segment ruling) to
clear that child's own speaker so it follows the projection or the
whole-segment reassignment again. A ruled child is also a barrier to the
projection's gap inference; an unruled one is not. The choice is scoped to that child's exact
word-range and stored as an append-only ruling on the immutable parent. It
survives a later whole-label decision and, because it is append-only, an
`inherit` reset tracks later rulings live rather than freezing a copy. A
word-range reassignment takes precedence over a whole-segment reassignment,
which takes precedence over the label. A piece's speaker is always a roster
identity, so the console also lists this recording's unresolved voices in the
piece's picker ("Voice 2 (no name yet)"), except a voice whose `sampleProblem`
is set: it has no voice sample to save, so naming would be refused. The whole
line's **Assign speaker** picker and the line popover list the same voices
(`lineMenu`): one row per voice, in first-appearance order, showing the
person it resolves to or the unnamed voice, then the rest of the roster.
Membership ignores per-line overrides, and the editor keeps the rows' slots
for the whole session, so neither a line write nor a voice ruling renumbers
them. A voice ruled out, or given to someone who has a row of their own,
keeps its slot as a row that can't be chosen (`unavailable` holds the note its
key shows); a person new to the roster gets a slot at the end. The `1`-`9`
keys pick that picker's rows in the order it shows them. Each label
state carries `sampleProblem` (#880), computed by
`voxint.speakers.sample_problems.voice_sample_problems` with the enrollment's
own test (eligible turns, then a non-zero centroid): `too_short`, `noisy`,
`short_or_noisy` (every turn skipped by the embedder for that reason),
`overlapped` (every turn embedded, each over the overlap gate), `no_sample`
(a mix of causes, or a skip reason this version doesn't know), `unusable` (a
zero centroid or mixed embedding spaces), or `no_samples_in_recording` (no
turn in the run embedded, with unknown skip reasons: only seeded data, since
`diarize_embed` embeds every turn and the titanet client accepts only
`too_short` and `low_snr`); null means the voice can be saved. The matcher's ineligible reasons (`no_roster`,
`too_few_turns`, `too_little_speech`) are its own gates and do not block naming.
A payload without `sampleProblem` falls back to `matchReason`
`no_eligible_turns` or `degenerate_centroid`. Choosing one names the voice through
the shared naming path (`GET .../labels/{label}/name-plan`, then
`POST .../labels/{label}/name`) and then posts the piece's `/relabel` with the
new speaker id (for a whole line, the line's `/relabel` without a word range;
for the popover's "All lines with this voice", the label's `/decision`). These
are two ledger writes with separate undos; the console's toast ends on the
second write's undo, which leaves the name in place. When the voice has no
voice sample, `POST .../labels/{label}/name` answers 400 with `reason` set to
the voice's code and a plain `detail` built from it, for example "Voxint took
no voice samples from this recording. This voice can't be saved as a new
person, so choose someone already named instead." (the CLI keeps the
technical cause). `POST /review/{run_id}/merge/preview` into a brand-new name
runs the apply's sample check and answers 400 with the same plain text the
apply would, so the console never shows a confirmable preview the apply
refuses. Only active roster identities are offered (a merged or archived
speaker cannot attract a new ruling); a run with no roster yet shows only the
**Follow the line's speaker** option. Like the rest of the review loop, the picker needs the browser
island and a held claim: with JavaScript off the child lines still render with
their resolved speakers, but there is no per-child picker. (Correcting a split
child's *text* per-range is not available; join the line back, edit it, and split
it again. Clear a mistaken reassignment with **Follow the line's speaker**.)

**Waveform strip (who spoke when).** The transcript pages (read-only and
review) draw a compact waveform under the audio player, tinted per speaker with
the same colors as the segment list. The colored regions come from the
diarization turns themselves, so overlapping speech shows a hatched marker and
diarized-but-untranscribed stretches still appear. Clicking the strip jumps to
that segment in the list (and plays it, when seeking is trusted); the review
page also underlines the segment under the review cursor. The amplitude data is
computed once per run on first view (a second or two for long recordings) and
cached; the strip keeps rendering as a static who-spoke-when map even after the
run's processed audio has been reclaimed to free disk space, though when
seeking is disabled (untrusted timeline, missing media) a strip click only
selects the segment, never seeks, and no playhead is shown. If the amplitude
data cannot be computed (e.g. the media file is gone and nothing was cached)
the strip simply does not appear; the transcript list is unaffected.

**Broker-degraded submission.** `/media/submit`, `/media/fetch`, and
`/runs/{id}/requeue` commit the durable run *before* publishing the Celery task.
If Redis is down at that moment the mutation still succeeds: the run stays
`QUEUED` (never `FAILED`) with a clear linked note, and the recovery sweep
re-enqueues it once the broker returns. Read pages (`/runs*`) render from Postgres only and never touch Redis.

**Orphaned incoming cleanup.** At app startup, `reconcile_orphaned_incoming`
scans `media_root/incoming/` and removes files that have no committed
`MediaItem` row. These are crash orphans from the brief window between
`os.replace` and the DB commit during upload. The reconciler runs once per
process start and logs each removal.

### Failure lanes and recovery

Failures split into two lanes (see architecture.md):

- **Transient** (service outage, timeouts): retried automatically with
  exponential backoff up to `STAGE_MAX_ATTEMPTS`; nothing to do.
  **Saturation** (a model service returning 503 at capacity) is classified
  separately and does **not** count against the retry budget, so sustained
  backpressure during batch ingest cannot permanently fail a run.
- **Deterministic** (`inference_failed`, protocol violations, bad media):
  the run stays FAILED until a human decides, and `voxint requeue` is the
  explicit override after fixing the cause.

The compose stack's dedicated `beat` service schedules
`voxint.recovery_sweep` (every `RECOVERY_SWEEP_SECONDS`; the worker executes
it), which reclaims runs whose stage lease expired (worker crash, node loss)
and re-enqueues QUEUED runs whose broker task evaporated. Crash recovery is
therefore automatic **as long as `beat` is running**. A bare-host deployment
without a beat process has no automatic recovery; a run is then stranded
until a beat/sweep runs, not just on deterministic failures.

The same `beat` schedule carries the opt-in sweeps: the media-retention GC
(when `MEDIA_RETENTION_ENABLED`), the webhook delivery sweep (when
`NOTIFY_ENABLED`), and the **watch-folder ingest sweep** `voxint.watch_sweep`
(issue #60). The watch sweep is registered unconditionally at
`WATCH_FOLDER_SWEEP_SECONDS` but re-checks its **effective** gate each run:
the env `WATCH_FOLDER_ENABLED` default overridden by the runtime
`app_settings.watch_folder_enabled` toggle (Settings → Media folders). A
disabled installation only pays one DB read per sweep, and enabling it needs no
restart. When on, it walks the operator's registered `media_folders`, submits
each new file (skipping ones already ingested), waits out
`WATCH_FOLDER_SETTLE_SECONDS` so a file still being copied in is not read
mid-write, and records a one-line status summary shown in Settings. Each sweep
submits at most `WATCH_FOLDER_BATCH_SIZE` files (default 8, matching the
model services' `MAX_PENDING_REQUESTS` admission limit); remaining files stay
undiscovered until the next sweep. The sweep also short-circuits on the first
broker failure so remaining files are deferred rather than paying repeated
connect-timeout penalties. Like the other sweeps it needs `beat` running;
a bare-host deployment without a beat process never ingests automatically.

When a sweep successfully ingests files, the **Home feed** shows grouped pickup
entries ("3 files picked up from watched folder interviews-2026"), one entry per
folder per sweep batch (#478). The folder path is frozen at ingest time, so the
entry survives folder reassignment or deletion. Pickup history begins after the
upgrade that adds the marker columns (migration 0063); historical sweeps are not
backfilled because sweep-vs-upload provenance cannot be distinguished
retroactively for existing media.

### URL ingestion & egress security

`voxint fetch <url>` / `POST /media/fetch` download a URL with yt-dlp on the worker
(the ACQUIRE stage). Toggle the capability with `YTDLP_ENABLED` (default on) or
from **Settings → Features**, where a saved console choice wins over the
environment and applies with no restart; when off, the fetch route/CLI/form refuse
and no row is created (an already-queued URL run still completes). yt-dlp is always run with `--proxy`: `YTDLP_PROXY` when set,
otherwise an empty value meaning explicit direct egress, so an ambient
`HTTP(S)_PROXY` in the worker env is **ignored** (set `YTDLP_PROXY` to route
through a proxy on purpose). `YTDLP_COOKIES_FILE` is wired only when set. Both are
treated as **credentials**, never surfaced in errors, so keep them out of logs
and shared configs.

Voxint layers four controls, each closing what the one before it cannot. The
first two are userland gates inside the app; the last two are network policy you
deploy around it (see architecture.md for the gate internals):

1. **Submit gate** (`ingest.validate_ingest_url`). Rejects a non-http(s) or
   malformed URL, embedded credentials, `localhost`, or a private IP *literal* at
   submit time, before a row exists. It does not resolve DNS, so a name that looks
   public now can still rebind later.
2. **Resolved-host gate** (`media.netcheck`, download time). Re-resolves the host
   in the worker just before the download and refuses it if any resolved address
   is non-public, closing the rebind-after-submit window for DNS names. It cannot
   follow yt-dlp's own independent re-resolution, its redirects, or an
   extractor-constructed URL.
3. **Egress proxy overlay** (`compose.ytdlp-egress.yaml`, opt-in, below). Vets and
   pins every yt-dlp connection at the connection boundary, so redirects and
   extractor-built destinations that resolve to private space are refused too. It
   cannot constrain a helper process that ignores the proxy.
4. **Network policy** (a host egress firewall, or a Kubernetes `NetworkPolicy`,
   below). Denies the download path any kernel-level route to RFC1918 /
   link-local / `169.254.169.254`, covering even a proxy-ignoring helper.

Gates 1 and 2 do not close the residual on their own, and no doc should read as if
they do: a rebind between the worker's check and yt-dlp's fetch, an HTTP redirect
to a private address, or an extractor-constructed private URL all slip past a
userland check. The proxy overlay (3) closes them for yt-dlp's own HTTP(S)
traffic, and the network-policy layer (4) is what closes the residual for
genuinely untrusted URLs. A blocked or refused download is a clean FAILED @
acquire the operator **Retries**; it never loops.

#### Restricted URL-download overlay (opt-in, recommended for untrusted URLs)

The `compose.ytdlp-egress.yaml` overlay ships this restricted egress so you don't
have to build it by hand. Stack it after the base file (and after any GPU/CPU
tier):

```bash
docker compose -f compose.yaml -f compose.ytdlp-egress.yaml up -d
# with a GPU tier, for example:
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.ytdlp-egress.yaml up -d
```

It runs a small filtering forward proxy (the same Voxint image, no extra
download) on an internal network, points yt-dlp's always-passed `--proxy` at it
(`YTDLP_PROXY`), and applies the **same** public-address policy the worker gate
uses (`voxint.media.netcheck.ip_is_public`) **at the connection boundary**,
connecting only to the vetted public IP. Because the proxy, not yt-dlp, makes
the outbound connection, this closes the rebind window and refuses redirect /
extractor destinations that resolve to a private address. The worker keeps its
normal network, so Postgres, Redis, the model services, and the LLM/research/
notify endpoints are unaffected.

**What it does and does not cover**: it constrains the
HTTP(S) traffic that honours yt-dlp's `--proxy`, *including* its redirects and
extractor-constructed URLs. It is **not** a kernel-level route removal and **not**
a sandbox: a helper yt-dlp spawns that ignores the proxy (e.g. ffmpeg for some
streaming formats), or the worker container's own routable network, is beyond it.
For that last mile, additionally deny the worker a route to RFC1918 / link-local /
`169.254.169.254` with a host-level egress firewall. A refused destination is the
same clean FAILED @ acquire you **Retry**.

#### Kubernetes: restricted egress with a NetworkPolicy

On Kubernetes the layer-4 firewall above is a `NetworkPolicy`, and it has to bind
to the pod where the download and any helper it spawns actually run: the
**worker** pod. yt-dlp and an ffmpeg helper share the worker's network namespace,
so a policy on any other pod (the proxy included) never sees the helper's traffic,
and only a worker-scoped policy can stop a proxy-ignoring helper reaching private
space. The catch is that the worker also needs its in-cluster dependencies
(Postgres, Redis, the model services, the egress proxy, DNS), which sit on private
addresses, and so does any other private target it legitimately reaches: the
bundled `voxint-llm` pod, a LAN LLM endpoint, or a LAN SearxNG for web research.
Once any egress rule exists the pod is default-deny for everything else, and the
public-internet rule below deliberately carves private space out, so each of these
needs its own explicit allow or it is denied with no hint why. NetworkPolicy
egress rules are additive: the allow rules and the public-internet rule combine,
and their order does not matter.

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: voxint-worker-restricted-egress
  namespace: voxint
spec:
  podSelector:
    matchLabels:
      app: voxint-worker
  policyTypes:
    - Egress
  egress:
    # 1. DNS. Shown for CoreDNS in kube-system; substitute your cluster's DNS
    #    namespace and pod labels.
    - to:
        - namespaceSelector:
            matchLabels:
              kubernetes.io/metadata.name: kube-system
          podSelector:
            matchLabels:
              k8s-app: kube-dns
      ports:
        - { protocol: UDP, port: 53 }
        - { protocol: TCP, port: 53 }
    # 2. The worker's private-address dependencies. Match the real labels of your
    #    own pods. Any other private target the worker must reach (the bundled
    #    voxint-llm pod, a LAN LLM endpoint, a LAN SearxNG) needs its own allow
    #    here too, or the public rule below denies it.
    - to:
        - podSelector: { matchLabels: { app: voxint-postgres } }
        - podSelector: { matchLabels: { app: voxint-redis } }
        - podSelector: { matchLabels: { app: voxint-whisper } }
        - podSelector: { matchLabels: { app: voxint-pyannote } }
        - podSelector: { matchLabels: { app: voxint-titanet } }
        - podSelector: { matchLabels: { app: voxint-egress-proxy } }
    # 3. The public internet, with private, shared, and link-local space carved
    #    out. 169.254.0.0/16 covers the cloud metadata endpoint (169.254.169.254);
    #    100.64.0.0/10 is carrier-grade NAT some overlay networks assign from. For
    #    a proxy-ignoring helper this list is the ONLY egress control, so add any
    #    other special-use range your network uses.
    - to:
        - ipBlock:
            cidr: 0.0.0.0/0
            except:
              - 10.0.0.0/8
              - 172.16.0.0/12
              - 192.168.0.0/16
              - 100.64.0.0/10
              - 169.254.0.0/16
        - ipBlock:
            cidr: ::/0
            except:
              - fc00::/7
              - fe80::/10
              - fec0::/10
```

Caveats before you rely on it:

- **The cluster needs a working `NetworkPolicy` implementation** (Calico, Cilium,
  or Flannel with its policy controller enabled). Plain Flannel with no policy
  controller accepts the manifest and enforces nothing, so confirm enforcement
  before treating this as a control.
- **Match every selector to your cluster, then test.** The DNS rule targets
  CoreDNS in kube-system; the component labels are placeholders you replace with
  your own pods' labels. Some CNIs evaluate egress against a destination Service
  ClusterIP before it is rewritten to the backing pod, so a `podSelector` allow may
  not match Service traffic; if DNS or a dependency fails closed after you apply
  the policy, add an `ipBlock` allow for your cluster's Service CIDR. Then verify
  UDP and TCP DNS and one real download from the worker.
- **The `ipBlock` list is a coarse kernel-level backstop, not the precise policy.**
  It denies the well-known ranges by CIDR; the shared
  `voxint.media.netcheck.ip_is_public` check (used by both the worker gate and the
  proxy) stays authoritative per-address and also unwraps the IPv4-in-IPv6
  embeddings a static CIDR list cannot express (mapped, 6to4, Teredo, NAT64),
  judging the private IPv4 inside. For yt-dlp's own traffic the proxy applies that
  precise check, so run both; a proxy-ignoring helper has only this list, so widen
  the `except` entries to every special-use range your network uses.

Keep the egress proxy running alongside this policy. On Kubernetes, deploy the
proxy in-cluster and point the worker's `YTDLP_PROXY` at it (rule 2's
`voxint-egress-proxy` allow is the worker reaching it). Under a cluster-wide
default-deny, give the proxy pod its own egress policy too: DNS and the same
public-except-private rule, with no in-cluster allows. The proxy (layer 3) does
the precise per-connection vetting and IP pinning for yt-dlp's own HTTP(S)
traffic; this worker policy (layer 4) is what contains a helper that ignores the
proxy.

### Web research retrieval (issue #39; off by default)

`voxint research search "<query>"` and `voxint research read <url>` are the
operator surface of the controlled retrieval capability (`voxint.research`,
the library the future research loop, issue #40, will consume). Everything is
**off** until `VOXINT_WEB_RESEARCH=true`, and the capability is independent of
`LLM_ENABLED` in both directions.

Minimal enablement (SearxNG is the built-in provider; a LAN/private instance
is the expected setup and explicitly allowed, and every *result* URL is still held
to the full public-address egress policy):

```bash
VOXINT_WEB_RESEARCH=true
WEB_SEARCH_BASE_URL=http://<your-searxng-host>:8888   # must serve format=json
# WEB_SEARCH_API_KEY=...   # only if your instance sits behind an auth proxy
```

These four settings (the web-research master toggle, the enrichment-producer
toggle below, the endpoint, and the API key) are also editable from
**Settings → Sources & research** (issue #76): a saved value wins over the
environment and takes effect on the next job with no restart. The env values above
are the fallback when the settings row is blank. The `WEB_READ_*` /
`WEB_SEARCH_MAX_RESULTS` / timeout caps stay env-only (they are per-job budget
knobs, deliberately not runtime-editable).

Verify the egress policy by hand after enabling:

```bash
voxint research search "test query"          # normalized title/url/snippet list
voxint research read https://example.com/    # extracted text
voxint research read http://169.254.169.254/ # must refuse: invalid_input
```

Unlike yt-dlp ingestion, `read_url` owns its connections, so redirects and DNS
rebinding ARE covered on this path: every redirect hop is re-validated and the
connection is pinned to the vetted address (details in architecture.md, "Web
research egress"). Caps (`WEB_READ_MAX_BYTES`, `WEB_READ_MAX_REDIRECTS`,
`WEB_READ_TOTAL_SECONDS`, `WEB_READ_MAX_TEXT_CHARS`,
`WEB_SEARCH_MAX_RESULTS`, timeouts) are all env-tunable; see `.env.example`.
Compressed responses are refused by design (identity-only), and every fetch
writes one attribution log line (feature, reason, host, verdict, bytes,
duration; never the URL or query).

### Web-research speaker enrichment (issue #40; off by default)

With retrieval verified, the `web_researcher` producer adds the research loop
on top. It needs **all three** gates (refused at startup otherwise, and
re-checked by the worker before any queued job runs):

```bash
ENRICHMENT_WEB_RESEARCH_ENABLED=true
VOXINT_WEB_RESEARCH=true      # + WEB_SEARCH_BASE_URL, as above
LLM_ENABLED=true              # + LLM_BASE_URL / LLM_MODEL / LLM_API_KEY
```

> The LLM endpoint, model, and API key can also be set in the UI (setup wizard /
> Settings, issue #10); a UI-saved value wins over these env vars, and the key is
> resolved live per job. The **`LLM_ENABLED` gate above is env-only for enrichment**:
> the UI enhancement toggle governs per-run transcript enhancement, not the
> enrichment producers, so web research and run assets still require
> `LLM_ENABLED=true` in the environment.

Operate it from the speaker's detail page (`/speakers/{id}`): the "Web research" block
shows the exact budget a job will run under (`RESEARCH_MAX_SEARCHES=3`,
`RESEARCH_MAX_READS=5`, `RESEARCH_MAX_ROUNDS=5`,
`RESEARCH_DEADLINE_SECONDS=300`; env-tunable, never raisable per job), an
optional note passed to the researcher as seed context, and a Start button.
While a job runs the block polls every 3 s with live search/read/round
counters and a Cancel control (cooperative: the loop stops before its next
round, and an in-flight fetch finishes first). Jobs run on the Celery worker;
`voxint research speaker <speaker-uuid> [--note …]` runs one inline for
headless use.

Findings land as **drafts** under the same block (field, value, source URL
with fetch time, and the verbatim supporting quote), and nothing touches the
speaker until you accept a draft, field by field. Accepted claims remain a
reviewable collection (never a canonical profile, never identity; see
`docs/quality-gates.md`). A job that ends `found=false` records an
authoritative "looked, found nothing" generation that retires prior
proposals; a **failed or cancelled** job records nothing. There are no
automatic retries: a failed job shows its error on the card, so fix the cause
(provider down, LLM endpoint unreachable, model too weak to follow the
protocol) and start a fresh job. If the broker is down at start, the job
stays queued; cancel it and retry once the broker is back.

### Bundled local LLM (issue #67; optional, no API key)

By default, transcript enhancement and run-asset generation call a
bring-your-own OpenAI-compatible endpoint (`LLM_BASE_URL` / `LLM_MODEL` /
`LLM_API_KEY`). The opt-in `compose.llm.yaml` overlay instead ships a vendored,
Apache-2.0 **Qwen3-4B-Instruct-2507** served locally by llama.cpp, so an
operator gets working enrichment with **no external key**. Layer it on top of
your compute tier:

```bash
docker compose -f compose.yaml -f compose.cpu.yaml -f compose.llm.yaml up -d
```

Then enable it in **Settings → General → Advanced → "Use the bundled local model"** (or
`LLM_BUNDLED_ENABLED=true`); `LLM_ENABLED` must also be on (it is the master
enhancement gate). The bundle is **scoped**: it powers **transcript
enhancement, translation, the #758 LLM clean-up copy, and run-asset summaries +
entity mentions**. Web research, LLM
speaker-name suggestions, and run-asset **topics** stay on the BYO endpoint and
never fall back to the bundle; #66 measured that a small local model isn't
reliable at those. When the bundle is active for a run-asset job and no distinct
BYO endpoint is configured, topics is silently skipped rather than generated
badly; when the bundle is active **and** a distinct BYO endpoint is also
configured, topics generate on that BYO endpoint (#106). The overlay publishes
**no host port**: only the worker reaches `voxint-llm` by service DNS.

⚠ CPU is a slow backstop for a dense 4B model: enhancement (~20 s) and
small/medium run-assets are fine, but large transcripts are not, so the bundled
run-asset input is clamped to `LLM_BUNDLED_RUN_ASSETS_MAX_INPUT_CHARS`
(16k, vs the BYO `RUN_ASSETS_MAX_INPUT_CHARS=48000`). A GPU is strongly
recommended: uncomment the `-ngl 99` + device-reservation block in
`compose.llm.yaml`. The pinned serving profile and provenance are in
[gpu-contracts.md](gpu-contracts.md).

### Synthetic-speech detection plugin (issue #145; optional)

The synthdetect plugin scores recordings for AI-generated speech using a
fine-tuned w2v2-AASIST classifier with Platt-calibrated risk scores. It runs as
a standalone GPU service deployed via `compose.plugin-synthdetect.yaml`. Layer it
on top of a GPU stack:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml \
               -f compose.plugin-synthdetect.yaml up -d
```

Enable it in **Settings → Synthetic-speech detection** (or
`SYNTHDETECT_ENABLED=true`). With `SYNTHDETECT_AUTOGENERATE=true`, completed
pipeline runs are scored automatically; otherwise, use the **Score** button on a
run's detail page. In multi-user mode, toggling these settings and triggering
manual scoring are admin-only actions (reviewers get 403).

| Variable | Default | Purpose |
|---|---|---|
| `SYNTHDETECT_ENABLED` | `false` | Master switch. When false, the plugin is dormant. |
| `SYNTHDETECT_AUTOGENERATE` | `false` | Auto-score completed runs. |
| `SYNTHDETECT_URL` | `http://localhost:8025` | Service URL (the overlay overrides to `http://synthdetect:8025`). |
| `SYNTHDETECT_HTTP_TIMEOUT_SECONDS` | `120` | HTTP timeout for scoring requests. |

The service requires 1x NVIDIA GPU (tested on RTX 3060 12 GB). Weights are baked
into the image (no download at startup). When the service is not running or the
plugin is disabled, the pipeline completes normally; recordings are not scored.

The run detail page shows a risk chip (low/medium/high) and the raw logit. A
per-run report page shows all scored turns for that recording. Known limitations
(Chatterbox evasion #252, VoxConverse channel confound #253) are disclosed on
the report page and documented in
[gpu-contracts.md](gpu-contracts.md#synthetic-speech-detection-synthdetect).

Building from source:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml \
               -f compose.plugin-synthdetect.yaml \
               -f compose.plugin-synthdetect.build.yaml \
               build synthdetect
```

Weights must be staged before building; see `services/synthdetect/Dockerfile`.

#### Backfill CLI

`voxint synthdetect backfill` scores completed runs that are missing results or
whose results are stale (the source content hash, inference space, or calibration
policy changed since the last scoring). The synthdetect service must be running
and the plugin enabled in settings.

```bash
# Score all stale runs (default):
voxint synthdetect backfill

# Score a single run:
voxint synthdetect backfill <run-id>

# Force-score all completed runs, not just stale ones:
voxint synthdetect backfill --force
```

Stranded QUEUED jobs (from a prior crash) are adopted and run inline. The command
exits 0 on success, 2 if the plugin is disabled or the service is unreachable.

### Run-level assets (issue #41; off by default)

The editor page can carry three machine-generated assets: a **summary**,
a **topic list**, and **entity mentions** (grounded spans referencing the
transcript segments they occur in). Generation is on demand via the
configured enhancement LLM and needs (refused at startup otherwise, and
re-checked by the worker before any queued job runs):

```bash
ENRICHMENT_RUN_ASSETS_ENABLED=true
LLM_ENABLED=true              # + LLM_BASE_URL / LLM_MODEL / LLM_API_KEY
```

Operate it from the editor page (`/media/{id}/editor`): "Generate all" or per-kind
Generate/Regenerate buttons; while a job runs the block polls every 3 s with
a Cancel control. The endpoints remain run-scoped. The three kinds succeed
and fail independently: one failing shows its error on its own card and never blocks or retires the
others. Every asset shows when it was generated, by which model, and whether
it is **stale** (the transcript, metadata, or notes changed since, e.g.
enhancement rewrote segment text); regeneration supersedes, never edits.
Long transcripts are head+tail truncated to `RUN_ASSETS_MAX_INPUT_CHARS`
(the card says so). Assets ride the `/runs/{id}/export.json` envelope under
the additive `enrichment_assets` key. `voxint enrich assets <run-uuid>
[--kind summary|topics|entity_mentions]` runs generations inline for
headless use. Optionally, `ENRICHMENT_RUN_ASSETS_AUTOGENERATE=true` enqueues
generation automatically when a run completes (kinds whose current asset
already matches the source are skipped; a broker outage defers, never fails
the run). Summaries and topics are the model's reading, not a verified
record, so the UI labels them machine-generated; entity spans that cannot be
located verbatim in their segment are dropped and counted rather than shown.

The mutation forms that require a CSRF token include `POST /media/submit`,
`/media/fetch`, `/runs/{id}/requeue`, `POST /review/{id}/claim` (claiming mints
the run's claim token, so it has none of its own to gate a forged POST), the
web-research forms on `/speakers` (start, cancel, and per-draft accept/reject,
each under its own token action), the run-asset forms on `/media/{id}/editor` (generate and
cancel, each under its own token action), and the clean-up forms on
`/runs/{id}/cleanup` (likewise). Since v0.27.0, the app auto-generates
a CSRF secret on first start and persists it to `.csrf_secret` in the media
root (`MEDIA_ROOT`, `/data/media` inside the container), created with 0600
permissions, so forms survive restarts and work across workers without manual
configuration. To rotate it, delete that file and restart the app; open forms
then need a page reload. Set `CSRF_SECRET` explicitly to override the
auto-generated value (useful when multiple app instances share no filesystem).

### LLM clean-up (issue #758; on demand, needs the LLM)

The LLM clean-up page (`GET /runs/{run_id}/cleanup`) asks the configured LLM for a
deletions-only copy of a run's corrected transcript, aimed at contextual
fillers (`I mean`, `you know`, false starts) that the fixed filler list cannot
catch. It has no feature flag of its own: it is available whenever the LLM is
enabled (`LLM_ENABLED` or the in-UI toggle), and only when the operator clicks
**Generate**. Nothing generates it automatically. The lay-reader guide is
[Clean up with the LLM](how-to/cleaning-up-with-the-llm.md).

The model returns each numbered line cleaned. Voxint keeps a proposal only
when its words are an in-order subsequence of the line's words, then rebuilds
the line from the source characters, so the model never contributes text. A
proposal is rejected for the whole line, and the line kept verbatim and
counted, when it:

| Reason | Meaning |
|---|---|
| `not_deletion` | substitutes or inserts a word |
| `protected` | deletes a protected word: a token with a digit, an English number word, a negation (`not`, `never`, any `n't` form, ...), or a likely name (a capitalised word that does not start a sentence, except `I` and its contractions) |
| `whole_line` | deletes every word of the line |
| `unanchored` | changes a line with no word timings, whose deletions could not be anchored to word identities |
| `malformed` | got no parseable reply after retries and bisection |

The prompt (version 2, #794) asks for deletions only and names what to
delete: hesitation sounds, stutters and repeats, abandoned false starts, and
padding phrases such as "you know", "I mean" and "kind of" when the sentence
means the same without them. It keeps those phrases when they carry meaning,
leaves "like", "so", "well" and "right" alone, and keeps any word the
operator asked to keep. The effective filler list is sent as hints and
recorded as provenance, with the model and prompt version. Suggestions
made with version 1 keep `prompt_version: 1`. Runs detected as a language
other than English are refused; runs with no detected language are allowed and the page says the
language was not verified. Generations are immutable rows in `run_cleanups`,
superseded by the next one; freshness uses the translation source hash, so an
edit or split makes a clean-up stale and a speaker rename does not.

Mechanics:

- **Routes.** `POST /runs/{run_id}/cleanup/generate` (409 with the reason when
  the LLM is off, the language is not English, there is no transcript, or a job
  is already active; 503 when the job was queued but the broker was
  unreachable) and `POST /runs/{run_id}/cleanup/{job_id}/cancel`, which works
  even with the LLM since disabled. Each takes its own CSRF token action
  (`cleanup-generate`, `cleanup-cancel`). `GET /runs/{run_id}/cleanup/status`
  is the polled status block; once the job ends it answers an htmx poll with
  `HX-Redirect` to the page.
- **Worker.** The job runs as the `voxint.cleanup_run` task on the default
  `celery` queue, like translation. On a split deployment (see "GPU memory on
  a single, modest GPU" above) it is therefore consumed by the GPU-lane worker,
  not `worker-post`. It batches lines by `LLM_BATCH_MAX_SEGMENTS` and
  `LLM_BATCH_MAX_CHARS`, retries `LLM_ATTEMPTS_PER_BATCH` times, then bisects.
  With GPU sharing on (issue #748), it waits for the post phase like the other
  LLM jobs. The recovery sweep republishes jobs left QUEUED by a broker outage,
  and the jobs page lists them.
- **Cancel.** A queued job ends at once. A running job checks for a cancel
  before and after every model call; a reply already in flight is discarded and
  nothing is stored. A job whose transcript changed while the model was
  working fails rather than storing a mismatched copy.


### LLM endpoint timeouts: local models and proxies

Everything LLM-backed (transcript enhancement, the name pass, run assets,
web research) shares one per-attempt timeout, `LLM_TIMEOUT_SECONDS`
(default 300 s). The default is sized for **local models**: on maintainer
hardware, entity-mention extraction with a ~35B model routinely takes
180–300 s per call, and shorter timeouts made the default configuration fail
for exactly the self-hosted deployments this project targets. Cloud
endpoints answer in seconds and never wait out the timeout on a healthy
connection (connection establishment has its own short cap, so an
unreachable endpoint still fails fast). What the generous default does cost:
an endpoint that accepts connections but hangs mid-response is detected
slowly. For transcript enhancement the worst case before the circuit
breaker stops calling is `LLM_CONSECUTIVE_FAILURE_LIMIT ×
LLM_ATTEMPTS_PER_BATCH × LLM_TIMEOUT_SECONDS` (30 minutes at the defaults).
If you only use a fast cloud endpoint, lowering `LLM_TIMEOUT_SECONDS` tightens
that.

Two ceilings the client timeout **cannot** override:

- **A proxy in front of your endpoint.** Proxies impose their own request
  ceilings and return HTTP 408 when a call exceeds them, regardless of what
  Voxint is configured to wait. On the maintainer's deployment, an
  OpenAI-compatible proxy 408'd at its own **180 s** ceiling despite a
  higher client timeout; defaults vary by product, version, and
  configuration, so check yours. If long local-model calls fail with 408
  despite a high `LLM_TIMEOUT_SECONDS`, raise the proxy's own
  request-timeout setting. The effective limit is always the *lower* of the
  client timeout and every proxy/backend ceiling between Voxint and the
  model.
- **The web-research deadline.** `RESEARCH_DEADLINE_SECONDS` (default 300 s)
  is checked between research rounds, never mid-round: a round's model call
  (and, on a malformed reply, its one repair call) always finishes first. A
  single slow local-model call can consume most of the deadline, leaving the
  researcher one round before it is forced to conclude. With a local model
  in the 180–300 s-per-call range, raise the deadline to several multiples
  of your typical call time if you want multi-round research.

### Reasoning models: turning thinking off

A reasoning model (Qwen3 and similar) emits a chain-of-thought before its
answer. On the heavy calls, entity-mention extraction and multi-round research,
those traces can consume the whole `LLM_TIMEOUT_SECONDS` window before any answer
begins, so the call fails with a read timeout even on a fast local GPU. Set
`LLM_DISABLE_THINKING=true` to send the vLLM chat-template switch
(`chat_template_kwargs.enable_thinking=false`) on every request, BYO and bundled
alike, which skips the thinking phase. It is off by default because a BYO or
OpenAI endpoint rejects the unknown field, so enable it only when both endpoints
honor it (vLLM does). If a heavy job times out against a reasoning model, prefer
this over raising the timeout.

## Auto-enrollment

When a pipeline run completes and a diarization label sounds like no one on
the roster (no speaker reaches the proposal-tier cosine), auto-enrollment
creates an unnamed speaker profile ("Voice 1", "Voice 2", ...) and resolves the
label automatically. A label that resembles someone but not distinctly (it
passes the cosine bar but misses the margin or vote agreement, or, when
only one speaker is known, falls short of the grounded cosine) creates no
profile: it is left for review, with its closest speaker kept in the
auto-enroll evidence, because a new "Voice N" there would usually duplicate a
person you already have. Labels that match an
existing enrolled speaker at the **proposal-tier** thresholds (cosine >= 0.60,
see [quality-gates.md](quality-gates.md)) are linked to that speaker and shown
under their name. A link that also meets the grounded tier joins the speaker's
voiceprint straight away; a weaker one waits for a person's confirm (an unnamed
"Voice N" whose first recording was restarted keeps its links, so the restarted
recording links back to it rather than creating a duplicate). A person's assign or confirm of a
label to an existing speaker adds that label's sample to their voiceprint. Labels with too little speech to compare (minimum
turns or duration) are skipped and left for manual review.

Auto-enrollment is on by default (`AUTO_ENROLL=true` in `.env`). Set
`AUTO_ENROLL=false` to disable it and leave all labels for human adjudication.
Auto-enrolled speakers appear in the roster's "Saved voices waiting for a name" section with
sequential display names (named but unverified speakers sit under "Named, not
yet confirmed"). They carry full embeddings and participate in
cross-run matching the same way manually enrolled speakers do.

Adjudication decisions from auto-enrollment use `Decision.AUTO_ENROLL` and
`Resolution.AUTO_ENROLL`, keeping them distinct from human rulings in the
ledger. Every auto-enrollment decision also persists per-label diagnostic
data (similarity, margin, vote agreement, top candidate, roster size at
decision time) in the `auto_enroll_evidence` table, including near-misses
that did not meet thresholds. This evidence is retained for threshold tuning
and debugging without re-running the pipeline. It holds one row per voice
label, so a later pass over the same run replaces it.

### After a restart

A restart from transcription or earlier keeps the run id, revokes every ruling
on the run, deletes the speaker embeddings the run produced, and raises the
run's `processing_cycle` by one, all in one transaction. The new diarization
reuses the label names (`SPEAKER_00` and so on). Auto-enrollment's ruling is
keyed `auto_enroll:{run}:{label}:c{processing_cycle}`, so the restarted run
writes a new ruling for each label instead of colliding with the revoked one.
A worker retry in the same cycle reproduces the key and changes nothing.
Rulings written before issue #881 carry the older key without the `:c` suffix; they
are kept as they are.

- A label that matches a roster speaker is linked to them. A speaker left
  with no embeddings and no live ruling after the restart is archived by the
  restart, so it cannot be matched, and the label gets a new, higher
  "Voice N".
- A restart from a stage after transcription raises the cycle but keeps the
  rulings, so the existing auto-enroll ruling still resolves its label and
  nothing is written again.
- An auto-enroll ruling revoked by anything other than a restart (a revoke
  whose key does not start with `restart-void:`) is not redone in the cycle
  it was written in. For an old-format ruling the cycle is unknown, so such a
  revoke keeps that label from being auto-enrolled again.
- Auto-enrollment reads the cycle before it looks at the labels and again
  once it holds the run row's lock. If a restart committed in between, or the
  run is no longer completed, the pass stops without writing anything; the
  restarted run auto-enrolls when it completes. Lock order is the
  auto-enrollment advisory lock, then the run row, then speaker rows. A
  restart locks the run row first and never takes the advisory lock, so the
  two wait for each other instead of deadlocking.

### Backfill

Existing completed runs with unresolved labels can be retroactively processed:

```bash
docker compose exec api voxint speakers auto-enroll-backfill --dry-run   # preview: rolls back all changes
docker compose exec api voxint speakers auto-enroll-backfill --limit 10  # process at most 10 runs
docker compose exec api voxint speakers auto-enroll-backfill             # process all eligible runs
docker compose exec api voxint speakers auto-enroll-backfill --run-id <uuid>  # single run
```

`--dry-run` runs the full enrollment logic inside a transaction and rolls back,
printing per-run counts (created, matched, skipped) without persisting anything.
The backfill processes runs oldest-first and is safe to interrupt: each run
commits independently. It reads each run's cycle under that run's lock, not
once at startup. A run restarted, or back in processing, after the backfill
listed it is reported as `left alone` and counted in the summary; run the
backfill again once that run completes.

## Upgrading the titanet embedding space

When a new titanet image reports a different `embedding_space`, preview the
voice-vector migration and then run it:

```bash
docker compose exec api voxint speakers re-embed --dry-run
docker compose exec api voxint speakers re-embed
```

The command reads the target space from titanet's `/healthz`. If that field is
unavailable, it obtains the space from the first real embedding response. It
updates existing `diarization_turns` vectors in place, re-derives sourced
`speaker_embeddings` centroids, and refreshes speaker proposals and match
candidates. It does not re-transcribe audio, replace turn rows, or touch
`transcript_segments`.

Each run commits as one transaction. An enrolment row is reported as `stale
(manual attention)` when its source run and label no longer yield an eligible
centroid, usually because every window was skipped. The row is retained in its
old space. Manual imports and tutorial seed embeddings without a source run are
reported as unmigratable and are also retained. Use `--run <uuid>` to restrict
the migration to one completed run, and `--yes` to skip confirmation.

## Naming a voice from the command line

`voxint speakers name` names a voice in a finished recording without opening
the console. It writes the same ledger the console writes, so the console, the
exports and the read mode all show the result.

```bash
docker compose exec api voxint speakers name <run-id>                        # list the run's voices
docker compose exec api voxint speakers name <run-id> SPEAKER_01 "Sam Ortiz"  # name one voice
docker compose exec api voxint speakers name <run-id> "Voice 3" "Sam Ortiz"   # the current name works too
```

The new name can't have the saved-voice shape (`Voice` and a number, such as
"Voice 3"): those names are kept for voices Voxint saves by itself, and every
naming path (console, Speakers page, merge, CLI) refuses one.

With only a run id, the command prints each diarization label, its current
name, how that name was decided (`human_assign`, `auto_enroll`,
`grounded_cosine`, `unresolved`, and so on) and its talk time. The name is the
one the transcript shows, so a roster speaker that reads the same as another
voice in the run, ignoring case, carries ` (saved voice)` (see "Voice names
that clash" under [Exporting transcripts](#exporting-transcripts)).

The voice is a diarization label or the voice's current name, with or without
the ` (saved voice)` the list adds. A name that matches more than one voice in
the run, in any letter case, is refused as ambiguous and the refusal lists the
voices as shown: type the label, or the name exactly as listed. So in a clash
the plain `"Voice 2"` is refused, and `"Voice 2 (saved voice)"` picks the saved
voice. A label is refused the same way when another voice is shown under that
label as its name; rename that voice first.

The new name may also be a saved voice's name as the list shows it, such as
`"Voice 2 (saved voice)"`: the voice you are naming then joins that saved
voice, and the stored name stays `Voice 2`. When two saved voices in the run
are listed that way in different letter case (a saved `Voice 2` and a person
`voice 2`), the name doesn't say which one to join, so it is refused with
their labels; assign the voice in the review console instead.

With a voice and a name it runs one transaction and reports each effect:

- The name belongs to an active speaker on the roster: the label is assigned to
  that speaker. Naming a voice with the name it already has changes nothing.
- The voice is a placeholder, a `Voice N` speaker that Voxint created
  automatically (not one it merely matched) and nobody has named since
  (undoing that naming makes it a placeholder again): the
  speaker is renamed and the label gets a human assignment, whichever way
  the label reached that speaker. Because the rename reaches every recording
  that carries the speaker, the command first prints those recordings and
  stops (exit 2) unless you add `--everywhere`. The rename prints the
  `voxint speakers undo-name <event-id>` command that undoes it, and until
  when.
- Otherwise a new speaker is enrolled from the voice's audio, as the console's
  enroll action does. A voice with no usable audio cannot be enrolled.

Refusals, with nothing written: the run is not completed; anyone holds a live
review claim on the run, you included (a command-line claim would log the
console tab out of its review); the voice is unknown or ambiguous; the name
belongs to a merged or archived speaker; the name would read the same as a
different voice (#846). That last one covers these cases:

- The name is another voice's label, such as `SPEAKER_01`.
- Another voice in the run already shows the name without being that speaker,
  such as an unnamed voice showing `Voice 2` from its label number.
- The name matches what another voice shows only in letter case. To name the
  voice the same person, type the name exactly as shown.
- The voice you are naming shows the name only from its label number, such as
  `Voice 1`. That is not a name yet, and saving it would make it clash with
  other recordings' unnamed voices, or join an unrelated saved voice already
  called that.
- The voice already shows the name in a different letter case. Type it exactly
  as shown to keep it.
- The name ends with `(saved voice)` (any letter case) and is not a saved
  voice's name as listed. Voxint adds that to shown names to tell two voices
  apart, so it is never part of a name. Every naming path refuses it with the
  same message: the voice card and picker, the line menu, the merge panel's new
  name, the Speakers page and this command.
- A placeholder rename would make two voices read the same in another
  recording it reaches.

Naming a voice after a person another voice in the run already shows still
assigns it to that person, and naming a voice with the name it already shows
still changes nothing. The command never claims the run.

`--json` prints the result, or the plan that `--everywhere` would apply, as
JSON. `--everywhere` never overrides a refusal.

A later ruling in the console supersedes the assignment. A rename stays until
it is undone. `voxint speakers undo-name <event-id>` undoes it within the undo
window (`UNDO_CROSS_RECORDING_GRACE_SECONDS`, one hour, when the rename
reached other recordings; `UNDO_GRACE_SECONDS`, five minutes, otherwise). The
undo is refused if the speaker was renamed again, merged or archived since, if
its old name now belongs to another speaker, if its new name has been used
since (another voice assigned to it, or a speaker merged into it), if the
speaker has reached a recording since that the rename did not list (a pipeline
match or auto-enroll link), if the recording's ruling changed, or if the
recording or its ruling has been deleted. A rename that the console's
**Are two of these voices the same person?** merge made (merging voices into a new name
renames the one automatically saved placeholder among them) is undone with
that merge: `undo-name` refuses it while the merge's rulings stand. The event keeps the recording's and
the ruling's ids with no foreign key, so a name event never blocks deleting a
run. A successful
undo prints how many summaries and topic lists are up to date again and how
many were made again under the new name since; those stay out of date. Every rename and undo is recorded in the
append-only `speaker_name_events` table. Its rows go only when the speaker is
deleted from the Speakers page (revision 0080), which needs the speaker and
every speaker merged into it to be unused.

The list of other recordings is a snapshot. The console and the command both
compare a fingerprint of the plan just before writing and refuse when it
changed, but other runs are not locked while the rename commits: a recording
linked to the speaker by a pipeline run finishing in that same moment takes
the new name without having been listed. The same holds for the undo checks.

## Deduplicating the speaker roster

After batch ingest or a re-embed migration, the roster may contain duplicate
speakers (separate entries for the same voice). `voxint speakers dedup` finds
probable duplicates by comparing every pair of enrolled speakers using embedding
cosine similarity:

```bash
docker compose exec api voxint speakers dedup                        # report only (dry-run is the default)
docker compose exec api voxint speakers dedup --threshold 0.75       # tighter detection (default: configured grounded_min_cosine)
docker compose exec api voxint speakers dedup --merge                # report and merge safe pairs (interactive confirmation)
docker compose exec api voxint speakers dedup --merge --yes          # merge without confirmation
docker compose exec api voxint speakers dedup --merge --merge-threshold 0.90  # raise the auto-merge floor (default: 0.85)
```

Without `--merge`, the command prints a table of probable duplicate pairs with
their cosine similarity and exits. With `--merge`, it additionally merges pairs
that meet the merge threshold, using a direction heuristic that prefers named
speakers over placeholder names. Two safety guards prevent destructive merges:
pairs where both speakers have a non-placeholder name are skipped (the operator
should decide which name wins), and pairs that are not disjoint in their source
runs are skipped (they may be distinct speakers who sound alike in different
contexts). The merge is an atomic batch operation: all safe pairs commit together
or not at all.

## Reconciling cold-start proposals

When speakers are processed while the roster is still small (the "cold start"
period), their proposals may be weaker than what the same matcher would produce
against today's larger roster. `voxint speakers reconcile` identifies those runs
and re-derives their speaker proposals:

```bash
docker compose exec api voxint speakers reconcile --dry-run          # list affected runs, no writes
docker compose exec api voxint speakers reconcile                    # apply (interactive confirmation)
docker compose exec api voxint speakers reconcile --yes              # apply without confirmation
docker compose exec api voxint speakers reconcile --run <uuid>       # restrict to one run
```

Cold-start detection works per embedding space: it compares the roster size at
the time each run was matched against the current roster size and flags runs
where the roster has grown significantly since. In `--dry-run` mode the command
reports a semantic before/after diff for each affected run (added, removed, and
changed speaker assignments) without writing anything. Without `--dry-run`, each
run's proposals are replaced in a per-run transaction (safe to interrupt; runs
reconcile independently).

Scoring a run, here, after `voxint speakers reembed`, or when a run is restarted
from its matching stage, leaves out the voice samples taken from that run. A
"Voice N" saved from one of the run's own labels would otherwise match that
label perfectly and confirm itself. The roster count that cold-start detection
records still counts every speaker.

Run this after a large batch ingest or after merging duplicates with `dedup`,
when the roster has stabilized enough that earlier runs would benefit from the
richer context.

### Automatic re-matching after roster changes

The beat task `voxint.speaker_propagate` re-matches earlier runs whenever the
roster changes in a way matching can see: a new or removed voice sample, a
ruling that makes a sample count or stop counting, an archive or a merge, or a
change to the matching settings. It runs every 60 seconds on the post queue and
handles at most 50 runs or 10 seconds per pass. On maintainer hardware a
re-match took about 0.12 s per run with 60 named people, so each roster change
reaches 300 recordings in about 6 minutes and 2,000 in about 40. A batch ingest
changes the roster often, so expect the sweep to keep running in the background
until the batch settles.

Each run records the roster fingerprint it was last matched against
(`pipeline_runs.matched_roster_fingerprint`), a digest of every counting
sample's speaker, source run and vector, the matching gates and a matcher
version. Renaming a speaker does not change it. A pass re-matches only the
current run of each recording (not one a re-run replaced, and not an archived
run), and skips runs that already match today's fingerprint, recordings in the
trash or purged, and the tutorial recording. A recording open in the editor is
re-matched too: the editor adopts the new labels at its next heartbeat and says
which voices changed. With `VOXINT_MULTI_USER=true`, runs under a live review
claim are skipped instead, checked again under the run lock, because a pass
cannot tell whose change it carries. A re-match holds the run's lock while it
works; a console write queued behind one waited about 0.15 s on a
four-speaker, 40-minute recording and about 0.45 s on one five times longer.

When the activity indicator is on (`CONSOLE_ACTIVITY_ENABLED=true`), each
label a pass grounds to a person, where it had no one before, writes one
`speaker_recognised` activity row ("Alice recognised in interview.wav"),
shown on Home and as a toast. A suggestion writes none. The row's key is a
digest of the run, label, speaker and roster fingerprint, so a repeated pass
writes no second row.

To run a pass now instead of waiting for the beat, for example after naming
voices in a batch:

```bash
docker compose exec api voxint speakers propagate --once
```

It runs the same pass in the foreground, with the same 50-run and 10-second
limits, and prints how many recordings it checked, re-matched, skipped or left
for the next pass. `--json` prints the counts as JSON. It exits 1 if any
recording failed. If the worker's own pass is running at that moment, it
prints "Another re-match pass is running; try again in a minute." and exits 1
without checking anything. With `VOXINT_MULTI_USER=true`, when every
recording still to check is open in someone's editor, it says how many and
exits 0.

A re-match re-derives unresolved and auto-enrolled labels, and a grounded label
whose speaker was archived. A ruled label keeps its rows, so the harness export
still reports what the machine showed when the operator ruled, and a grounded
label keeps its speaker. A label whose derived rows come out unchanged is not
rewritten. Revoking a label ruling (a clear or any undo), archiving or
restoring a speaker and removing a sample each append a row to
`speaker_roster_events`, whose row count is part of the fingerprint, so the
next pass re-derives what they reopened or deleted even when no counting
sample changed. Stamps never change a run's `updated_at`. A
re-match writes no ruling and no voice sample, so it cannot feed back into the
fingerprint. The fingerprint
is read again after the write, with the speakers locked; if the roster changed
meanwhile the run is rolled back and the pass ends. A lock conflict or deadlock
(each re-match waits at most 5 seconds for a lock), a lost connection or a
pool timeout is retried on the next pass. A recording trashed and restored
within one re-match is not detected; the run catches up at the next roster
change.
Any other failure is logged and the run is stamped `failed:<fingerprint>` with
the roster it was tried against, so it is retried after the next roster change
instead of on every pass. `voxint speakers reconcile` remains for a manual,
full re-derivation.

## Adjudication workflow

The review console is served by the API at `http://127.0.0.1:8080/` (or your
`API_PORT` override). Authentication is HTTP Basic (`VOXINT_USER`/`VOXINT_PASSWORD`)
in single-operator mode, or session-based login in multi-user mode (see
"Multi-user authentication" below). On a **fresh install** the onboarding gate redirects every
authenticated page to the first-run setup wizard (`/setup`) for an administrator, or to a
"Setup in progress" page for other roles, until setup is
finished, so the review flow below becomes reachable only after onboarding completes
(see [onboarding.md](onboarding.md)):

1. **Queue**: the Media library (`/media`) lists recordings; its **Needs review**
   filter (`/media?status=needs_review`, where the old `/review` queue URL now
   redirects) shows the ones awaiting a human ruling. Home, Media, Runs and
   Speakers share one rule for what counts
   (`voxint.adjudication.review_scope`): a run counts only when it is its media
   item's current run (newest completed, non-archived run by
   `(created_at, id)`) and the media is not trashed, purged or under
   `benchmark/`. A newer run still processing or failed supersedes nothing.
   Superseded runs show as **Older run** on `/runs` and are left out of the
   Needs attention tab, the `?review=needed` filter and every count; one with
   open labels is in neither `needed` nor `resolved` (it is not review work).
   The editor's default run uses the same rule. Speakers' review figures (the
   TO DO strip, and the unused-voice filter for the waiting sections) use it
   too. Verification, lifetime statistics and insights pick the current run
   the same way but keep trashed and benchmark media; only purged media drops
   out.
2. **Claim**: claiming a run gives you an exclusive slot for
   `REVIEW_CLAIM_TTL_SECONDS` (default 30 min); a closed tab self-releases
   when the TTL lapses, so the queue never dams. With several operators,
   closing the editor tab also releases the claim straight away. A single
   operator's claim is kept until the TTL lapses, so reloading the editor
   keeps editing, and reopening the run claims it again.
3. **Workbench**: the media editor (`/media/{media_id}/editor?run=…`;
   `/review/{run_id}` redirects there): per-label transcript previews and
   audio playback; record a **decision** per diarization label (confirm /
   correct / reject the machine proposal) or **enroll** a label's audio as a
   new speaker in the roster. Human rulings are an immutable ledger kept
   separate from machine proposals; adjudication precedence is defined in
   quality-gates.md.
4. **Release / export**: release the claim for the next reviewer, or export
   the speaker-attributed transcript (`/review/{run_id}/export.{txt,md,srt,vtt,
   json,rttm}`, or `voxint export`; see "Exporting transcripts" above).

## Multi-user authentication

By default Voxint uses a single shared credential (`VOXINT_USER` /
`VOXINT_PASSWORD`, HTTP Basic). Multi-user mode adds individual accounts with
password-based sessions and per-user attribution on adjudication decisions.

Until an administrator finishes setup, reviewers and viewers see a "Setup in
progress" page. They can reload the page after setup is done or sign out.

### Enabling multi-user mode

Set `VOXINT_MULTI_USER=true` in your `.env` (or environment) and restart.
The first user you create is automatically promoted to `admin`.

```bash
# Create the admin account (prompts for password interactively):
voxint user create alice --role admin

# Create a reviewer account:
voxint user create bob
```

When multi-user mode is on, the shared `VOXINT_USER`/`VOXINT_PASSWORD`
credential is ignored. Authentication switches from HTTP Basic to a login
form (`/login`) with opaque session cookies.

### User management CLI

All commands run under `voxint user`:

| Command | Description |
|---|---|
| `voxint user create <username> [--role admin\|reviewer\|viewer]` | Create a user. Prompts for password via `getpass` (never a CLI argument). Default role is `reviewer`. |
| `voxint user list` | List all accounts with role and status. |
| `voxint user set-role <username> <admin\|reviewer\|viewer>` | Change a user's role. Revokes all active sessions. |
| `voxint user set-password <username>` | Reset a user's password. Revokes all active sessions. |
| `voxint user delete <username>` | Soft-disable a user (sets `disabled_at`). Revokes all active sessions. The last admin cannot be deleted. |

Usernames are lowercase-only. The colon character (`:`) is reserved and
rejected. Passwords are hashed with Argon2id.

### Roles

| Role | Console access | Settings page | Plugin mutations |
|---|---|---|---|
| `admin` | Full | Yes | Yes |
| `reviewer` | Full | No (403) | No (403) |
| `viewer` | Read-only | No (403) | No (403) |

Admins and reviewers can claim runs, make decisions, enroll speakers, and
export transcripts. Viewers can browse transcripts, results, and exports, but
cannot submit media, adjudicate, correct, annotate, or change settings. This is
enforced at two layers: a server-side write guard (403 on any POST/PUT/PATCH/DELETE
from a viewer), and template-level gating that hides mutation controls (upload
buttons, claim forms, edit/delete/archive actions, inline editors) so viewers see
a clean read-only console without buttons that would fail on click. The editor
island also derives read-only state from the claim token, which viewers cannot
obtain. Migration 0057 adds the `viewer` value to the database role constraint.
The Settings page (`/settings`) and plugin mutation routes
(synthdetect settings toggle, manual scoring trigger) are restricted to
admins.

The CLI user-management commands (`voxint user create`, `set-role`, etc.) are
not role-gated: anyone with host shell and database access can run them.

### Sessions

Sessions are server-side, stored in the `auth_sessions` table. The session
cookie (`voxint_session`) is `HttpOnly`, `SameSite=Lax`, and `Secure` when
the request arrives over HTTPS (or behind a TLS-terminating proxy that sets
`X-Forwarded-Proto: https`).

### Self-service password change

Any authenticated user can change their own password at `/account/password`
(linked from the sidebar account menu). Changing the password signs out all
other sessions for that user and rotates the current session token. The route
returns 404 in single-operator mode (no user accounts to change).

This is separate from the admin CLI `voxint user set-password`, which resets
another user's password from the host shell.

Session lifetime is controlled by `VOXINT_SESSION_TTL_SECONDS` (default:
604800, one week). Expired sessions are cleaned up on login. Disabling a
user, changing their role, or resetting their password revokes all of that
user's active sessions immediately.

### Attribution

In multi-user mode, every adjudication decision (label rulings, segment
overrides, merges, enrollments) records the acting user's ID alongside the
operator string. The `operator` field continues to hold the username as a
display string; `user_id` is the durable FK to the `users` table. In
single-operator mode `user_id` is `NULL` and `operator` carries the
`VOXINT_USER` value, preserving backward compatibility.

### Reverting to single-operator mode

Set `VOXINT_MULTI_USER=false` (or remove the variable) and restart.
Authentication falls back to the shared credential. The `users` and
`auth_sessions` tables remain in the database but are not consulted.
Existing adjudication decisions retain their `user_id` attribution.

## HTTP endpoints

Every route but `/healthz` and `/login` sits behind authentication: HTTP Basic
in single-operator mode, or session cookies in multi-user mode (see "Multi-user
authentication" above). The core mutation forms (`POST /media/submit`,
`/media/fetch`, `/runs/{id}/requeue`, `POST /review/{id}/claim`, and the wizard/settings forms
with their own `CSRF_SETUP` / `CSRF_SETTINGS` tokens) additionally require a
CSRF token (see above), and the remaining review-workbench mutations are gated
by their per-run claim token.

| Route | Purpose |
|---|---|
| `GET /healthz` | Liveness (no DB access; schema readiness is the migrate gate's job) |
| `GET /metrics` | Prometheus text exposition (aggregate DB gauges plus `voxint_gpu_*` / `voxint_service_admission_*` hardware gauges; authenticated, scrape with `basic_auth` in single-operator mode; in multi-user mode the shared credential is inactive, so metrics scraping requires a session cookie or a reverse-proxy allowlist) |
| `GET /` | Home: needs-attention cards (continue review, voices without a name, failed runs), quick actions, windowed activity counts (`?window=hour|day|week|all`), recent activity |
| `GET /dashboard` | Permanent 303 redirect to `/` (the dashboard folded into Home) |
| `GET /resources` | Permanent 303 redirect to `/settings/status` (the hardware view folded into Settings) |
| `GET /runs` | Canonical lifecycle browser: `view=needs_attention\|active\|failed\|all` tabs, collapsible filters, and a pipeline health summary |
| `GET /jobs`, `GET /jobs/{run_id}` | Compatibility routes; 303 redirects to `/runs` or `/runs/{run_id}` |
| `GET /runs/{run_id}` | Run detail; the per-stage attempt ledger is in the collapsed Technical details section |
| `GET /runs/{run_id}/transcript?read=1&text=raw\|enhanced` | Read-mode transcript (HTML); add `&timestamps=false` for the prose view, `&fillers=drop` or `&repeats=drop` to leave those words out. Without `read=1` it redirects (302) into the run's media editor |
| `POST /runs/{run_id}/requeue` | Exact-revision (CAS) requeue of a FAILED run |
| `POST /runs/bulk-retry` | Bulk retry for a grouped failure on the Failed tab; each item carries its expected revision |
| `GET /review` | 303 redirect to `/media` |
| `POST /review/{run_id}/claim` · `/release` | Claim / release an exclusive review slot |
| `GET /review/{run_id}` | 302 redirect into the run's media editor (`/media/{media_id}/editor?run=…`) |
| `POST /review/{run_id}/labels/{label}/decision` | Record a human ruling for a label |
| `POST /review/{run_id}/labels/{label}/enroll` | Enroll a label's audio as a roster speaker |
| `GET /review/{run_id}/export.{txt,md,srt,vtt,json}?text=corrected\|raw\|enhanced` | Speaker-attributed transcript export (plain text, Markdown, SubRip, WebVTT, JSON); `txt`/`md` accept `&timestamps=false` for the reading copy; `md` accepts `&style=turns\|blocks`; `txt` accepts `&style=turns\|reading\|clock` |
| `GET /review/{run_id}/export.rttm` | Diarization RTTM (raw labels, run-UUID file id) |
| `GET /review/{run_id}/annotations/evidence-pack` | Printable evidence pack for the run's highlights and provenance; repeated `tag=` parameters filter it |
| `GET /review/{run_id}/annotations/{annotation_id}/export.zip` | One highlight's Markdown quote, JSON provenance manifest, and extracted clip in a ZIP |
| `GET /review/{run_id}/annotations/export.zip` | ZIP for all highlights matching repeated `tag=` filters |
| `GET /media?q={search}&status=needs_review\|failed\|reviewed` | Media library search and status filter; omit `status` for All |
| `GET /media/{id}/editor` | Media detail page: run selection (latest completed by default, `?run=` override), transcript claim-token verification (stale/absent = read-only), transcript with speaker palette and verified-progress counter, run chooser, media metadata rail (#156), source metadata, operator notes, speaker timeline, enrichment generation controls, and translation forms (#567) |
| `GET /media/{run_id}` | Gated media serving (Range-aware) for the workbench player |
| `GET /login` · `POST /login` · `POST /logout` | Multi-user session auth (login form, session create, session destroy); returns 404 when `VOXINT_MULTI_USER` is false |
| `GET /setup` · `POST /setup/{media,scan,vocabulary,llm,finish}` | First-run setup wizard; held by the onboarding gate until finished (own `CSRF_SETUP` token) |
| `GET /settings` | Settings hub, General tab: appearance, features, benchmark, re-run the wizard, start/replay/complete the tutorial. Old fragment links (`#llm`, `#folders`, etc.) are redirected client-side to the owning tab page |
| `GET /settings/media` | Settings Media tab: media folders, automatic pick-up (watch-folder), sources and research |
| `GET /settings/ai` | Settings AI tab: LLM enhancement, translation, corrections, glossary, semantic search |
| `GET /settings/status` | Status and health: install kind, live component health (Postgres / Redis / model services), and the live hardware snapshot (absorbs the old `/resources`; answers an `HX-Request` poll with just the hardware fragment, 15s auto-refresh) |
| `GET /settings/{hardware,database,plugins}`, `GET /settings/plugins/{id}` | Read-only settings sub-pages: effective hardware config, database size/retention, and the plugin registry |
| `GET /settings/users` | Users tab (multi-user mode only; returns 404 when `VOXINT_MULTI_USER` is false) |
| `GET /activity/events` | Activity bootstrap (JSON): the latest snapshot of run-completion and speaker-identification events plus the live-jobs badge count. Called once on page load to seed the client state before the SSE stream opens. Dark-shipped behind `CONSOLE_ACTIVITY_ENABLED` (answers 404 until on) |
| `GET /activity/stream?since={id}` | Activity live delivery (SSE, `text/event-stream`): streams `init`, `reset`, `activity`, and `badge` events as they occur. Supports `Last-Event-ID` reconnect. Keepalive comments every 15 s. The `since` cursor is the last event id from the bootstrap or a previous stream (#499) |
| `POST /settings/tutorial/{complete,replay}` | Complete / non-destructively replay the guided tutorial (own `CSRF_SETTINGS` token) |
| `POST /settings/corrections` | Replace the operator's console-authored correction rules (#84; whole list validated through the pack #80 gate, own `CSRF_SETTINGS` token; a pack collision returns a plain-language 422) |
| `GET /synthdetect/report/{run_id}` | Per-run synthdetect report: all scored turns with calibrated risk and raw logits |
| `POST /synthdetect/score/{run_id}` | Trigger manual synthdetect scoring for a completed run (admin-only in multi-user mode; own `CSRF_PLUGIN` token) |
| `POST /synthdetect/settings` | Toggle synthdetect enabled/autogenerate flags in `AppSettings` (admin-only in multi-user mode; own `CSRF_SETTINGS` token) |

## Media retention / garbage collection (issue #15; off by default)

Storage grows with every run: the pipeline writes a normalized 16 kHz WAV
intermediate (`artifacts/{run_id}/normalized.wav`) that transcription and
diarization read, and nothing reclaims it. When enabled, a beat-scheduled GC
sweep reclaims that intermediate for **old terminal runs**: it unlinks the WAV
and stamps the `audio_artifacts` row (`reclaimed_at`, `reclaimed_bytes`) as an
audit record; the row itself is never deleted.

**What is reclaimed:** the normalized-audio intermediate of runs that are
`completed` or `cancelled` and untouched for `MEDIA_RETENTION_SECONDS`, plus any
extracted audio clips (issue #88) aged past the same horizon. A clip is aged by
its **own** `created_at`, not the run's, so a clip freshly extracted on an old
terminal run is not immediately reclaimed; its row survives reclamation and the
clip serve route then answers `410 Gone`.

**What is always kept:** the **source media** (so a reclaimed run stays
re-processable; re-submit it to regenerate the intermediate and downstream
results), the transcript, diarization turns, speaker assignments, and the
immutable adjudication decision ledger. Runs mid-pipeline, `failed`/requeue-able
runs, the guided-tutorial run, and any file that is also registered as a run's
source are all excluded.

**It is off by default**: no bytes are reclaimed until you opt in. In the
console, a run whose intermediate was reclaimed shows a "Media reclaimed on
`<date>`" notice instead of the audio link, and `GET /media/{run_id}` returns
`410 Gone`.

```dotenv
# .env: enable and tune (defaults shown)
MEDIA_RETENTION_ENABLED=true      # off unless set
MEDIA_RETENTION_SECONDS=2592000   # 30 d; floor 3600 (1 h)
GC_SWEEP_SECONDS=3600             # how often the sweep runs
GC_BATCH_LIMIT=500                # rows per sweep, oldest-first
```

A backlog drains at `GC_BATCH_LIMIT` rows per `GC_SWEEP_SECONDS` (the sweep
processes one bounded, oldest-first batch per run and is safe to run
concurrently; rows are claimed with `FOR UPDATE ... SKIP LOCKED`). To reclaim a
large accumulated backlog faster, raise `GC_BATCH_LIMIT` or lower
`GC_SWEEP_SECONDS` until it catches up.

To reclaim a single run's derived audio **immediately** (rather than waiting for
the sweep), use the manual **Delete working audio files** action on the run
detail page (`POST /runs/{id}/media/delete`, issue #5, above). The manual action
deletes the rows and files outright; the scheduled sweep keeps the row and
stamps `reclaimed_at` as an audit record. Archived runs remain eligible for the
sweep: archiving only hides a run from the console, it does not exempt its
intermediate from reclamation.

## Run notifications / webhooks (issue #12; off by default)

Voxint can POST a **signed webhook** to an endpoint you control when a run
reaches a **notifiable transition** (`completed` or `failed`). It is opt-in and
off by default; nothing is emitted or delivered until you enable it, and
enabling later never back-fills runs that finished while it was off.

**How it is delivered (at-least-once).** The notification is recorded as an
outbox row **in the same database transaction as the run's state change**, so
delivery intent is atomic with the transition: a run never "completes" without
its notification queued, and a rolled-back transition takes its notification with
it. A beat-scheduled sweep then delivers each row **outside any transaction**, so
a slow or down receiver never blocks the pipeline. Because delivery is retried
until it succeeds, your receiver **can see the same delivery more than once**, so
**deduplicate on the `delivery_id`** in the body (equivalently the
`X-Voxint-Delivery` header). A `failed` notification whose run is requeued before
delivery is *suppressed* (you are not paged about a failure the system already
recovered from); the short `NOTIFY_FAILED_INITIAL_DELAY_SECONDS` hold gives that
requeue time to settle.

**Egress posture.** The endpoint must be a public http/https URL (a
private/loopback/link-local target is refused, same as URL ingestion). Every
attempt re-resolves the host and connects to the vetted address (closing DNS
rebinding), redirects are **not** followed, and an ambient `HTTP(S)_PROXY` is
ignored. No URL, secret, or payload is ever written to a log or a stored error.

```dotenv
# .env: enable and tune (defaults shown)
NOTIFY_ENABLED=true
NOTIFY_WEBHOOK_URL=https://your-host.example.com/voxint-hook
NOTIFY_WEBHOOK_SECRET=<a random string, >= 16 chars>   # keep secret
NOTIFY_SWEEP_SECONDS=30            # how often delivery runs
NOTIFY_MAX_ATTEMPTS=8             # then the row is marked "dead"
NOTIFY_RETENTION_SECONDS=604800   # purge delivered/suppressed rows after 7 d
```

**The request.** A `POST` with a compact JSON body and these headers:

| Header | Meaning |
| --- | --- |
| `X-Voxint-Delivery` | The `delivery_id`, your idempotency key. |
| `X-Voxint-Timestamp` | Unix seconds when the POST was signed. |
| `X-Voxint-Signature` | `sha256=<hex>`, HMAC-SHA256 of `timestamp + "." + body`. |

The body is `{"schema_version", "event", "run_id", "transition_revision",
"occurred_at", "delivery_id"}`. It deliberately **omits the run's error text**
(it can carry sensitive detail); look up the run by `run_id` for detail.

**Verifying a delivery (receiver side).** Recompute the signature over the
**raw request bytes** (parse-and-re-serialize would change them and the check
would fail), compare in constant time, and reject a stale timestamp:

```python
import hashlib, hmac, time

def verify(raw_body: bytes, headers: dict[str, str], secret: str, *, skew: int = 300) -> bool:
    ts = headers["X-Voxint-Timestamp"]
    if abs(time.time() - int(ts)) > skew:      # replay window
        return False
    want = hmac.new(secret.encode(), f"{ts}.".encode() + raw_body, hashlib.sha256).hexdigest()
    got = headers["X-Voxint-Signature"].removeprefix("sha256=")
    return hmac.compare_digest(want, got)      # then dedupe on X-Voxint-Delivery
```

Return any `2xx` to acknowledge; anything else (or a timeout) is retried with
capped exponential backoff until `NOTIFY_MAX_ATTEMPTS`, after which the row is
left `dead` for inspection (never auto-deleted). The sweep is safe to run
concurrently and purges old `delivered`/`suppressed` rows after
`NOTIFY_RETENTION_SECONDS` to bound table growth.

## Back up and restore

`voxint backup` saves everything Voxint keeps in its database to one file.
`voxint restore` puts it back, on the same computer or a new one. Voxint keeps
running while you back up. To restore, you stop it first.

### What a backup holds

| In the backup | Not in the backup |
| --- | --- |
| Transcripts, your edits, word marks and adjudication decisions | Your recordings and the other files in your media folder (`MEDIA_ROOT`) |
| Speaker names and the whole voice library (embeddings, profiles, name history) | Files Voxint makes from recordings under `artifacts/`, including voice sample clips |
| Projects, annotations, saved quotes and settings, including any API keys saved in Settings | Your `.env` file, which holds this install's passwords and ports |
| User accounts and API key hashes | yt-dlp cookie files and domain packs |
| Runs that were queued or running when the backup was made | The Redis job queue and the model files |

The file is a plain `.tar` named `voxint-backup-YYYY-MM-DD-HHMMSS-utc.tar`,
holding `database.dump` (a `pg_dump` custom-format archive) and `manifest.json`
(the Voxint version, the database revision, a checksum and row counts). The
time in the name is UTC, and so is every time restore prints, so a backup made
in the evening in North America carries the next day's date. It is saved in
the `backups` folder inside your media folder with mode `0600`, readable only by
the account that made it, because it holds your stored API keys. The `backups`
folder itself is private too (mode `0700`). Keep a copy
on another drive or computer: a backup on the same disk is lost if that disk
fails.

### Make a backup

Open a terminal in your Voxint folder and run the command for your install:

| Install | Command |
| --- | --- |
| Docker | `docker compose exec api voxint backup` |
| Native macOS | `scripts/native/voxint-native.sh backup` |
| From source | `uv run voxint backup` |

`--output DIR` saves somewhere else. Inside the Docker container the media
folder is `/data/media`, so the command prints a path such as
`/data/media/backups/voxint-backup-2026-12-27-041739-utc.tar`. On your computer that
file is in the `backups` folder inside your media folder.

On Docker the file and the `backups` folder belong to the container's `voxint`
user. If your own account cannot list the folder, use `sudo ls media/backups` to
see the names. If it cannot copy the file, copy it with `sudo` and take ownership
of the copy:

```bash
sudo cp media/backups/voxint-backup-2026-12-27-041739-utc.tar ~/ && sudo chown "$USER" ~/voxint-backup-2026-12-27-041739-utc.tar
```

A backup reads one consistent snapshot of the database, so a transcription
running at the same time does not split the file between two moments. A backup
refuses to start, and changes nothing, when the folder lacks room for about the
database's size plus 10%, or when the client tools are older than the database
server. A backup holds Voxint's own tables. If someone added other schemas or
Postgres extensions to the database, the backup leaves them out and says so.

### Restore a backup

Restoring replaces what this Voxint holds. Stop Voxint first, then restore,
then start it again:

**Docker** (the backup must be inside your media folder, which the container
sees as `/data/media`; restore says so if you give it a path outside it):

```bash
docker compose stop
docker compose start postgres redis
docker compose run --rm --no-deps api voxint restore /data/media/backups/voxint-backup-2026-12-27-041739-utc.tar
docker compose up -d
```

**Native macOS:**

```bash
scripts/native/voxint-native.sh down
scripts/native/voxint-native.sh restore ~/voxint-backup-2026-12-27-041739-utc.tar
scripts/native/voxint-native.sh up
```

**From source:** stop the api, worker and beat, run
`uv run voxint restore <file>.tar`, then start them again.

A Voxint that holds no recordings, voices or accounts of its own (a fresh
install, with or without the tutorial) is replaced without asking. If it
already holds data, restore refuses and says what it found:

```text
This Voxint already holds 2 recordings, 2 voices and 1 user account. Restoring replaces all of it. To go ahead, run the same command with --replace.
```

With `--replace`, restore first saves the data it is about to replace as
`backups/pre-restore-<stamp>.tar`, using the same format. Keep that file until
you are sure the restore is right. Nothing deletes it for you, and you restore
it like any other backup.

### Only restore files you made or trust

A backup file is a list of database commands, and restore runs them as the
database's owner. A file someone has altered on purpose can run any database
command, including programs on the computer that runs the database server.
Nothing restore checks can make such a file safe. So restore only backups you
made yourself, or got from someone you trust, and keep them where others
cannot change them.

What restore does check: that the file is complete and not damaged since it
was written (the checksum), and that it holds none of the things Voxint's own
backups never contain. That second check catches mistakes, such as a file from
another program, and obvious tampering. It is not a security boundary: anyone
who changes the file can also update its checksum, so the checksum does not
show who wrote it.

### What restore checks before it changes anything

Every check runs first. If one fails, the command exits with code 2 and
nothing has changed:

- the file is a Voxint backup, its format is one this version reads, and the
  database part matches its checksum (a damaged or cut-short copy is refused);
- the backup's database revision is one this version knows (a backup from a
  newer Voxint asks you to update first; an older one is updated after the
  restore);
- the backup's table of contents lists no Postgres large objects, no
  extensions, and nothing outside Voxint's own tables;
- the backup's database commands include none of the kinds Voxint's own
  backups never contain, such as their own `COMMIT` or `ROLLBACK`, `psql`
  commands, a `DO` block, or a `COPY` that reads or writes files or programs;
- the Postgres client tools are at least the database server's version, and
  `pg_restore` and `psql` are at least 17.6 (or 16.10, 15.14 and so on for older
  versions), which refuse `psql` commands in a backup file;
- this database is empty, or you passed `--replace`;
- no other program is connected to the database. Restore names what it finds:
  Voxint itself, or another program such as `psql`;
- no Voxint worker is running (restore asks through Redis, three times, and
  checks again just before it starts replacing data);
- the job queue (Redis) is reachable;
- the backups folder has room for the database part plus, with `--replace`,
  the safety backup.

These checks find a Voxint worker and any program holding a database
connection. An idle Voxint web server or scheduler holds neither, so they cannot
be seen: stop all of Voxint before you restore, as the commands above do.

The restore then runs as one database transaction. It clears the current
tables, loads the backup, and checks the loaded row counts against the
backup's manifest before it commits. If anything fails before the commit,
including a full disk or Ctrl-C, the transaction is rolled back and your data is
as it was. Ctrl-C works until the database has run the whole backup. From then
on, while restore checks the result and saves it, Ctrl-C waits until the save
has an answer, and restore prints "Finishing the restore, please wait". If the
connection is lost at that moment, restore asks the database how the
transaction ended and reports that. If the database cannot answer, restore says
it cannot tell, and tells you to run the same restore again with `--replace`
once the database is back (see below). Because the old and new copies exist
together until the end, the database's disk needs room for both. After the commit, restore applies this version's
database updates (`alembic upgrade head`) and reports recordings and voice
samples whose files are not in your media folder yet.

| Exit code | Meaning |
| --- | --- |
| `0` | Done. |
| `1` | Started and stopped. The message says which state the data is in. |
| `2` | Refused before any change. |
| `130` | Stopped with Ctrl-C or a stop signal. The message says which state the data is in. |

**If the database updates fail after a restore.** The restore itself is
complete, at the backup's own revision, but this version cannot use it yet.
Restore says so, and exits 1. Do not start Voxint. Fix the cause it reports and
run the updates again: `docker compose run --rm migrate` on Docker,
`scripts/native/voxint-native.sh up` on macOS (it applies the updates first and
starts nothing if they fail), or `uv run alembic upgrade head` from source.
Restore never puts the safety backup back on its own.

**If the database server stops during a restore** (for example, its disk is
full), restore says so. If it stopped before the commit, start the server again:
the transaction never committed, so your data is as it was before the restore.
If restore cannot reach the database afterwards to confirm how it ended, it
says it cannot tell, even when it had not sent the save yet. Do not start Voxint then. Once the
database is running again, run the same restore command again with `--replace`:
it replaces the data from the same file, whichever way the first try ended. The
safety backup still holds the data from before.

**If the file check after a restore fails.** The restore and the database
updates are finished at that point. Restore prints a note that it could not
check which recording files are in your media folder, and exits 0.

**Queued jobs.** Runs that were queued or running when the backup was made come
back queued, and Voxint starts them again when it starts. Jobs that were
waiting in the replaced database's queue are cleared once the restore is saved,
never before, so a restore that stops part way leaves them in place. If Redis
cannot be cleared then, restore prints a note: those old jobs stop at once when
Voxint starts, which does no harm.

### Moving to a new computer

1. On the old computer, make a backup and copy it, together with your media
   folder, to the new computer.
2. Install Voxint on the new computer and finish the install. You do not need
   to finish the setup wizard.
3. Put the media folder where the new install expects it (`MEDIA_ROOT`), with
   the backup inside its `backups` folder.
4. Stop Voxint, restore, and start it again, as above.

Recordings are stored relative to the media folder, so they line up again once
the folder is in place. Your `.env` file is not moved: the new install has its
own passwords and ports.

**Text sorting after a move.** The database records how text sorts on the
system that created it. Restoring rebuilds every index on the new system, so a
backup and restore is also the safe way to move a database between Postgres
images built on different Debian releases (12 and 13, for example). If the sort
setting or the version of the system's sorting rules differs (Debian 12 and 13
use the same setting at different versions), restore prints a note: lists may
sort a little differently, and nothing is lost.

### The Postgres client tools

`voxint backup` and `voxint restore` run `pg_dump`, `pg_restore` and `psql`.
The Docker image ships the Postgres 17 client, matching the `postgres` service.
Restore needs `pg_restore` and `psql` 17.6 or newer.
The native launcher puts Homebrew's `postgresql@17` first on `PATH`. From
source, install the client for your database's major version (on Debian or
Ubuntu, `postgresql-client-17`). Redis holds only the job queue: losing it is
recoverable, since the recovery sweep re-enqueues interrupted runs and
`voxint requeue` covers failed ones.
