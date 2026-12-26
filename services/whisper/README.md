# Voxint whisper service

faster-whisper ASR with hallucination soft-tagging. Contract:
[docs/gpu-contracts.md](../../docs/gpu-contracts.md) (`POST /v1/transcribe`,
`GET /healthz`, port **8022**).

## Model policy

Default **large-v2** at int8, baked into the image at build time. large-v3 and
large-v3-turbo trade quiet-audio accuracy for speed and produce repetition
hallucinations on real-world recordings. The repetition detector soft-tags those
(`suspect: true`) rather than dropping text, but large-v2 produces far fewer of
them to begin with. `WHISPER_MODEL` overrides the pin at your own risk (a
non-baked model downloads at startup and needs network plus a writable cache).

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `MEDIA_ROOT` | `/data/media` | Shared media volume (mount read-only) |
| `WHISPER_MODEL` | `large-v2` | faster-whisper model id (policy pin) |
| `WHISPER_DOWNLOAD_ROOT` | `/app/.cache/whisper` | Model cache; the image bakes large-v2 here so startup needs no network |
| `DEVICE` | `cuda` | `cuda` or `cpu` |
| `COMPUTE_TYPE` | `int8` | CTranslate2 compute type |
| `BATCH_SIZE` | `16` | BatchedInferencePipeline batch size |
| `MAX_PENDING_REQUESTS` | `8` | Admission bound; beyond it → retryable 503 |
| `WHISPER_REPETITION_TAG` | `on` | Hallucination soft-tagging (off/0/false to disable) |
| `PORT` | `8022` | Listen port |

## Image matrix

**CUDA** (`Dockerfile`): Python 3.10 · CUDA 12.8.1 runtime (sm_86 through
sm_120) · CTranslate2 4.9.3 (pinned), which loads `libcublas.so.12` from the base image ·
torch-free · faster-whisper 1.2.1 · numpy 1.24.3. VRAM: ~1.5 GB (large-v2
int8) + batch overhead.

**CPU** (`Dockerfile.cpu`, `-cpu` tag): Python 3.11 · multi-arch
(amd64 + arm64) · torch-free · same faster-whisper pin.

**ROCm** (`Dockerfile.rocm`, `-rocm` tag): Python 3.12 · amd64 only ·
CTranslate2 4.8.1 **ROCm build** (GitHub release wheel, sha256-pinned, not on
PyPI) on ubuntu:24.04 with the minimal ROCm 7.0.2 runtime-library set ·
torch-free (the 1.2.x VAD is onnxruntime-based) · numpy 1.26.4 (cp312). Same
engine, same code path. `DEVICE` stays `cuda` (CT2's ROCm build uses the
CUDA-alias API) and `/healthz` reports `device: "rocm"`. Run via
`compose.rocm.yaml` (device passthrough + host render gid).

Replace `X.Y.Z` with a release version (the `VOXINT_IMAGE_TAG` default in
`compose.yaml` is the current one):

```bash
docker pull ghcr.io/bengizmo/voxint-whisper:X.Y.Z   # prebuilt release image
docker build -t voxint-whisper services/whisper     # ...or build from source
docker run --rm --gpus all -p 127.0.0.1:8022:8022 \
  -v /path/to/media:/data/media:ro voxint-whisper
curl -s localhost:8022/healthz
```
