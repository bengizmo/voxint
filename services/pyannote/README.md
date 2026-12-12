# Voxint pyannote service

Speaker diarization. Contract:
[docs/gpu-contracts.md](../../docs/gpu-contracts.md) (`POST /v1/diarize`,
`GET /healthz`, port **8024**).

## Model policy

**pyannote/speaker-diarization-3.1** on **pyannote.audio 3.1.1**. This is a
deliberate pin, not a lag: the 4.x pipeline (community-1) silently rejects the
`clustering.threshold` / `min_cluster_size` hyperparameters this service tunes.

Weights are vendored into the image (~33 MB, sha256-pinned from the
[`pyannote-models-v1`](https://github.com/bengizmo/voxint/releases/tag/pyannote-models-v1)
asset release; see [`models/provenance.json`](models/provenance.json)) and
loaded by default from `/app/vendored/config.yaml`. No Hugging Face account or
token is involved. To build from source, first place the two checkpoints at
`models/*.bin` (download the release assets, or fetch from the upstream HF repos
at the pinned revisions); the build fails on a sha256 mismatch.

The online Hugging Face path still exists as an override: set
`DIARIZER_MODEL_NAME` to an HF repo id (plus `HF_TOKEN` if it's gated). Those
weights download to `/app/models` on first startup, so mount a volume there to
persist them.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `MEDIA_ROOT` | `/data/media` | Shared media volume (mount read-only) |
| `DIARIZER_MODEL_NAME` | vendored config (falls back to `pyannote/speaker-diarization-3.1`) | Local config path or HF pipeline id |
| `VOXINT_VENDORED_PIPELINE` | `/app/vendored/config.yaml` | Where the baked default pipeline lives |
| `HF_TOKEN` | (none) | Optional; only for a gated `DIARIZER_MODEL_NAME` override |
| `PYANNOTE_CLUSTERING_THRESHOLD` | `0.55` | Below the ~0.70 default, which under-clusters quiet audio to 0 speakers |
| `PYANNOTE_CLUSTERING_MIN_SIZE` | `10` | Min cluster size |
| `PYANNOTE_MIN_DURATION_OFF` | `0.6` | Same-speaker gaps shorter than this merge in post-processing |
| `PYANNOTE_SEGMENTATION_BATCH_SIZE` | `8` | Verified good for 12 GB-class GPUs |
| `PYANNOTE_EMBEDDING_BATCH_SIZE` | `6` | Keep it at 7 or below on NVIDIA. With torch 2.8 and cuDNN 9.10, an embedding batch of 8 to 10 (including the last, partial batch) makes cuDNN pick a convolution engine that takes about 9 GB of workspace when the card has that much free, and that convolution then runs far slower. Each request returns its cached GPU memory afterwards |
| `PYANNOTE_SEGMENTATION_STEP` | `0.5` | Larger than the 0.1 default → sustained GPU load |
| `MAX_PENDING_REQUESTS` | `8` | Admission bound; beyond it → retryable 503 |
| `PORT` | `8024` | Listen port |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` | `1` in the images and the metal launcher | Required on torch 2.6+: the pyannote 3.1 checkpoints do not load in torch's `weights_only` mode. The vendored files are sha256-checked at build and setup |

The clustering, step, and merge knobs (`PYANNOTE_CLUSTERING_THRESHOLD`,
`PYANNOTE_CLUSTERING_MIN_SIZE`, `PYANNOTE_SEGMENTATION_STEP`,
`PYANNOTE_MIN_DURATION_OFF`) feed the `diarization_config_hash` on `/healthz`
(#129), the effective-config identity the console checks against the validated
default. Changing one on the vendored/validated pipeline makes the console read
the diarizer as a config mismatch. Batch sizes are excluded from that hash: they
are throughput-only and expected to vary per GPU. For the vendored pipeline the
clustering overrides are applied fail-closed: if the loaded pipeline rejects the
tuned `{threshold, min_cluster_size}`, the service refuses to start rather than
silently running a different clustering config under the validated identity. See
[docs/gpu-contracts.md](../../docs/gpu-contracts.md) for the normative recipe.

## Image matrix

CUDA image: Python 3.10 · CUDA 12.8.1 runtime · torch/torchaudio 2.8.0+cu128.
CPU image (amd64 + arm64): Python 3.11 · torch/torchaudio 2.8.0 CPU wheels.
Both: pyannote.audio 3.1.1 · huggingface_hub 0.23.4 (pinned, since 0.26+ removes
the `use_auth_token=` kwarg pyannote 3.1.1 uses). torch stays below 2.9 because
torchaudio 2.9 removed `set_audio_backend()`, which pyannote 3.1.1 calls. VRAM:
~1-2 GB loaded.

torch 2.6 and later refuse to load the pyannote 3.1 checkpoints by default. The
images and the native macOS launcher set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`;
set it yourself if you start the service another way (for example `uvicorn`
from a venv). Without it the service exits at startup with an error naming the
setting.

Replace `X.Y.Z` with a release version (the `VOXINT_IMAGE_TAG` default in
`compose.yaml` is the current one):

```bash
docker pull ghcr.io/bengizmo/voxint-pyannote:X.Y.Z   # prebuilt release image
docker build -t voxint-pyannote services/pyannote   # ...or build from source
docker run --rm --gpus all -p 127.0.0.1:8024:8024 \
  -v /path/to/media:/data/media:ro voxint-pyannote
curl -s localhost:8024/healthz
```
