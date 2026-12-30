"""Pyannote diarization core.

Model policy: **pyannote/speaker-diarization-3.1** on pyannote.audio **3.1.1**.
The 4.x line (community-1) silently rejects the classic ``clustering.threshold``
/ ``min_cluster_size`` hyperparameters this service tunes, so the 3.1 stack is
a deliberate pin, not a lag.

Weights: the image bakes the vendored pipeline (config + sha256-verified
checkpoints from the ``pyannote-models-v1`` asset release, see
``services/pyannote/models/provenance.json``) at ``VOXINT_VENDORED_PIPELINE``
and loads it by default — no Hugging Face account or token involved. Setting
``DIARIZER_MODEL_NAME`` to an HF repo id restores the online path, where
``HF_TOKEN`` is required for gated repos.
"""

import hashlib
import json
import logging
import os
import pickle
import re
import threading
import time
from typing import Any

from app.postprocess import process_turns

logger = logging.getLogger(__name__)


class DecodeError(ValueError):
    """Input audio could not be decoded (HTTP 400 invalid_media)."""


def _sha256_file(path: str) -> str:
    """Streaming sha256 of a regular file, following symlinks. Raises if the
    resolved target is not a regular file (a broken bake must fail loudly)."""
    resolved = os.path.realpath(path)
    if not os.path.isfile(resolved):
        raise RuntimeError(f"checkpoint file is missing or not a regular file: {path}")
    digest = hashlib.sha256()
    with open(resolved, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_checkpoint_fingerprint(config_path: str) -> str:
    """The vendored-checkpoint weight fingerprint (#125), from a *local* pipeline
    config. A digest over the two actually-loaded ``.bin`` files — segmentation
    and embedding — referenced by the config's ``pipeline.params``. The config
    itself is deliberately excluded: its checkpoint paths are repointed per
    install flavor (the metal launcher rewrites the path prefix), so hashing it
    would not be deployment-invariant, while the ``.bin`` bytes are identical
    across flavors. See ``docs/gpu-contracts.md`` for the canonical algorithm.
    """
    import yaml

    with open(config_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    params = (cfg.get("pipeline") or {}).get("params") or {}
    segmentation = params.get("segmentation")
    embedding = params.get("embedding")
    if not isinstance(segmentation, str) or not isinstance(embedding, str):
        raise RuntimeError(
            f"pipeline config {config_path} does not reference segmentation and "
            "embedding checkpoint files"
        )
    # Resolve relative checkpoint paths against the config file's directory, the
    # way pyannote's local loader does, so the fingerprint hashes the exact files
    # pyannote loaded rather than a path resolved against the process CWD. The
    # vendored configs use absolute paths today (the metal launcher rewrites the
    # prefix but keeps them absolute), so this is defensive: it keeps a relative
    # custom config honest instead of hashing the wrong file or failing on CWD.
    base = os.path.dirname(os.path.realpath(config_path))
    seg_path = segmentation if os.path.isabs(segmentation) else os.path.join(base, segmentation)
    emb_path = embedding if os.path.isabs(embedding) else os.path.join(base, embedding)
    seg_sha = _sha256_file(seg_path)
    emb_sha = _sha256_file(emb_path)
    return hashlib.sha256(
        f"segmentation:{seg_sha}\nembedding:{emb_sha}\n".encode()
    ).hexdigest()


# Bump when the config-hash *recipe* changes (a field added/removed or the
# canonicalisation altered), so an old and a new hash never silently compare
# equal and the pinned reference is re-derived deliberately. It is part of the
# hashed payload, so any change flips the digest.
DIARIZATION_CONFIG_HASH_VERSION = 1


def _require_finite(value: float, env_name: str) -> float:
    """Reject a non-finite hyperparameter at boot (#129 fail-closed).

    ``float("nan")`` / ``float("inf")`` parse cleanly and ``json.dumps`` reprs them
    to a *stable* digest, so a malformed value would hash to a deterministic hash
    of nonsense and run broken clustering while the panel shows only an amber
    config mismatch. Fail the boot loudly instead, matching the fail-closed intent
    of the clustering-override guard."""
    import math

    if not math.isfinite(value):
        raise RuntimeError(f"{env_name} must be a finite number; got {value!r}")
    return value


def _tunable(name: str, default: str) -> str:
    """A clustering tunable from the environment; blank means the default.
    Compose forwards each one from ``.env`` as ``${NAME:-}``, so an operator
    who leaves it unset passes an empty string."""
    return os.getenv(name, "").strip() or default


# pyannote 3.1.1's SpeakerDiarization default, which the vendored config keeps:
# the sliding window moves by a tenth of its length. Recorded in the config hash.
SEGMENTATION_STEP = 0.1


def compute_diarization_config_hash(
    *,
    pipeline_class: str,
    clustering: str,
    clustering_method: str,
    clustering_threshold: float,
    clustering_min_cluster_size: int,
    segmentation_step: float,
    min_duration_off: float,
    embedding_exclude_overlap: bool,
    engine_version: str,
) -> str:
    """The effective-clustering-config identity (#129): a digest over the
    *numerics-affecting* configuration the pipeline actually runs with, so a
    deployment reporting the validated pipeline *name* + *weights* can also be
    checked against the validated *config*. This is the pipeline identity that
    ``compute_checkpoint_fingerprint`` (the weight identity) deliberately is not.

    Orthogonal to the checkpoint fingerprint by design: a weights swap flips that
    axis, a clustering-config drift flips this one, and each gets a distinct
    operator remedy. The checkpoint fingerprint is therefore *not* folded in here.

    Deliberately excluded: batch sizes (throughput-only, not numerics; the
    hardware-aware profiles legitimately vary them per GPU, so hashing them would
    false-flag a tuned deployment) and the device (its own /healthz field). See
    ``docs/gpu-contracts.md`` for the canonical recipe.
    """
    payload = {
        "hash_version": DIARIZATION_CONFIG_HASH_VERSION,
        "pipeline_class": pipeline_class,
        "clustering": clustering,
        "clustering_method": clustering_method,
        "clustering_threshold": clustering_threshold,
        "clustering_min_cluster_size": clustering_min_cluster_size,
        "segmentation_step": segmentation_step,
        "min_duration_off": min_duration_off,
        "embedding_exclude_overlap": embedding_exclude_overlap,
        "engine_version": engine_version,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def read_pipeline_static_config(config_path: str) -> dict[str, Any]:
    """Read the static (structural) pipeline bits a local config declares, for the
    #129 config-hash: pipeline class, clustering algorithm + method, and the
    embedding-overlap discriminator. The runtime *tunables* (threshold, min-size,
    step, merge gap) are not read here — they come from the env-driven ``self.*``
    effective values, since the runtime overrides the config's baked defaults.

    Raises if a required key is absent so a malformed config fails the boot loudly
    rather than hashing a half-defined identity.
    """
    import yaml

    with open(config_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    pipeline = cfg.get("pipeline") or {}
    pipeline_params = pipeline.get("params") or {}
    method = ((cfg.get("params") or {}).get("clustering") or {}).get("method")
    fields = {
        "pipeline_class": pipeline.get("name"),
        "clustering": pipeline_params.get("clustering"),
        "clustering_method": method,
        "embedding_exclude_overlap": pipeline_params.get("embedding_exclude_overlap"),
    }
    missing = [key for key, value in fields.items() if value is None]
    if missing:
        raise RuntimeError(
            f"pipeline config {config_path} is missing required identity fields: "
            f"{', '.join(sorted(missing))}"
        )
    return fields


def resolve_device_name(device_type: str) -> str:
    """Honest /healthz device reporting: torch built for ROCm masquerades as
    CUDA (``torch.cuda.is_available()`` is true, device type is ``cuda``), so
    report ``rocm`` whenever ``torch.version.hip`` is set."""
    if device_type == "cuda":
        import torch

        if getattr(torch.version, "hip", None):
            return "rocm"
    return device_type


def probe_device(device_name: str) -> bool:
    """Run a real tensor op on the device and compare against a CPU reference.

    Availability flags are not enough: the historical MPS failure mode is
    *silent wrong output*, not an exception — a backend that computes garbage
    still reports ``is_available() == True``. A fixed-seed matmul checked
    against the CPU result catches both crash-y and silently-wrong backends
    before the pipeline is moved onto one.
    """
    import torch

    try:
        gen = torch.Generator().manual_seed(0)
        x = torch.randn(64, 64, generator=gen)
        reference = x @ x
        result = (x.to(device_name) @ x.to(device_name)).cpu()
        # Loose on purpose: TF32-style reduced-precision matmul on a healthy
        # accelerator drifts ~1e-3 relative, while the failure mode being
        # screened for (garbage/NaN/zero output) is off by orders of
        # magnitude. A too-tight tolerance would silently demote a healthy
        # GPU to CPU.
        ok = bool(torch.allclose(result, reference, rtol=1e-2, atol=1e-2))
        if not ok:
            logger.warning(
                "Device %s FAILED the tensor-op sanity probe (wrong output)", device_name
            )
        return ok
    except Exception as exc:
        logger.warning("Device %s failed the tensor-op probe: %s", device_name, exc)
        return False


def _device_backend_available(name: str) -> bool:
    import torch

    if name == "cuda":
        return bool(torch.cuda.is_available())
    if name == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        return mps_backend is not None and bool(mps_backend.is_available())
    return name == "cpu"


def select_device() -> str:
    """``cuda → mps → cpu`` cascade, each candidate gated by ``probe_device``.

    MPS is inert inside Linux containers (never available) — the branch exists
    for the Apple host-process path, where the same app code runs in a native
    venv. CPU is the unconditional floor and is not probed.

    ``DIARIZER_DEVICE`` (default ``auto``) forces a device instead of
    cascading: a forced device must have its backend available AND pass the
    tensor-op probe, else the service refuses to start. No silent fallback —
    a forced-MPS run that quietly lands on CPU would poison an A/B parity
    measurement while healthz still looks green (plan decision 6).
    """
    forced = (os.getenv("DIARIZER_DEVICE") or "auto").strip().lower()
    if forced not in ("auto", "cuda", "mps", "cpu"):
        raise RuntimeError(
            f"DIARIZER_DEVICE={forced!r} is not one of auto|cuda|mps|cpu"
        )
    if forced == "cpu":
        # The unconditional floor, same as the cascade: never probed.
        return "cpu"
    if forced != "auto":
        if not _device_backend_available(forced):
            raise RuntimeError(
                f"DIARIZER_DEVICE={forced} was forced but the {forced} backend "
                "is not available in this torch build/host — refusing to fall "
                "back silently (use auto for the probe-gated cascade)"
            )
        if not probe_device(forced):
            raise RuntimeError(
                f"DIARIZER_DEVICE={forced} was forced but {forced} failed the "
                "tensor-op sanity probe — refusing to run on a device that "
                "crashes or computes wrong output"
            )
        return forced

    import torch

    candidates = []
    if torch.cuda.is_available():
        candidates.append("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        candidates.append("mps")
    for name in candidates:
        if probe_device(name):
            return name
    return "cpu"


WEIGHTS_ONLY_HINT = (
    "torch >= 2.6 refuses to unpickle the pyannote 3.1 checkpoints under its "
    "weights_only default; set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 in this "
    "service's environment (the images and the metal launcher set it). If it "
    "is already set, the vendored files are corrupt or incomplete: rebuild or "
    "re-pull the image"
)


def _is_weights_only_rejection(exc: BaseException) -> bool:
    """True when ``exc`` (or anything it wraps) is torch's weights_only refusal
    of a global the checkpoint pickles.

    torch raises ``pickle.UnpicklingError("Weights only load failed ...
    WeightsUnpickler error: Unsupported global: ...")``. The "Weights only load
    failed" prefix alone also wraps other unpickling failures, so the
    unsupported-global detail is required too. Loaders above torch may wrap the
    error, so both the cause and the context chains are searched.
    """
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        message = str(current)
        if (
            isinstance(current, pickle.UnpicklingError)
            and "Weights only load failed" in message
            and "Unsupported global" in message
        ):
            return True
        pending.extend(e for e in (current.__cause__, current.__context__) if e is not None)
    return False


def _from_pretrained_adaptive(
    pipeline_cls: Any, source: str, revision: str | None, token: str | None
) -> Any:
    """Load a pipeline across pyannote's incompatible ``from_pretrained`` forms.

    The auth kwarg and revision-pinning mechanism differ across releases
    (verified against the 3.1.1 and 4.0.x sources):

    * 4.x   -> ``from_pretrained(source, revision=<rev>, token=<tok>)``
    * 3.1.x -> no ``revision=`` kwarg and ``use_auth_token=``; a revision is
      pinned via the ``"repo@revision"`` checkpoint-string form, parsed
      internally and forwarded to ``hf_hub_download``.

    The 4.x form is tried first, falling back to 3.1.x on the ``TypeError`` its
    unexpected kwargs raise. ``revision=None`` (the validated/vendored default)
    takes exactly the pre-existing no-revision path, so that load is unchanged.
    """
    try:
        if revision is not None:
            return pipeline_cls.from_pretrained(source, revision=revision, token=token)
        return pipeline_cls.from_pretrained(source, token=token)
    except TypeError as exc:
        # 3.1.x rejects token= and/or revision= as unexpected kwargs.
        if "token" not in str(exc) and "revision" not in str(exc):
            raise
        if revision is not None:
            return pipeline_cls.from_pretrained(f"{source}@{revision}", use_auth_token=token)
        return pipeline_cls.from_pretrained(source, use_auth_token=token)


class Diarizer:
    """Pipeline load + single-flight inference + post-processing."""

    def __init__(self) -> None:
        self.model: Any = None
        self.model_loaded = False
        # Default model source: the vendored pipeline baked into the image
        # (offline, no token). An explicit DIARIZER_MODEL_NAME wins; when the
        # vendored config is absent too (bare-host venv runs), fall back to
        # the HF repo id, which needs HF_TOKEN for its gate. model_name stays
        # the canonical pipeline identity for /healthz (docs/gpu-contracts.md)
        # — only an explicit override changes it; model_source is what
        # actually gets loaded.
        vendored_env = os.getenv("VOXINT_VENDORED_PIPELINE")
        vendored = vendored_env or "/app/vendored/config.yaml"
        explicit = os.getenv("DIARIZER_MODEL_NAME")
        if explicit:
            self.model_name = explicit
            self.model_source = explicit
        elif os.path.isfile(vendored):
            self.model_name = "pyannote/speaker-diarization-3.1"
            self.model_source = vendored
        elif vendored_env is not None:
            # An explicitly configured vendored path that is missing must not
            # silently degrade to a gated network fetch — that turns a typo or
            # a bad bind-mount into a confusing HF-gate error.
            raise RuntimeError(
                f"VOXINT_VENDORED_PIPELINE={vendored_env} does not exist — "
                "fix the path or rebuild/re-pull the image"
            )
        else:
            self.model_name = "pyannote/speaker-diarization-3.1"
            self.model_source = self.model_name
        self.model_is_local = os.path.isfile(self.model_source)
        self.hf_token = os.getenv("HF_TOKEN") or None
        self.device_name = "cpu"

        # DIARIZER_REVISION pins an overridden (HF repo-id) pipeline to an exact
        # commit so the stamped provenance is reproducible; today
        # DIARIZER_MODEL_NAME alone floats with the repo's default branch. It is
        # N/A for the vendored/local source (the vendored config IS the pin), and
        # ignored there with a warning rather than silently pretending to pin.
        requested_revision = os.getenv("DIARIZER_REVISION") or None
        if requested_revision and self.model_is_local:
            logger.warning(
                "DIARIZER_REVISION=%s is ignored for the vendored/local pipeline "
                "%s — the vendored config is itself the pin",
                requested_revision,
                self.model_source,
            )
            requested_revision = None
        elif requested_revision is not None and not re.fullmatch(
            r"[0-9a-f]{40}", requested_revision
        ):
            # Docs and .env.example call this a reproducible commit pin. A mutable
            # ref (a branch or tag) is still loaded, but it can resolve to different
            # weights across restarts, so say so rather than imply reproducibility.
            logger.warning(
                "DIARIZER_REVISION=%s is not a full 40-character commit SHA; the "
                "pin will float with the ref rather than being reproducible",
                requested_revision,
            )
        self.model_revision = requested_revision

        # /healthz identity fields (see docs/gpu-contracts.md); versions
        # resolved at load time so healthz never imports engine packages.
        self.engine = "pyannote.audio"
        self.engine_version: str | None = None
        self.runtime: str | None = "torch"
        self.runtime_version: str | None = None
        # Weight-checkpoint fingerprint (#125), computed at load for a local
        # source; None for an HF source whose files are not hashed here.
        self.checkpoint_fingerprint: str | None = None
        # Effective-clustering-config hash (#129): the pipeline identity, computed
        # at load for a local source once the clustering overrides are accepted.
        # None for an HF source (no local config to read); orthogonal to the
        # weight fingerprint above.
        self.diarization_config_hash: str | None = None

        # Env-tunable hyperparameters. The defaults are speaker-diarization-3.1's
        # own tuned values (the vendored config's): on AMI they halve the
        # diarization error of the 0.55/10 used before, and a quiet-audio check
        # on real recordings, as recorded and 35 dB down, found no 0-speaker
        # result at either setting.
        self.clustering_threshold = _require_finite(
            float(_tunable("PYANNOTE_CLUSTERING_THRESHOLD", "0.7045654963945799")),
            "PYANNOTE_CLUSTERING_THRESHOLD",
        )
        self.clustering_min_size = int(_tunable("PYANNOTE_CLUSTERING_MIN_SIZE", "12"))
        # Gap merged through in post-processing; prevents natural pauses from
        # fragmenting speakers.
        self.min_duration_off = _require_finite(
            float(_tunable("PYANNOTE_MIN_DURATION_OFF", "0.6")),
            "PYANNOTE_MIN_DURATION_OFF",
        )
        self.segmentation_batch_size = int(os.getenv("PYANNOTE_SEGMENTATION_BATCH_SIZE", "8"))
        # 6, not 12: on torch 2.8 / cuDNN 9.10 the WeSpeaker ResNet embedding hits a
        # convolution whose first-choice cuDNN engine wants ~8.8 GB of workspace at
        # an effective batch of 8-10. PyTorch takes it whenever that much VRAM is free
        # (an idle 12 GB card), keeps it for the process, and runs it far slower. At
        # 12 the last partial batch is often 9 (a short recording, or about one
        # length in four); a maximum of 7 or less can never produce 8-10. Batch size
        # stays throughput-only and out of the config hash.
        self.embedding_batch_size = int(os.getenv("PYANNOTE_EMBEDDING_BATCH_SIZE", "6"))
        # The sliding-window step is not tunable: pyannote 3.1.1 reads it once
        # when it builds the pipeline, so setting it afterwards never took
        # effect. The removed PYANNOTE_SEGMENTATION_STEP is reported, not obeyed.
        if os.getenv("PYANNOTE_SEGMENTATION_STEP"):
            logger.warning(
                "PYANNOTE_SEGMENTATION_STEP is no longer read: it never changed the "
                "pipeline, which uses a step of %s. Remove it from your environment.",
                SEGMENTATION_STEP,
            )
        self.segmentation_step = SEGMENTATION_STEP

        # The pipeline object is not concurrency-safe. A threading.Lock (not
        # asyncio.Lock) because diarize() runs synchronously in a worker
        # thread: client cancellation abandons the thread but cannot release
        # the lock mid-inference, so a follow-up request safely queues instead
        # of running the pipeline concurrently.
        self._lock = threading.Lock()

    def load_model(self) -> None:
        import torch
        from pyannote.audio import Pipeline

        if not self.model_is_local and not self.hf_token:
            logger.warning(
                "HF_TOKEN not set — the gated %s weights will not download", self.model_name
            )

        logger.info(
            "Loading diarization pipeline: %s (%s)",
            self.model_source,
            "vendored/local" if self.model_is_local else "hugging face",
        )
        start = time.time()
        import pyannote.audio

        self.engine_version = pyannote.audio.__version__
        self.runtime_version = torch.__version__
        local_hint = "corrupt or incomplete vendored files — rebuild/re-pull the image"
        try:
            self.model = _from_pretrained_adaptive(
                Pipeline, self.model_source, self.model_revision, self.hf_token
            )
        except Exception as exc:
            if _is_weights_only_rejection(exc):
                # torch refused a global the checkpoint pickles: the process
                # most likely lacks the setting every shipped flavor sets, so
                # lead with that instead of "rebuild the image".
                raise RuntimeError(
                    f"Failed to load {self.model_source}: {WEIGHTS_ONLY_HINT}"
                ) from exc
            # A missing/truncated checkpoint behind an existing vendored config
            # surfaces as a raw torch/FileNotFound error; keep the actionable
            # hint attached instead of letting it read like a code bug.
            if self.model_is_local and not isinstance(exc, TypeError):
                raise RuntimeError(
                    f"Failed to load the vendored pipeline {self.model_source} — {local_hint}"
                ) from exc
            raise
        if self.model is None:
            hint = local_hint if self.model_is_local else (
                "usually an unaccepted HF gate or invalid HF_TOKEN"
            )
            raise RuntimeError(
                f"Pipeline.from_pretrained returned None for {self.model_source} — {hint}"
            )

        device = select_device()
        if device != "cpu":
            self.model.to(torch.device(device))
        self.device_name = resolve_device_name(device)
        if device == "cuda":
            logger.info("Pipeline on GPU: %s", torch.cuda.get_device_name(0))
        else:
            logger.info("Pipeline on %s", self.device_name)

        # Batch sizes are pipeline properties with setters.
        self.model.segmentation_batch_size = self.segmentation_batch_size
        self.model.embedding_batch_size = self.embedding_batch_size
        self._check_built_step()

        self._apply_clustering_overrides()

        # Fingerprint the loaded weights (#125). For a local/vendored source the
        # two .bin files must be hashable — a broken or incomplete bake fails the
        # boot loudly rather than reporting an unverifiable (null) identity under
        # the validated name. A non-local (HF) source is left null: its files are
        # not hashed here and the console fails closed on a null fingerprint.
        if self.model_is_local:
            try:
                self.checkpoint_fingerprint = compute_checkpoint_fingerprint(
                    self.model_source
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to fingerprint the vendored checkpoints for "
                    f"{self.model_source} — {local_hint}"
                ) from exc

            # The effective-config identity (#129), orthogonal to the weight
            # fingerprint above. Static bits come from the loaded config; the
            # tunables from the accepted runtime values — the fail-closed
            # instantiate above guarantees these overrides were applied, so the
            # hash reflects the config that actually runs. Local-only, like the
            # fingerprint: a non-local source has no local config to read and its
            # identity is unvalidated by name anyway.
            # A guard, not an ``assert`` (which ``python -O`` strips): engine_version
            # is folded into the hash below, so a None here must fail the boot loudly
            # rather than hash ``null`` under an optimized runtime.
            if self.engine_version is None:  # set above at load start
                raise RuntimeError(
                    "engine_version was not resolved before computing the config hash"
                )
            try:
                static = read_pipeline_static_config(self.model_source)
                self.diarization_config_hash = compute_diarization_config_hash(
                    pipeline_class=static["pipeline_class"],
                    clustering=static["clustering"],
                    clustering_method=static["clustering_method"],
                    clustering_threshold=self.clustering_threshold,
                    clustering_min_cluster_size=self.clustering_min_size,
                    segmentation_step=self.segmentation_step,
                    min_duration_off=self.min_duration_off,
                    embedding_exclude_overlap=bool(static["embedding_exclude_overlap"]),
                    engine_version=self.engine_version,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to compute the diarization config hash for "
                    f"{self.model_source} — {local_hint}"
                ) from exc

        self.model_loaded = True
        logger.info("Diarization pipeline loaded in %.2fs", time.time() - start)

    def _check_built_step(self) -> None:
        """The step is fixed when the pipeline is built and the config hash
        records it, so a local pipeline built with another step (a config that
        sets one) must not run under that hash. An HF override reports no hash."""
        built_step = getattr(self.model, "segmentation_step", None)
        if self.model_is_local and built_step != self.segmentation_step:
            raise RuntimeError(
                f"the diarization pipeline was built with segmentation step "
                f"{built_step!r}, not {self.segmentation_step}; refusing to start so "
                "the config hash describes what actually runs"
            )

    def _apply_clustering_overrides(self) -> None:
        """Apply the tuned clustering hyperparameters through ``instantiate()``.

        For the vendored/local (validated) pipeline this is **fail-closed** (#129):
        the most-specific override MUST be accepted or the boot fails. A silent
        degrade to threshold-only or to model defaults would let the service run a
        different clustering config while still reporting the validated identity,
        defeating the config-hash gate. For a non-local (explicit HF override)
        source the param names may legitimately differ across pipeline versions, so
        the historical most-to-least-specific fallback is kept there rather than
        failing an operator's chosen pipeline.
        """
        strict_params = {
            "clustering": {
                "threshold": self.clustering_threshold,
                "min_cluster_size": self.clustering_min_size,
            }
        }
        if self.model_is_local:
            try:
                self.model = self.model.instantiate(strict_params)
            except Exception as exc:
                raise RuntimeError(
                    "The vendored pipeline rejected its clustering overrides "
                    f"{strict_params} — refusing to start with an unvalidated "
                    "clustering config under the validated identity"
                ) from exc
            # #131: a non-throwing instantiate() is not proof the overrides took.
            # Pinned pyannote 3.1.1 can carry a FROZEN clustering hyperparameter
            # and still return successfully, leaving the effective value at the
            # frozen default while the config hash computed at load would encode
            # the *requested* value — attributing a config the service never ran
            # to the validated identity. Read the instantiated params back and
            # fail closed unless the effective clustering matches what we asked
            # for. Stock config.vendored.yaml has no freeze section, so the
            # default deploy passes this unchanged.
            self._verify_effective_clustering(strict_params["clustering"])
            logger.info("Applied clustering hyperparameters: %s", strict_params)
            return
        for params in (
            strict_params,
            {"clustering": {"threshold": self.clustering_threshold}},
        ):
            try:
                self.model = self.model.instantiate(params)
                logger.info("Applied clustering hyperparameters: %s", params)
                return
            except Exception as exc:
                logger.debug("instantiate(%s) rejected: %s", params, exc)
        logger.warning(
            "Pipeline rejected clustering overrides; running with model defaults"
        )

    def _verify_effective_clustering(self, requested: dict[str, Any]) -> None:
        """Fail closed unless the pipeline's *effective* clustering params match
        ``requested`` (#131).

        Called only on the local/validated path after a successful
        ``instantiate``. Reads back ``parameters(instantiated=True)["clustering"]``
        and raises ``RuntimeError`` if the effective ``threshold`` or
        ``min_cluster_size`` differs from what was requested — the frozen-
        hyperparameter case where ``instantiate`` returns without applying an
        override. Refusing to boot keeps the validated config hash (computed from
        the requested values) from covering a config the service never ran.
        """
        try:
            effective = self.model.parameters(instantiated=True)
        except Exception as exc:
            raise RuntimeError(
                "Could not read the instantiated clustering parameters back from "
                "the vendored pipeline to confirm the overrides took effect — "
                "refusing to start rather than report an unverified clustering "
                "config under the validated identity"
            ) from exc
        effective_clustering: dict[str, Any] = {}
        if isinstance(effective, dict) and isinstance(effective.get("clustering"), dict):
            effective_clustering = effective["clustering"]
        mismatched = {
            key: {"requested": requested[key], "effective": effective_clustering.get(key)}
            for key in ("threshold", "min_cluster_size")
            if effective_clustering.get(key) != requested[key]
        }
        if mismatched:
            raise RuntimeError(
                "The vendored pipeline accepted the clustering overrides but its "
                f"effective clustering config differs from requested: {mismatched} "
                "(a frozen hyperparameter) — refusing to start so the validated "
                "identity cannot cover a clustering config that did not run"
            )

    def cleanup_memory(self) -> None:
        """Hand the caching allocator's idle blocks back to the GPU after a request.

        The model services share one card, and whisper and titanet already release
        theirs. Without this, one request's peak (a cuDNN workspace can be GBs)
        stays reserved here and the next transcription runs out of memory. Frees
        only unused blocks, so it cannot change a result. Keyed on the reported
        device: torch-HIP ("rocm") exposes the same ``torch.cuda`` allocator API,
        and unlike titanet's ``is_available()`` check, a GPU host whose pipeline
        fell back to CPU never touches the CUDA allocator. Best-effort: a failure
        here is logged, never raised, so it cannot replace the inference error
        (or turn a finished diarization into a failure).
        """
        if self.device_name not in ("cuda", "rocm"):
            return
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            logger.warning("Could not release cached GPU memory", exc_info=True)

    def diarize(
        self,
        audio_path: str,
        *,
        min_speakers: int,
        max_speakers: int,
        min_turn_seconds: float,
    ) -> dict[str, Any]:
        """Run diarization + post-processing. Returns the contract response dict.

        Synchronous by design — the caller runs it in a worker thread
        (``run_in_threadpool``); decode, inference, and post-processing all
        happen under the single-flight lock.
        """
        import torchaudio

        with self._lock:
            # Pre-load the waveform so the pipeline never touches file-decoding
            # backends, and so we can report media duration.
            try:
                waveform, sample_rate = torchaudio.load(audio_path)
            except Exception as exc:
                raise DecodeError(f"Could not decode audio: {exc}") from exc
            if sample_rate != 16000:
                logger.warning("Expected 16 kHz input, got %d Hz: %s", sample_rate, audio_path)
            duration = waveform.shape[1] / sample_rate

            try:
                annotation = self.model(
                    {"waveform": waveform, "sample_rate": sample_rate},
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                )
            finally:
                self.cleanup_memory()

        raw_turns = [
            {"start_seconds": turn.start, "end_seconds": turn.end, "label": speaker}
            for turn, _track_id, speaker in annotation.itertracks(yield_label=True)
        ]
        turns, speakers = process_turns(
            raw_turns,
            min_turn_seconds=min_turn_seconds,
            min_duration_off=self.min_duration_off,
        )
        return {
            "duration_seconds": duration,
            "num_speakers": len(speakers),
            "turns": turns,
            "speakers": speakers,
        }
