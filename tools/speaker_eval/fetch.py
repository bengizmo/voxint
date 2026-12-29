"""Download the public evaluation data into the work directory.

Nothing fetched here is committed. Sources and licences are listed in
``tools/speaker_eval/README.md``.
"""

from __future__ import annotations

import shutil
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from tools.speaker_eval.data import media_dir, refs_dir

# AMI test split (the pyannote AMI-diarization-setup "test" list), Mix-Headset audio.
AMI_TEST_MEETINGS: tuple[str, ...] = tuple(
    f"{session}{part}"
    for session in ("EN2002", "ES2004", "IS1009", "TS3003")
    for part in "abcd"
)
AMI_AUDIO_URL = (
    "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{meeting}/audio/"
    "{meeting}.Mix-Headset.wav"
)
AMI_RTTM_URL = (
    "https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main/"
    "only_words/rttms/test/{meeting}.rttm"
)
AMI_UEM_URL = (
    "https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main/"
    "uems/test/{meeting}.uem"
)
LIBRISPEECH_TEST_CLEAN_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"

USER_AGENT = "voxint-speaker-eval"


def download(url: str, dest: Path, *, retries: int = 5, pause_seconds: float = 5.0) -> bool:
    """Fetch ``url`` to ``dest`` unless it already exists and is non-empty.

    Writes to a ``.part`` file first so an interrupted download is never
    mistaken for a finished one. Returns True when the file was downloaded.
    """
    if dest.exists() and dest.stat().st_size > 0:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out, length=1 << 20)
            part.replace(dest)
            return True
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            part.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(pause_seconds * attempt)
    raise RuntimeError(f"download failed after {retries} attempts: {url}: {last_error}")


def fetch_ami(workdir: Path, meetings: tuple[str, ...] = AMI_TEST_MEETINGS) -> None:
    """AMI test meetings: Mix-Headset WAV, only_words RTTM and UEM."""
    media = media_dir(workdir, "ami")
    refs = refs_dir(workdir, "ami")
    for meeting in meetings:
        download(AMI_RTTM_URL.format(meeting=meeting), refs / f"{meeting}.rttm")
        download(AMI_UEM_URL.format(meeting=meeting), refs / f"{meeting}.uem")
        fetched = download(AMI_AUDIO_URL.format(meeting=meeting), media / f"{meeting}.wav")
        print(f"{meeting}: {'downloaded' if fetched else 'present'}", flush=True)


def fetch_librispeech(workdir: Path) -> Path:
    """LibriSpeech test-clean; returns the extracted ``test-clean`` directory."""
    archive = workdir / "downloads" / "test-clean.tar.gz"
    download(LIBRISPEECH_TEST_CLEAN_URL, archive)
    root = workdir / "downloads" / "librispeech"
    target = root / "LibriSpeech" / "test-clean"
    if not target.is_dir():
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tar:
            # The "data" filter refuses absolute paths, links out of the tree
            # and device files: the archive is untrusted input.
            tar.extractall(root, filter="data")
    if not target.is_dir():
        raise RuntimeError(f"{archive} did not contain LibriSpeech/test-clean")
    print(f"LibriSpeech test-clean: {target}", flush=True)
    return target
