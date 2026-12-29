# Speaker-eval harness: data sources and attribution

This tool downloads public corpora into a work directory you choose. None of
the audio, references or derived files are committed to this repository, and
none ship in any Voxint image or package. How to run the tool:
[`docs/speaker-eval.md`](../../docs/speaker-eval.md).

| Data | Fetched by | Source | Licence |
|---|---|---|---|
| AMI Meeting Corpus, test split, Mix-Headset audio (16 meetings: EN2002, ES2004, IS1009, TS3003, a to d) | `fetch-ami` | AMI Corpus mirror, University of Edinburgh (`groups.inf.ed.ac.uk/ami`) | CC BY 4.0 |
| AMI reference RTTM (`only_words`) and UEM files for the same meetings | `fetch-ami` | `github.com/pyannote/AMI-diarization-setup`, derived from the AMI annotations | Derived from the AMI annotations (CC BY 4.0); see that repository for its own terms |
| LibriSpeech `test-clean` | `fetch-librispeech` | OpenSLR resource 12 (`openslr.org/12`) | CC BY 4.0 |

Attribution:

- AMI: Carletta, J. et al. (2005), "The AMI Meeting Corpus: A Pre-Announcement",
  Machine Learning for Multimodal Interaction (MLMI 2005).
- LibriSpeech: Panayotov, V., Chen, G., Povey, D. and Khudanpur, S. (2015),
  "LibriSpeech: an ASR corpus based on public domain audio books", ICASSP 2015.
- The AMI diarization protocol (test list, `only_words` references, UEM):
  Bredin, H. et al., `pyannote/AMI-diarization-setup`.

The synthetic conversation sets (`synth-libri`) are remixes of LibriSpeech
`test-clean` and carry its CC BY 4.0 licence. If you publish numbers or audio
derived from any of these sets, credit the sources above.
