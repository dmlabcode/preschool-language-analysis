# Automated Measurement of Child and Teacher Language in Preschool Classrooms

This repository contains the code and de-identified data accompanying the study. The audio-processing pipeline uses Whisper large-v2 for transcription and VTC 1.0 for speaker classification. The aligned transcripts are used to calculate mean length of utterance (MLU) in words for the key child (KCHI) and female adult (FEM).

![Audio processing and reliability evaluation workflow](docs/workflow.png)

## Repository contents

| Path | Description |
| --- | --- |
| `scripts/whisper_transcribe.py` | Audio transcription |
| `scripts/whisper_vtc1_alignment.py` | Alignment of transcripts and speaker labels |
| `scripts/mlu_analysis.py` | Calculation of MLU |
| `environment.yml` | Python environment |
| `paper/` | Study dataset, data dictionary and statistical analysis in R |
| `paper/reliability/` | MLU and speaker-classification reliability scripts and aggregate speaker-classification results |

## Setup

Download or clone the repository. With [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html) installed, run the following commands from the repository root:

```bash
conda env create -f environment.yml
conda activate preschool-language
python -m pip install --no-build-isolation openai-whisper==20231117
```

The environment uses Python 3.9 and includes PyTorch and FFmpeg. Whisper downloads the selected model on first use.

Install and run [VTC 1.0](https://github.com/MarvinLvn/voice-type-classifier) separately to obtain speaker labels in RTTM format for the same recordings.

## Usage

### Organizing recordings

For batch analysis, organize recordings by classroom, year and observation date. The following example shows a single observation session:

```text
data/
└── Classroom_2026/
    └── 11-13-2026/
        ├── audio/
        │   └── recording.wav
        └── diarization_output.rttm
```

Use the same recording names and time origin for Whisper and VTC. The transcription and alignment steps produce the `Whisper/` and `Whisper-VTC-Aligned/` directories within each session.

### 1. Transcription

Place the `.wav` or `.mp3` recordings in the `audio/` directory.

```bash
mkdir -p data/Classroom_2026/11-13-2026/Whisper
python scripts/whisper_transcribe.py \
    data/Classroom_2026/11-13-2026/audio \
    data/Classroom_2026/11-13-2026/Whisper
```

The script produces one CSV per recording containing transcript text, segment timestamps and language information.

| Optional argument | Default | Description |
| --- | --- | --- |
| `--model_name` | `large-v2` | Whisper model (`large-v2` or `large-v3`) |
| `--cut_minutes` | `2` | Audio chunk length in minutes |
| `--overlap_minutes` | `0` | Overlap between consecutive chunks in minutes |

### 2. Speaker alignment

Align the Whisper output with the corresponding VTC RTTM file:

```bash
python scripts/whisper_vtc1_alignment.py \
    data/Classroom_2026/11-13-2026/Whisper \
    data/Classroom_2026/11-13-2026/diarization_output.rttm
```

Each transcript segment is assigned a speaker label of the single VTC segment with the greatest temporal overlap, and runs of more than two consecutive identical utterances are truncated to two. The resulting CSV files contain timestamps, transcript text and speaker labels, and are saved in `Whisper-VTC-Aligned/` within the session directory. A single Whisper CSV can also be supplied as input.

### 3. Mean length of utterance (MLU)

To calculate MLU across all observation dates for a classroom, provide the classroom-year directory:

```bash
python scripts/mlu_analysis.py data/Classroom_2026 results/summary.csv
```

The script searches for files matching `<input_path>/*/Whisper-VTC-Aligned/*.csv`. To analyze a single recording, provide its aligned CSV instead:

```bash
python scripts/mlu_analysis.py /path/to/aligned.csv results/recording_summary.csv
```

MLU is calculated as the total number of words divided by the number of utterances for each speaker category (KCHI and FEM). The output CSV contains one row per recording with the corresponding recording identifier, session information and MLU values. Note: `scripts/mlu_analysis.py` counts empty transcript cells as zero words, whereas the original pipeline that generated `paper/auto.meas.child.teach.csv` parsed them as `"nan"` (one word), a difference of at most 0.009 words per child-day.

Run any script with `--help` for additional options.

## Paper analyses

- [Study data and statistical analysis](paper/README.md): de-identified study dataset, variable definitions and R analysis used in the paper.
- [Reliability analyses](paper/reliability/README.md): comparison of human and automated MLU measurements using intraclass correlation coefficients (ICCs), and evaluation of VTC speaker classifications against human annotations.

## Data availability

The de-identified study dataset and aggregate speaker-classification results are included in this repository. Raw audio recordings, transcripts and individual speaker annotations are not publicly available due to participant privacy. Requests for access may be directed to dmessinger[at]miami.edu or elbaum[at]miami.edu.

## License

[MIT](LICENSE)
