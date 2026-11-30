# Reliability analyses

## Setup

From the repository root, activate the [project environment](../../README.md) and install the additional dependencies:

```bash
conda activate preschool-language
python -m pip install -r paper/reliability/requirements.txt
```

## MLU reliability

Place the human-model aligned transcript `.xlsx` files in a folder. The first worksheet should contain the following annotation columns:

| Column | Contents |
| --- | --- |
| B–C | `start_sec`, `end_sec` |
| E | Whisper transcript (`sentence`) |
| G | Human-coded language |
| H | Transcription accuracy flag (1 = correct, 0 = incorrect) |
| I | Corrected transcript |
| J | Notes (including timestamps when needed) |
| O | Human-coded speaker |

```bash
python paper/reliability/scripts/mlu_reliability.py /path/to/transcripts
```

Output: `results/reliability/mlu/Reliability_Workbook.xlsx`, containing paired human/model MLU (words per utterance) and single-measure absolute-agreement ICCs for adult (FEM) and child (CHI and KCHI) speech.

The study's aggregate results are in `results/mlu_reliability_summary.csv`

## Speaker-classification reliability

Place time-aligned human-model paired `.xlsx` files in a folder. Each worksheet should contain a reference column starting with `Speaker` and a model column named `VTC_Speaker_Type` or `ALICE_Speaker_Type`. Speaker labels used are FEM, CHI and KCHI (MAL and unlabeled segments are excluded).

```bash
python paper/reliability/scripts/vtc_speaker_reliability.py /path/to/annotations --out_dir results/reliability/speaker
```

Output: `speaker_classification_results.xlsx`, containing an overall summary sheet, accuracy, macro F1 and Cohen's kappa, for FEM vs KCHI and FEM vs CHI vs KCHI. 

The study's aggregate results are in `results/speaker_classification_summary.csv`.

Use `--help` for additional options
