"""Calculate mean length of utterance in words from aligned transcript CSVs."""

import argparse
import glob
import os
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd



def clean_text(text):
    """
    Removes non-letter characters (preserving Spanish accents)
    and converts to lowercase for accurate word counting.
    """
    if pd.isna(text) or str(text).lower() == "nan":
        return ""
    # Strip everything except letters and spaces
    cleaned = re.sub(r"[^a-zA-ZñÑáéíóúÁÉÍÓÚüÜ\s]", "", str(text))
    return cleaned.strip().lower()


def safe_divide(numerator, denominator):
    """Safely divide two numbers, returning 0.0 if the denominator is 0."""
    return numerator / denominator if denominator else 0.0


def school_round(value):
    """
    Rounds a number to the thousandths place (3 decimal places)
    using traditional school book rounding (ROUND_HALF_UP).
    """
    # Convert to string first to avoid initial floating-point inaccuracies
    d = Decimal(str(value))
    # Quantize forces 3 decimal places, applying HALF_UP rounding
    rounded_val = d.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return float(rounded_val)


def get_natural_sort_key(text):
    """
    Splits a string into text and integers for natural alphanumeric sorting.
    Allows 'Subject_2' to be sorted before 'Subject_10'.
    """
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(text))
    )


def extract_metadata_from_path(file_path):
    """
    Extracts Classroom, Year, and Date from a file path matching:
    .../Classroom/Classroom_YYYY/mm-dd-yyyy/Whisper-VTC-Aligned/...
    Returns "n/a" for any missing elements.
    """
    classroom, year, date_str = "n/a", "n/a", "n/a"
    parts = Path(file_path).parts

    # Regex to match a date folder like 05-04-2026 or 05-04-26
    date_pattern = re.compile(r"^\d{2}-\d{2}-\d{2,4}$")

    for i, part in enumerate(parts):
        if date_pattern.match(part):
            date_str = part
            # The folder right before the date folder should be Classroom_YYYY
            if i >= 1:
                cls_year_part = parts[i - 1]
                # Split from the right on the underscore to separate name from year
                if "_" in cls_year_part:
                    classroom, year = cls_year_part.rsplit("_", 1)
                else:
                    classroom = cls_year_part  # Fallback if there is no year
            break

    return classroom, year, date_str


def process_transcript(file_path):
    """Return session metadata and overall MLU for KCHI and FEM."""
    df = pd.read_csv(file_path)
    if "start_sec" in df.columns:
        df = df.sort_values(by="start_sec").reset_index(drop=True)
    subject_id = Path(file_path).stem
    classroom, year, date_str = extract_metadata_from_path(file_path)
    sentences = {"KCHI": [], "FEM": []}
    for _, row in df.iterrows():
        speaker = str(row.get("speaker", "")).strip()
        if speaker in sentences:
            sentences[speaker].append(str(row.get("sentence", "")))
    result = {
        "SubjectID": subject_id,
        "Context": "Therapy" if "slp" in subject_id.lower() else "Classroom",
        "Classroom": classroom,
        "Year": year,
        "Date": date_str,
    }
    for speaker, utterances in sentences.items():
        words = " ".join(clean_text(s) for s in utterances).split()
        # Retain the original denominator: every row for this speaker is an utterance.
        result[f"{speaker} MLU"] = school_round(safe_divide(len(words), len(utterances)))
    return result


def process_data(input_path, output_csv_path):
    """
    Takes a CSV file or a root containing */Whisper-VTC-Aligned/*.csv,
    processes them, and saves the consolidated metrics to a single CSV.
    """
    all_metrics = []

    # Determine if input is a file or directory
    if os.path.isfile(input_path):
        files_to_process = [input_path]
    elif os.path.isdir(input_path):
        # Uses targeted pattern mapping to strictly enforce the folder hierarchy.
        search_pattern = os.path.join(input_path, "*", "Whisper-VTC-Aligned", "*.csv")
        files_to_process = glob.glob(search_pattern)
    else:
        print(f"Error: {input_path} is not a valid file or directory.")
        return

    print(f"Found {len(files_to_process)} file(s) to process. Starting...")

    for file in files_to_process:
        try:
            print(f"Processing: {os.path.basename(file)}...")
            file_metrics = process_transcript(file)
            all_metrics.append(file_metrics)
        except Exception as e:
            print(f"Error processing {file}: {e}")

    if all_metrics:
        # Convert list of dictionaries to DataFrame
        final_df = pd.DataFrame(all_metrics)

        # Sort by date and then natural subject ID.
        # 1. Create a temporary column to parse strings into actual datetime objects for chronological sorting
        final_df["_sort_date"] = pd.to_datetime(final_df["Date"], errors="coerce")
        # 2. Create a temporary column for natural alphanumeric sorting tuples
        final_df["_sort_subj"] = final_df["SubjectID"].map(get_natural_sort_key)

        # 3. Sort by the datetimes first, and then the subject IDs second
        final_df = final_df.sort_values(by=["_sort_date", "_sort_subj"]).reset_index(
            drop=True
        )

        # 4. Drop the invisible temp columns so they don't appear in the CSV
        final_df = final_df.drop(columns=["_sort_date", "_sort_subj"])

        # Safe Directory Creation
        output_dir = os.path.dirname(output_csv_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # Safe Version Bumping
        original_output_path = output_csv_path
        base, ext = os.path.splitext(output_csv_path)
        counter = 2

        while os.path.exists(output_csv_path):
            output_csv_path = f"{base}_v{counter}{ext}"
            counter += 1

        if original_output_path != output_csv_path:
            print(f"\nNotice: Target file exists. Renaming output to avoid overwrite.")

        # Save the file
        final_df.to_csv(output_csv_path, index=False)
        print(f"\nSuccess! Consolidated metrics saved to: {output_csv_path}")
    else:
        print("\nNo data was processed.")


def main():
    parser = argparse.ArgumentParser(
        description="Calculate KCHI and FEM mean length of utterance (words)."
    )
    parser.add_argument("input_path", help="Aligned CSV file, or root containing */Whisper-VTC-Aligned/*.csv.")
    parser.add_argument("output_csv_path", help="Destination summary CSV path.")
    args = parser.parse_args()
    process_data(args.input_path, args.output_csv_path)


if __name__ == "__main__":
    main()
