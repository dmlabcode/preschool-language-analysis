"""Calculate overall transcript MLU and single-measure absolute-agreement ICCs."""

import argparse
import re
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side


def absolute_agreement_icc(human, model):
    """Return the single-measure absolute-agreement ICC (ICC(A,1)).

    Uses sample variances and covariance (ddof=1). Systematic differences
    between methods contribute to disagreement. Negative ICCs are retained.
    """
    human, model = np.asarray(human, dtype=float), np.asarray(model, dtype=float)
    if human.ndim != 1 or human.shape != model.shape or len(human) < 2:
        raise ValueError("At least two paired measurements are required.")
    if not (np.isfinite(human).all() and np.isfinite(model).all()):
        raise ValueError("ICC inputs must be finite numeric values.")
    covariance = np.cov(human, model, ddof=1)[0, 1]
    variance_sum = np.var(human, ddof=1) + np.var(model, ddof=1)
    denominator = (variance_sum + (human.mean() - model.mean()) ** 2
                   - (variance_sum - 2 * covariance) / len(human))
    if denominator == 0:
        raise ValueError("ICC is undefined for these constant measurements.")
    return float(2 * covariance / denominator)


# Transcript annotation columns (zero-based).
COL_IDX = {'START_SEC': 1, 'END_SEC': 2, 'WHISPER_SENTENCE': 4,
           'LANGUAGE': 6, 'USE_HUMAN_SENTENCE_FLAG': 7,
           'HUMAN_SENTENCE': 8, 'NOTES': 9, 'SPEAKER': 14}
DEFAULT_LANG_LIST = None
ENABLE_DIAGNOSTIC_LOGGING = True


def add_diagnostic(diagnostic_log, issue_type):
    if diagnostic_log is not None:
        diagnostic_log[issue_type] += 1


def _safe_is_missing(value):
    """Return True for scalar NaN/None-like values without failing on unusual objects."""
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)):
            return bool(missing)
    except Exception:
        pass
    return False

def transcript_value_issue(value):
    """Return a human-readable issue for a transcript-like value, or None when it is normal text."""
    if _safe_is_missing(value):
        return 'missing/NaN transcript cell'
    if isinstance(value, str):
        if value.strip() == '':
            return 'blank transcript string'
        return None
    return f'non-string transcript value ({type(value).__name__})'

def human_flag_present(flag_value):
    """Return True when the human flag cell is filled in. Empty human flags exclude the row from both Human and Whisper analyses."""
    if _safe_is_missing(flag_value):
        return False
    if isinstance(flag_value, str):
        return flag_value.strip() != ''
    return True

def human_flag_uses_whisper_sentence(flag_value):
    """Return True when the human flag indicates the model transcript is accurate and should be used for Human metrics."""
    if _safe_is_missing(flag_value):
        return False
    if isinstance(flag_value, str):
        normalized = flag_value.strip().lower()
        return normalized in {'1', '1.0', 'yes', 'y', 'true', 'correct'}
    try:
        return float(flag_value) == 1.0
    except (TypeError, ValueError):
        return False

def is_non_speech_transcript(value):
    """Return True for [Non-Speech]-style markers, including case/underscore/hyphen variants."""
    if not isinstance(value, str):
        return False
    normalized = re.sub(r'[\[\]\(\)\s_\-]+', '', value.strip().lower())
    return normalized == 'nonspeech'

def source_transcript_issue(value):
    """Return why a transcript cell should not count as an utterance, or None when it is valid utterance text."""
    issue = transcript_value_issue(value)
    if issue is not None:
        return issue
    if is_non_speech_transcript(value):
        return '[Non-Speech] marker'
    return None

def col_name(df, key):
    """Return a DataFrame column name from the globally configured column index map."""
    return df.columns[COL_IDX[key]]

def language_allowed(language_value, lang_list=DEFAULT_LANG_LIST):
    """Return True when language filtering is off, or when the value is in the allowed list."""
    if lang_list is None:
        return True
    if isinstance(lang_list, str):
        lang_list = [lang_list]
    return language_value in lang_list

def convert_time(time_str):
    # Converting the string to a datetime object
    try:
        time_obj = datetime.strptime(time_str, '%H:%M:%S.%f')
    except:
        try:
            time_obj = datetime.strptime(time_str, '%M:%S.%f')
        except:
            try:
                time_obj = datetime.strptime(time_str, '%H:%M:%S')
            except:
                time_obj = datetime.strptime(time_str, '%M:%S')

    # Calculating the total seconds as a float
    total_seconds = time_obj.hour * 3600 + time_obj.minute * 60 + time_obj.second + time_obj.microsecond / 1e6

    return total_seconds

def recover_missing_times_from_notes(df, diagnostic_log=None, file_name=None, analysis_context=None):
    """Fill missing start/end seconds from the notes time range before dropping rows and log what happened."""
    start_col = col_name(df, 'START_SEC')
    end_col = col_name(df, 'END_SEC')
    notes_col = col_name(df, 'NOTES')

    for index, row in df.iterrows():
        missing_start = pd.isna(row[start_col])
        missing_end = pd.isna(row[end_col])
        if not (missing_start or missing_end):
            continue

        notes = row[notes_col]
        add_diagnostic(diagnostic_log, 'missing_start_or_end_time')

        if pd.isna(notes) or '-' not in str(notes):
            add_diagnostic(diagnostic_log, 'time_recovery_not_possible')
            continue

        time_parts = str(notes).split('-', 1)

        if missing_start:
            try:
                recovered_start = convert_time(time_parts[0].strip())
                df.at[index, start_col] = recovered_start
                add_diagnostic(diagnostic_log, 'start_time_recovered_from_notes')
            except Exception as exc:
                add_diagnostic(diagnostic_log, 'start_time_recovery_failed')

        if missing_end:
            try:
                recovered_end = convert_time(time_parts[1].strip())
                df.at[index, end_col] = recovered_end
                add_diagnostic(diagnostic_log, 'end_time_recovered_from_notes')
            except Exception as exc:
                add_diagnostic(diagnostic_log, 'end_time_recovery_failed')

    return df

def _is_numeric_time_value(value):
    """Return True for scalar numeric time values that can already be treated as seconds."""
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (int, float, np.integer, np.floating)) and not _safe_is_missing(value)

def convert_start_end_time_value(value):
    """
    Convert start/end column values to numeric seconds.

    Supported inputs:
    - numeric seconds: 3.14 -> 3.14
    - legacy start_min/end_min strings: MM:SS:cc, e.g. 09:55:00 -> 595.0
    - note-style timestamps: HH:MM:SS.mmm, e.g. 00:09:52.273 -> 592.273
    - MM:SS(.mmm), e.g. 09:52.273 -> 592.273

    Returns (seconds, parse_rule, issue_note).
    """
    if _safe_is_missing(value):
        return (np.nan, 'missing', None)

    if _is_numeric_time_value(value):
        return (float(value), 'already_numeric_seconds', None)

    # Support datetime/time-like values if pandas or Excel returns them that way.
    if hasattr(value, 'hour') and hasattr(value, 'minute') and hasattr(value, 'second'):
        seconds = value.hour * 3600 + value.minute * 60 + value.second
        if hasattr(value, 'microsecond'):
            seconds += value.microsecond / 1e6
        return (float(seconds), 'datetime_or_time_object_to_seconds', None)

    text = str(value).strip()
    if text == '' or text.lower() in {'nan', 'none', 'nat'}:
        return (np.nan, 'blank_or_nan_string', None)

    # Plain numeric string: treat as seconds.
    try:
        return (float(text), 'numeric_string_seconds', None)
    except ValueError:
        pass

    # Start/end columns in the legacy files often use MM:SS:cc,
    # where the third field is centiseconds/frame-like precision, not hours.
    match_mm_ss_cc = re.fullmatch(r'(\d+):(\d{1,2}):(\d{1,2})', text)
    if match_mm_ss_cc:
        first, second, third = [int(part) for part in match_mm_ss_cc.groups()]
        seconds = first * 60 + second + (third / 100.0)
        issue_note = None
        if second >= 60:
            issue_note = 'seconds field is >= 60 in MM:SS:cc-style value'
        elif first >= 60:
            issue_note = 'minutes field is >= 60 in MM:SS:cc-style value; check source formatting'
        return (float(seconds), 'MM:SS:centiseconds_to_seconds', issue_note)

    # Note-style timestamp with milliseconds: HH:MM:SS.mmm.
    match_hh_mm_ss_ms = re.fullmatch(r'(\d+):(\d{1,2}):(\d{1,2}\.\d+)', text)
    if match_hh_mm_ss_ms:
        hours = int(match_hh_mm_ss_ms.group(1))
        minutes = int(match_hh_mm_ss_ms.group(2))
        seconds_part = float(match_hh_mm_ss_ms.group(3))
        seconds = hours * 3600 + minutes * 60 + seconds_part
        issue_note = None
        if minutes >= 60:
            issue_note = 'minutes field is >= 60 in HH:MM:SS.mmm-style value'
        return (float(seconds), 'HH:MM:SS.milliseconds_to_seconds', issue_note)

    # MM:SS or MM:SS.mmm.
    match_mm_ss = re.fullmatch(r'(\d+):(\d{1,2}(?:\.\d+)?)', text)
    if match_mm_ss:
        minutes = int(match_mm_ss.group(1))
        seconds_part = float(match_mm_ss.group(2))
        seconds = minutes * 60 + seconds_part
        issue_note = None
        if seconds_part >= 60:
            issue_note = 'seconds field is >= 60 in MM:SS-style value'
        return (float(seconds), 'MM:SS_to_seconds', issue_note)

    # Final fallback: use the original converter for legacy values.
    seconds = convert_time(text)
    return (float(seconds), 'legacy_convert_time_fallback', None)

def normalize_start_end_columns(df, diagnostic_log=None, file_name=None, analysis_context=None):
    """Convert configured start/end columns to numeric seconds and log conversions/failures."""
    start_col = col_name(df, 'START_SEC')
    end_col = col_name(df, 'END_SEC')

    for index in df.index:
        for key, col in [('START_SEC', start_col), ('END_SEC', end_col)]:
            original_value = df.at[index, col]
            if _safe_is_missing(original_value):
                continue

            try:
                converted_value, parse_rule, issue_note = convert_start_end_time_value(original_value)
                df.at[index, col] = converted_value

                # Log non-numeric conversions because they change the value type and are useful for auditing.
                if not _is_numeric_time_value(original_value):
                    add_diagnostic(diagnostic_log, 'time_value_converted_to_seconds')

                if issue_note:
                    add_diagnostic(diagnostic_log, 'unusual_start_end_time_value')

            except Exception as exc:
                add_diagnostic(diagnostic_log, 'time_value_conversion_failed')
                df.at[index, col] = np.nan

    return df

def filter_rows_with_empty_human_flag(df, diagnostic_log=None, file_name=None, analysis_context=None):
    """Exclude rows where the human flag was not filled in, logging exact rows."""
    flag_col = col_name(df, 'USE_HUMAN_SENTENCE_FLAG')
    keep_mask = df[flag_col].map(human_flag_present)

    if diagnostic_log is not None and ENABLE_DIAGNOSTIC_LOGGING:
        for idx in df.index[~keep_mask]:
            add_diagnostic(diagnostic_log, 'row_excluded_empty_human_flag')

    return df.loc[keep_mask].copy()

def apply_human_sentence_selection(df, diagnostic_log=None, file_name=None, analysis_context=None):
    """
    For Human metrics, choose the sentence using the human flag:
    - flag == 1/yes/correct: use the Whisper/model sentence, because the model transcript was marked correct.
    - flag == 0/no/incorrect: use the human-corrected sentence.
    Rows with empty flags should already have been removed.
    """
    flag_col = col_name(df, 'USE_HUMAN_SENTENCE_FLAG')
    human_sentence_col = col_name(df, 'HUMAN_SENTENCE')
    whisper_sentence_col = col_name(df, 'WHISPER_SENTENCE')

    use_whisper_mask = df[flag_col].map(human_flag_uses_whisper_sentence)
    df.loc[use_whisper_mask, human_sentence_col] = df.loc[use_whisper_mask, whisper_sentence_col]

    return df

def filter_invalid_source_transcripts(df, sentence_col, sentence_col_index, diagnostic_log=None, file_name=None, analysis_context=None, source_name='source transcript'):
    """Exclude rows whose selected transcript-source sentence should not count as an utterance."""
    keep_indices = []
    for idx, value in df[sentence_col].items():
        issue = source_transcript_issue(value)
        if issue is None:
            keep_indices.append(idx)
            continue

        add_diagnostic(diagnostic_log, 'row_excluded_invalid_source_transcript')

    return df.loc[keep_indices].copy()

def log_dropped_rows(before_df, after_df, required_cols, diagnostic_log, file_name, analysis_context, function_name, reason):
    """Log rows removed by required-column filtering."""
    if diagnostic_log is None or not ENABLE_DIAGNOSTIC_LOGGING:
        return
    dropped_index = before_df.index.difference(after_df.index)
    for dropped_idx in dropped_index:
        missing_cols = [col for col in required_cols if col in before_df.columns and pd.isna(before_df.at[dropped_idx, col])]
        add_diagnostic(diagnostic_log, 'row_dropped_missing_required_value')

def prepare_transcript_source_dataframe(df, sen_col, diagnostic_log=None, file_name=None, analysis_context=None):
    """Prepare one transcript source for analysis while keeping Human and Whisper row sets source-specific."""
    start_col = col_name(df, 'START_SEC')
    end_col = col_name(df, 'END_SEC')
    speaker_col = col_name(df, 'SPEAKER')
    language_col = col_name(df, 'LANGUAGE')
    human_sentence_col = col_name(df, 'HUMAN_SENTENCE')
    whisper_sentence_col = col_name(df, 'WHISPER_SENTENCE')

    df = recover_missing_times_from_notes(df.copy(), diagnostic_log=diagnostic_log, file_name=file_name, analysis_context=analysis_context)
    df = normalize_start_end_columns(df, diagnostic_log=diagnostic_log, file_name=file_name, analysis_context=analysis_context)

    # The human flag is the inclusion gate for both Human and Whisper metrics.
    df = filter_rows_with_empty_human_flag(df, diagnostic_log=diagnostic_log, file_name=file_name, analysis_context=analysis_context)

    if sen_col == COL_IDX['HUMAN_SENTENCE']:
        df = apply_human_sentence_selection(df, diagnostic_log=diagnostic_log, file_name=file_name, analysis_context=analysis_context)
        selected_sentence_col = human_sentence_col
        selected_sentence_col_index = COL_IDX['HUMAN_SENTENCE']
        required_cols = [start_col, end_col, speaker_col, language_col]
        required_context = 'human-coded branch requires start, end, speaker, and language after timestamp recovery and human-flag filtering'
        source_name = 'Human-selected sentence'
    else:
        selected_sentence_col = whisper_sentence_col
        selected_sentence_col_index = COL_IDX['WHISPER_SENTENCE']
        required_cols = [start_col, end_col]
        required_context = 'whisper branch requires start and end after timestamp recovery and human-flag filtering'
        source_name = 'Whisper/model sentence'

    before_drop = df.copy()
    df = df.dropna(subset=required_cols)
    log_dropped_rows(before_drop, df, required_cols, diagnostic_log, file_name, analysis_context, 'prepare_transcript_source_dataframe/required_rows', required_context)

    df = filter_invalid_source_transcripts(
        df,
        selected_sentence_col,
        selected_sentence_col_index,
        diagnostic_log=diagnostic_log,
        file_name=file_name,
        analysis_context=analysis_context,
        source_name=source_name,
    )

    return df, selected_sentence_col_index

def clean_transcription(
    transcription,
    *,
    diagnostic_log=None,
    file_name=None,
    analysis_context=None,
    function_name=None,
    row_index=None,
    column_name=None,
    column_index=None,
    details=None,
):
    """Return cleaned transcript text, logging blank/numeric/NaN cells when context is provided."""
    issue = transcript_value_issue(transcription)
    if issue is not None:
        add_diagnostic(diagnostic_log, 'non_text_or_blank_transcript_cell')
        return ''

    return re.sub(r'[^a-zA-ZñÑáéíóúÁÉÍÓÚüÜ\s]', '', str(transcription))


def transcript_mlu(frame, languages=None):
    """Return overall MLU per source and speaker, using reviewed utterances."""
    if frame.shape[1] <= COL_IDX['SPEAKER']:
        raise ValueError('Transcript worksheet must have at least 15 columns.')
    metrics = {}
    for source, column in (('human', 'HUMAN_SENTENCE'), ('model', 'WHISPER_SENTENCE')):
        diagnostic = Counter()
        prepared, selected = prepare_transcript_source_dataframe(
            frame, COL_IDX[column], diagnostic_log=diagnostic, analysis_context=source)
        lang = prepared[col_name(prepared, 'LANGUAGE')]
        prepared = prepared.loc[lang.map(lambda value: language_allowed(value, languages))]
        speakers = prepared[col_name(prepared, 'SPEAKER')]
        for label, values in (('ADU', ['FEM']), ('CHI', ['CHI', 'KCHI'])):
            sentences = prepared.loc[speakers.isin(values)].iloc[:, selected]
            lengths = sentences.map(lambda sentence: len(clean_transcription(sentence).strip().split()))
            # Report zero when there are no eligible utterances.
            if not len(lengths):
                warnings.warn(f'{source}/{label}: no eligible utterances; MLU set to zero.')
            metrics[(label, source)] = float(lengths.mean()) if len(lengths) else 0.0
        if diagnostic:
            print(f'  {source} diagnostics: {dict(sorted(diagnostic.items()))}')
    return metrics


def create_mlu_workbook(sheet_name, paths):
    """Create the formatted MLU worksheet."""
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name
    regular = Font(name='Aptos Narrow', size=12)
    bold = Font(name='Aptos Narrow', size=12, bold=True)
    italic = Font(name='Aptos Narrow', size=12, italic=True)
    icc_font = Font(name='Arial', size=11, color='000000')
    yellow = PatternFill('solid', fgColor='FFFF00')
    white = PatternFill('solid', fgColor='FFFFFF')
    blue = PatternFill('solid', fgColor='0000FF')
    edge = Side(style='thin', color='000000')
    outline = Border(left=edge, right=edge, top=edge, bottom=edge)
    for addr, end, label, fill in (
            ('G1', 'L1', 'Overall MLU', blue),
            ('G2', 'I2', 'ADU', white),
            ('J2', 'L2', 'CHI', white)):
        c = ws[addr]
        c.value = label
        c.font = Font(name='Aptos Narrow', size=12, color='FFFFFF') if addr == 'G1' else regular
        c.fill = fill
        c.alignment = Alignment(horizontal='center', vertical='center')
        c.border = outline
        ws.merge_cells(f'{addr}:{end}')
    ws['A3'] = 'MLU reliability'
    ws['A3'].font = regular
    ws['A3'].alignment = Alignment(horizontal='center', vertical='center', text_rotation=90)
    ws.merge_cells(start_row=3, start_column=1, end_row=3 + len(paths), end_column=1)
    headers = ('File Name', 'Coder', 'Window Size', 'Microphone', 'Minutes',
               'Coder', 'Model', 'ICC', 'Coder', 'Model', 'ICC')
    for col, label in enumerate(headers, 2):
        c = ws.cell(3, col, label)
        c.font = bold if col <= 6 else regular
        if col in (9, 12):
            c.font, c.fill = icc_font, yellow
    for col, width in {'A': 5, 'C': 10, 'D': 15, 'E': 15, 'F': 10,
                       'G': 12, 'H': 12, 'I': 12, 'J': 12, 'K': 12, 'L': 12}.items():
        ws.column_dimensions[col].width = width
    ws.column_dimensions['B'].width = min(100, max(24, max(len(p.name) for p in paths) + 3))
    rows = []
    for row, path in enumerate(paths, 4):
        for col in range(2, 13):
            c = ws.cell(row, col)
            c.font = italic if col in (3, 4, 5) else regular
            if col in (7, 8, 10, 11):
                c.number_format = '0.00'
            elif col in (9, 12) and row == 4:
                c.font, c.fill, c.number_format = icc_font, yellow, '0.000'
        c = ws.cell(row, 2, path.name)
        c.data_type = 's'
        c.alignment = Alignment(vertical='center', wrap_text=True)
        if len(path.name) > 97:
            ws.row_dimensions[row].height = 15 * (1 + len(path.name) // 97)
        rows.append((row, path))
    return wb, rows


def transcript_workbook(input_path, out_dir, languages=None):
    if not input_path.is_dir():
        raise ValueError(f'Not an input directory: {input_path}')
    paths = sorted(
        (p for p in input_path.iterdir() if p.is_file()
         and p.suffix.lower() == '.xlsx' and not p.name.startswith(('~$', '.'))),
        key=lambda p: (p.name.casefold(), p.name),
    )
    if not paths:
        raise ValueError('No .xlsx transcript files found in the input directory.')
    output = out_dir / 'Reliability_Workbook.xlsx'
    if output.resolve().parent == input_path.resolve() or output.resolve() in [p.resolve() for p in paths]:
        raise ValueError('Choose an output directory separate from the transcript directory.')

    wb, rows = create_mlu_workbook('MLU', paths)
    ws = wb['MLU']
    pairs = {'ADU': ([], []), 'CHI': ([], [])}
    try:
        for row, path in rows:
            print(f'Processing {path.name}')
            frame = pd.read_excel(path)
            if frame.shape[1] <= COL_IDX['SPEAKER'] or any(
                    str(frame.columns[COL_IDX[key]]).strip().lower() != expected
                    for key, expected in [('START_SEC', 'start_sec'), ('END_SEC', 'end_sec'), ('WHISPER_SENTENCE', 'sentence')]):
                raise ValueError(f'{path.name}: expected annotated transcript columns B=start_sec, C=end_sec, E=sentence and at least 15 columns.')
            metrics = transcript_mlu(frame, languages)
            for label, human_col, model_col in (('ADU', 7, 8), ('CHI', 10, 11)):
                human, model = metrics[(label, 'human')], metrics[(label, 'model')]
                ws.cell(row, human_col, human)
                ws.cell(row, model_col, model)
                pairs[label][0].append(human)
                pairs[label][1].append(model)

        for label, col in (('ADU', 9), ('CHI', 12)):
            human, model = pairs[label]
            try:
                icc = absolute_agreement_icc(human, model)
            except ValueError as exc:
                warnings.warn(f'{label}: {exc} ICC left blank in workbook.')
            else:
                ws.cell(4, col, icc)
                print(f'{label} ICC: {icc:.6f}')

        out_dir.mkdir(parents=True, exist_ok=True)
        wb.save(output)
    finally:
        wb.close()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_path', type=Path, help='Directory containing annotated transcript .xlsx files.')
    parser.add_argument('--out_dir', '--out-dir', type=Path, default=Path('results/reliability/mlu'),
                        help='Output directory (default: results/reliability/mlu).')
    parser.add_argument('--languages', nargs='+', help='Filter by human-coded language (default: all).')
    args = parser.parse_args()
    try:
        output = transcript_workbook(args.input_path, args.out_dir, args.languages)
        print(f'Results saved to {output.resolve()}')
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
