import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score


# A pair contributes only when both labels appear in the comparison's mapping.
COMPARISONS = {
    "FEM vs Child": {"FEM": "FEM", "CHI": "Child", "KCHI": "Child"},
    "FEM vs KCHI": {"FEM": "FEM", "KCHI": "KCHI"},
    "FEM vs CHI vs KCHI": {"FEM": "FEM", "CHI": "CHI", "KCHI": "KCHI"},
}
SUMMARY_COLS = ["Utterances", "Target Retention (%)", "Accuracy", "Macro F1", "Cohen's kappa"]
METRIC_COLS = {"Accuracy", "Macro F1", "Cohen's kappa"}


def read_pairs(path):
    frame = pd.read_excel(path)
    human = next((c for c in frame if str(c).startswith("Speaker")), None)
    model = next((c for c in ("VTC_Speaker_Type", "ALICE_Speaker_Type") if c in frame), None)
    if human is None or model is None:
        raise ValueError(f"{path.name}: expected a 'Speaker (...)' column and a VTC or ALICE speaker column.")
    pairs = frame[[human, model]].copy()
    pairs.columns = ["Human", "Model"]
    return pairs.apply(lambda col: col.astype("string").str.strip().str.upper())


def score(pairs, mapping, labels, class_retention=False):
    mapped = pairs.apply(lambda col: col.map(mapping))
    gt_total = int(mapped["Human"].notna().sum())
    selected = mapped.dropna()
    n = len(selected)
    human, model = selected["Human"], selected["Model"]
    kappa = None
    if n and len(set(human) | set(model)) > 1:
        kappa = cohen_kappa_score(human, model, labels=labels)
    retention = {}
    if class_retention:
        for label in labels:
            label_gt = int((mapped["Human"] == label).sum())
            retention[f"{label} Retention (%)"] = int((human == label).sum()) / label_gt if label_gt else None
    metrics = {
        "Utterances": n,
        "Target Retention (%)": n / gt_total if gt_total else None,
        **retention,
        "Accuracy": accuracy_score(human, model) if n else None,
        "Macro F1": f1_score(human, model, labels=labels, average="macro", zero_division=0) if n else None,
        "Cohen's kappa": kappa,
    }
    return selected, metrics


def draw_matrix(pairs, labels, title, output):
    counts = confusion_matrix(pairs["Human"], pairs["Model"], labels=labels) if len(pairs) else np.zeros((len(labels), len(labels)), dtype=int)
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)
    fig, ax = plt.subplots(figsize=(5.6, 4.5), constrained_layout=True)
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels,
           yticklabels=labels, xlabel="Model label", ylabel="Human label",
           title=f"{title} (N = {len(pairs):,})")
    for i, j in np.ndindex(counts.shape):
        pct = f"{shares[i, j]:.1%}" if totals[i, 0] else "N/A"
        ax.text(j, i, f"{counts[i, j]:,}\n({pct})", ha="center", va="center",
                color="white" if shares[i, j] > 0.55 else "black")
    fig.savefig(output, dpi=300)
    plt.close(fig)


def evaluate(folder, out_dir, class_retention=False):
    workbook = out_dir / "speaker_classification_results.xlsx"
    files = sorted(
        p for p in folder.glob("*.xlsx")
        if not p.name.startswith(("~$", "._")) and p.resolve() != workbook.resolve()
    )
    if not files:
        raise ValueError(f"No annotation workbooks found in {folder}.")
    inputs = {p.name: read_pairs(p) for p in files}
    all_pairs = pd.concat(inputs.values(), ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    details, summary = {}, []
    for name, mapping in COMPARISONS.items():
        labels = list(dict.fromkeys(mapping.values()))
        rows = []
        for filename, pairs in inputs.items():
            _, metrics = score(pairs, mapping, labels, class_retention)
            rows.append({"File": filename, **metrics})
        pooled, overall = score(all_pairs, mapping, labels, class_retention)
        rows.append({"File": "OVERALL", **overall})
        details[name] = pd.DataFrame(rows)
        summary.append({"Comparison": name, **{c: overall[c] for c in SUMMARY_COLS}})
        draw_matrix(pooled, labels, name, out_dir / (name.replace(" ", "_") + "_CM_VTC1.png"))

    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for name, table in {"Overall": pd.DataFrame(summary), **details}.items():
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "B2"
            for column in sheet.columns:
                header = column[0]
                sheet.column_dimensions[header.column_letter].width = max(15, max(len(str(c.value or "")) for c in column) + 2)
                for cell in column[1:]:
                    if header.value in METRIC_COLS:
                        cell.number_format = "0.0000"
                    elif str(header.value).endswith("Retention (%)"):
                        cell.number_format = "0.0%"
                    elif header.value == "Utterances":
                        cell.number_format = "#,##0"
    print(f"Saved {workbook} and three confusion matrices.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate VTC/ALICE speaker classification reliability.")
    parser.add_argument("folder_path", type=Path, help="Folder containing paired annotation .xlsx files.")
    parser.add_argument("--out_dir", type=Path, default=Path("."), help="Output directory (default: current directory).")
    parser.add_argument("--class_retention", action="store_true", help="Include per-class retention columns on comparison sheets.")
    args = parser.parse_args()
    try:
        evaluate(args.folder_path, args.out_dir, args.class_retention)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
