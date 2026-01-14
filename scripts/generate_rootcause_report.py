#!/usr/bin/env python3
"""
Generate a data-quality root-cause HTML report for the MTSamples dataset.

Focus areas:
- Column detection (text + label)
- Missingness and empties
- Duplicates (whole row, text-only, text+label)
- Label distribution, imbalance metrics, tail labels
- Text length stats (chars/words), outliers (too short/too long)
- Naive target leakage heuristics (label tokens or full label found in text)
- Optional fields (keywords/description) quick checks if present

Usage:
  python python-project/scripts/generate_rootcause_report.py \
      --data-path python-project/data/mtsamples.csv \
      --out-dir python-project/reports

Dependencies: pandas (listed in backend/requirements.txt). No heavy plotting libs required.
"""

import argparse
import os
import re
import sys
import html
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import pandas as pd
import numpy as np


DEFAULT_DATA_PATH = Path("python-project/data/mtsamples.csv")
DEFAULT_OUT_DIR = Path("python-project/reports")


def log(msg: str):
    print(f"[rootcause] {msg}", flush=True)


def normalize_header(name: str) -> str:
    return re.sub(r"\s+", "_", name.strip().lower())


def detect_text_and_label_cols(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Dict[str, str]]:
    # Map original -> normalized
    norm_map = {c: normalize_header(c) for c in df.columns}
    # Candidate sets
    text_candidates = {"transcription", "text", "note", "notes", "content", "report"}
    label_candidates = {"medical_specialty", "specialty", "category", "label"}

    text_col = None
    label_col = None
    for orig, norm in norm_map.items():
        if text_col is None and norm in text_candidates:
            text_col = orig
        if label_col is None and norm in label_candidates:
            label_col = orig
    return text_col, label_col, norm_map


def compute_missingness(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    total = len(df)
    out = pd.DataFrame({
        "column": miss.index,
        "missing_count": miss.values,
        "missing_pct": (miss.values / total * 100.0).round(2)
    }).sort_values(by=["missing_pct", "missing_count"], ascending=False)
    return out


def gini_coefficient(counts: np.ndarray) -> float:
    # Gini for distribution imbalance (0: equal, 1: fully imbalanced)
    if counts.size == 0:
        return 0.0
    sorted_counts = np.sort(counts)
    n = counts.size
    cum = np.cumsum(sorted_counts)
    gini = (n + 1 - 2 * (cum.sum() / cum[-1])) / n
    return float(gini)


def safe_to_html_table(df: pd.DataFrame, index: bool = False, max_rows: int = 50) -> str:
    if df is None:
        return ""
    if len(df) > max_rows:
        df = df.head(max_rows)
    return df.to_html(index=index, escape=True, border=0, classes="table")


def char_len_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.len()


def word_len_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.split().apply(len)


def label_in_text_heuristic(text: str, label: str) -> bool:
    if not isinstance(text, str) or not isinstance(label, str):
        return False
    tx = text.lower()
    lb = label.lower().strip()
    if not lb:
        return False
    # Full label phrase present
    if lb in tx and len(lb) >= 5:
        return True
    # Token overlap heuristic with word boundaries
    tokens = [t for t in re.findall(r"[a-z]+", lb) if len(t) >= 5]
    if not tokens:
        tokens = [t for t in re.findall(r"[a-z]+", lb) if len(t) >= 3]
    for t in tokens:
        if re.search(rf"\\b{re.escape(t)}\\b", tx):
            return True
    return False


def percent(n: int, d: int) -> float:
    if d == 0:
        return 0.0
    return round(n / d * 100.0, 2)


def generate_html_report(context: Dict[str, Any]) -> str:
    # Pull variables
    title = context["title"]
    generated_at = context["generated_at"]
    dataset_path = context["dataset_path"]
    n_rows = context["n_rows"]
    n_cols = context["n_cols"]
    columns = context["columns"]
    text_col = context["text_col"]
    label_col = context["label_col"]
    missing_table = context["missing_table"]
    dup_all = context["dup_all"]
    dup_text = context["dup_text"]
    dup_text_label = context["dup_text_label"]
    label_stats = context["label_stats"]
    tail_labels = context["tail_labels"]
    imbalance = context["imbalance"]
    length_stats = context["length_stats"]
    leakage_overall_pct = context["leakage_overall_pct"]
    leakage_by_label = context["leakage_by_label"]
    sample_examples = context["sample_examples"]
    root_causes = context["root_causes"]
    suggestions = context["suggestions"]
    optional_notes = context["optional_notes"]

    style = """
    <style>
      body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, 'Helvetica Neue', Arial, sans-serif; margin: 24px; color: #1f2937; }
      h1 { font-size: 28px; margin-bottom: 4px; }
      h2 { margin-top: 32px; border-bottom: 1px solid #e5e7eb; padding-bottom: 4px; }
      .muted { color: #6b7280; }
      .badge { display: inline-block; padding: 2px 8px; border-radius: 16px; font-size: 12px; background: #eef2ff; color: #3730a3; margin-left: 8px; }
      .section { margin-top: 18px; }
      .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }
      .card { border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; background: #fff; }
      .table { border-collapse: collapse; width: 100%; }
      .table th, .table td { border-bottom: 1px solid #f3f4f6; text-align: left; padding: 8px; vertical-align: top; }
      .kpi { font-size: 20px; font-weight: 600; }
      code { background: #f3f4f6; padding: 1px 4px; border-radius: 4px; }
      ul { padding-left: 18px; }
      .good { color: #065f46; }
      .warn { color: #92400e; }
      .bad  { color: #991b1b; }
      .small { font-size: 12px; }
      .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', monospace; }
      .pre { white-space: pre-wrap; }
    </style>
    """

    def list_items_html(items):
        if not items:
            return "<p class='muted small'>None detected.</p>"
        lis = "".join(f"<li>{html.escape(item)}</li>" for item in items)
        return f"<ul>{lis}</ul>"

    html_parts = []
    html_parts.append(f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>{style}</head><body>")
    html_parts.append(f"<h1>{html.escape(title)}</h1>")
    html_parts.append(f"<div class='muted small'>Generated at {html.escape(generated_at)} • Source: <code>{html.escape(str(dataset_path))}</code></div>")

    # Summary KPIs
    html_parts.append("<div class='section grid'>")
    html_parts.append(f"<div class='card'><div class='kpi'>{n_rows:,}</div><div class='muted'>Rows</div></div>")
    html_parts.append(f"<div class='card'><div class='kpi'>{n_cols:,}</div><div class='muted'>Columns</div></div>")
    html_parts.append(f"<div class='card'><div class='kpi'>{html.escape(text_col or 'Not found')}</div><div class='muted'>Detected text column</div></div>")
    html_parts.append(f"<div class='card'><div class='kpi'>{html.escape(label_col or 'Not found')}</div><div class='muted'>Detected label column</div></div>")
    html_parts.append("</div>")

    # Root causes detected
    html_parts.append("<h2>Detected Root Causes</h2>")
    html_parts.append(list_items_html(root_causes))

    # Suggestions
    html_parts.append("<h2>Suggested Remediations</h2>")
    html_parts.append(list_items_html(suggestions))

    # Columns
    html_parts.append("<h2>Columns</h2>")
    col_table = pd.DataFrame({"column": columns})
    html_parts.append(safe_to_html_table(col_table, index=False, max_rows=200))

    # Missingness
    html_parts.append("<h2>Missingness</h2>")
    html_parts.append(safe_to_html_table(missing_table, index=False))

    # Duplicates
    html_parts.append("<h2>Duplicates</h2>")
    html_parts.append("<div class='grid'>")
    html_parts.append(f"<div class='card'><div class='kpi'>{dup_all['count']:,}</div><div class='muted'>Duplicate rows (all columns)</div><div class='small muted'>{dup_all['pct']}% of dataset</div></div>")
    html_parts.append(f"<div class='card'><div class='kpi'>{dup_text['count']:,}</div><div class='muted'>Duplicate texts</div><div class='small muted'>{dup_text['pct']}% of dataset</div></div>")
    html_parts.append(f"<div class='card'><div class='kpi'>{dup_text_label['count']:,}</div><div class='muted'>Duplicate (text+label)</div><div class='small muted'>{dup_text_label['pct']}% of dataset</div></div>")
    html_parts.append("</div>")

    # Label distribution
    html_parts.append("<h2>Label Distribution & Imbalance</h2>")
    html_parts.append(safe_to_html_table(label_stats, index=False, max_rows=200))
    html_parts.append("<div class='grid'>")
    html_parts.append(f"<div class='card'><div class='kpi'>{imbalance['n_classes']:,}</div><div class='muted'>Classes</div></div>")
    html_parts.append(f"<div class='card'><div class='kpi'>{imbalance['top_share']}%</div><div class='muted'>Top class share</div></div>")
    html_parts.append(f"<div class='card'><div class='kpi'>{imbalance['gini']}</div><div class='muted'>Gini imbalance</div></div>")
    html_parts.append(f"<div class='card'><div class='kpi'>{imbalance['tail_count']:,}</div><div class='muted'>Tail labels (≤ threshold)</div><div class='small muted'>Cumulative share: {imbalance['tail_share']}%</div></div>")
    html_parts.append("</div>")

    html_parts.append("<h3>Tail Labels (≤ threshold)</h3>")
    html_parts.append(safe_to_html_table(tail_labels, index=False, max_rows=200))

    # Length analysis
    html_parts.append("<h2>Text Length Analysis</h2>")
    html_parts.append(safe_to_html_table(length_stats, index=False))

    # Leakage
    html_parts.append("<h2>Naive Target Leakage Heuristics</h2>")
    html_parts.append(f"<p>Rows where label appears in text (full phrase or tokens): <strong>{leakage_overall_pct}%</strong></p>")
    html_parts.append("<h3>Leakage by Label (top 25 by leakage rate)</h3>")
    html_parts.append(safe_to_html_table(leakage_by_label, index=False, max_rows=25))

    # Examples
    html_parts.append("<h2>Sample Rows</h2>")
    html_parts.append(safe_to_html_table(sample_examples, index=False, max_rows=15))

    # Optional notes
    if optional_notes:
        html_parts.append("<h2>Notes</h2>")
        html_parts.append(f"<p class='muted small'>{html.escape(optional_notes)}</p>")

    html_parts.append("</body></html>")
    return "".join(html_parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", type=str, default=str(DEFAULT_DATA_PATH), help="Path to mtsamples.csv")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Directory to write HTML report")
    ap.add_argument("--tail-threshold", type=int, default=20, help="Max freq to consider a label as tail")
    ap.add_argument("--short-word-threshold", type=int, default=15, help="Texts with word count <= this are considered very short")
    ap.add_argument("--long-word-threshold", type=int, default=400, help="Texts with word count >= this are considered very long")
    args = ap.parse_args()

    data_path = Path(args.data_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        log(f"Dataset not found: {data_path}")
        sys.exit(1)

    # Load dataset with robust encoding fallback
    df = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(data_path, encoding=enc)
            break
        except Exception:
            continue
    if df is None:
        log("Failed to read CSV with common encodings (utf-8/utf-8-sig/latin-1).")
        sys.exit(1)

    n_rows, n_cols = df.shape
    log(f"Loaded dataset shape: {n_rows} x {n_cols}")

    text_col, label_col, _ = detect_text_and_label_cols(df)
    if text_col is None or label_col is None:
        log(f"Could not detect text/label columns. Columns present: {list(df.columns)}")
        sys.exit(1)

    # Trim whitespace
    df[text_col] = df[text_col].astype(str).str.strip()
    df[label_col] = df[label_col].astype(str).str.strip()

    # Missingness
    missing_table = compute_missingness(df)

    # Empties for text/label after strip
    empty_text = (df[text_col] == "") | df[text_col].isna()
    empty_label = (df[label_col] == "") | df[label_col].isna()
    empty_text_count = int(empty_text.sum())
    empty_label_count = int(empty_label.sum())

    # Duplicates
    dup_all_count = int(df.duplicated().sum())
    dup_text_count = int(df.duplicated(subset=[text_col]).sum())
    dup_text_label_count = int(df.duplicated(subset=[text_col, label_col]).sum())

    dup_all = {"count": dup_all_count, "pct": percent(dup_all_count, n_rows)}
    dup_text = {"count": dup_text_count, "pct": percent(dup_text_count, n_rows)}
    dup_text_label = {"count": dup_text_label_count, "pct": percent(dup_text_label_count, n_rows)}

    # Label distribution
    label_counts = df[label_col].value_counts(dropna=False)
    label_pct = (label_counts / n_rows * 100.0).round(2)
    label_stats = pd.DataFrame({
        "label": label_counts.index.astype(str),
        "count": label_counts.values.astype(int),
        "pct": label_pct.values
    })
    label_stats = label_stats.sort_values(by="count", ascending=False)

    # Imbalance metrics
    counts_arr = label_counts.values.astype(float)
    top_class = label_stats.iloc[0]["label"] if len(label_stats) else ""
    top_share = float(label_stats.iloc[0]["pct"]) if len(label_stats) else 0.0
    gini = round(gini_coefficient(counts_arr), 4) if counts_arr.size else 0.0
    tail = label_stats[label_stats["count"] <= int(args.tail_threshold)]
    tail_count = int(tail.shape[0])
    tail_share = round(float(tail["pct"].sum()), 2)

    imbalance = {
        "n_classes": int(label_stats.shape[0]),
        "top_class": str(top_class),
        "top_share": round(top_share, 2),
        "gini": gini,
        "tail_count": tail_count,
        "tail_share": tail_share
    }

    # Length stats
    char_len = char_len_series(df[text_col])
    word_len = word_len_series(df[text_col])
    length_stats = pd.DataFrame({
        "metric": ["char_min", "char_p25", "char_median", "char_p75", "char_max",
                   "word_min", "word_p25", "word_median", "word_p75", "word_max",
                   "very_short_pct", "very_long_pct"],
        "value": [
            int(char_len.min()), int(char_len.quantile(0.25)), int(char_len.quantile(0.5)),
            int(char_len.quantile(0.75)), int(char_len.max()),
            int(word_len.min()), int(word_len.quantile(0.25)), int(word_len.quantile(0.5)),
            int(word_len.quantile(0.75)), int(word_len.max()),
            percent(int((word_len <= int(args.short_word_threshold)).sum()), n_rows),
            percent(int((word_len >= int(args.long_word_threshold)).sum()), n_rows),
        ]
    })

    # Naive leakage heuristics
    leakage_flags = df.apply(lambda r: label_in_text_heuristic(str(r[text_col]), str(r[label_col])), axis=1)
    leakage_overall_pct = percent(int(leakage_flags.sum()), n_rows)

    leak_by_label = df.assign(_leak=leakage_flags).groupby(label_col)["_leak"].agg(["mean", "count"]).reset_index()
    leak_by_label["leakage_pct"] = (leak_by_label["mean"] * 100.0).round(2)
    leak_by_label = leak_by_label.rename(columns={label_col: "label", "count": "n"})
    leak_by_label = leak_by_label.sort_values(by="leakage_pct", ascending=False)[["label", "n", "leakage_pct"]]

    # Tail labels table
    tail_labels = tail[["label", "count", "pct"]].reset_index(drop=True)

    # Sample examples (trimmed)
    examples = df[[text_col, label_col]].dropna().copy()
    def trim(s: str, n=400) -> str:
        s = str(s)
        if len(s) <= n:
            return s
        return s[:n] + " ..."
    if examples.shape[0] > 0:
        examples[text_col] = examples[text_col].apply(lambda s: trim(s, 400))
        sample_examples = examples.sample(n=min(15, examples.shape[0]), random_state=42).rename(
            columns={text_col: "text", label_col: "label"}
        )
    else:
        sample_examples = pd.DataFrame(columns=["text", "label"])

    # Root cause heuristics and suggestions
    root_causes = []
    suggestions = []

    if empty_text_count > 0 or empty_label_count > 0:
        root_causes.append(f"Missing/empty fields: text={empty_text_count}, label={empty_label_count}")
        suggestions.append("Drop rows with missing/empty text or label; verify CSV export and encoding issues.")

    if dup_text_count > 0:
        root_causes.append(f"Duplicate texts present: {dup_text_count} rows ({dup_text['pct']}%)")
        suggestions.append("Deduplicate on text (or text+label) to reduce training leakage and bias.")

    if imbalance["top_share"] >= 30 or imbalance["gini"] >= 0.5:
        root_causes.append(f"Class imbalance: top class '{imbalance['top_class']}' at {imbalance['top_share']}%, Gini={imbalance['gini']}")
        suggestions.append("Consider class-balanced sampling, class weights, or data augmentation for minority classes.")

    if tail_count > 0:
        root_causes.append(f"Long-tail labels: {tail_count} labels with ≤ {args.tail_threshold} samples (cumulative {tail_share}%)")
        suggestions.append("Merge ultra-rare labels to parent categories or collect more samples; consider hierarchical labels.")

    short_pct = float(length_stats[length_stats["metric"] == "very_short_pct"]["value"].iloc[0])
    if short_pct >= 5:
        root_causes.append(f"Very short texts: {short_pct}% have ≤ {args.short_word_threshold} words")
        suggestions.append("Filter extremely short notes or handle them with dedicated rules/templates.")

    long_pct = float(length_stats[length_stats["metric"] == "very_long_pct"]["value"].iloc[0])
    if long_pct >= 5:
        root_causes.append(f"Very long texts: {long_pct}% have ≥ {args.long_word_threshold} words (potential truncation/processing issues)")
        suggestions.append("Ensure consistent max sequence length; consider chunking long notes.")

    if leakage_overall_pct >= 5:
        root_causes.append(f"Potential target leakage: {leakage_overall_pct}% of rows include label terms in text")
        suggestions.append("Remove explicit specialty mentions from text or mask them during training/feature extraction.")

    # Optional notes regarding extra fields
    optional_notes = ""
    normalized_cols = {normalize_header(c): c for c in df.columns}
    if "keywords" in normalized_cols:
        opt = normalized_cols["keywords"]
        non_empty_kw = int(df[opt].astype(str).str.strip().ne("").sum())
        optional_notes += f"'keywords' column present; non-empty rows: {non_empty_kw}/{n_rows}. "
    if "description" in normalized_cols:
        opt = normalized_cols["description"]
        non_empty_desc = int(df[opt].astype(str).str.strip().ne("").sum())
        optional_notes += f"'description' column present; non-empty rows: {non_empty_desc}/{n_rows}. "

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    context = {
        "title": "MTSamples Data Quality Root-Cause Report",
        "generated_at": generated_at,
        "dataset_path": data_path,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "columns": list(df.columns),
        "text_col": text_col,
        "label_col": label_col,
        "missing_table": missing_table,
        "dup_all": dup_all,
        "dup_text": dup_text,
        "dup_text_label": dup_text_label,
        "label_stats": label_stats,
        "tail_labels": tail_labels,
        "imbalance": imbalance,
        "length_stats": length_stats,
        "leakage_overall_pct": leakage_overall_pct,
        "leakage_by_label": leak_by_label,
        "sample_examples": sample_examples,
        "root_causes": root_causes,
        "suggestions": suggestions,
        "optional_notes": optional_notes.strip(),
    }

    html_report = generate_html_report(context)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"rootcause_report_{ts}.html"
    out_path.write_text(html_report, encoding="utf-8")
    log(f"Wrote report -> {out_path}")
    print(str(out_path))


if __name__ == "__main__":
    main()
