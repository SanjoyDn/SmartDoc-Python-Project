"""
Root-cause analysis utilities for MTSamples dataset, with keyword-filtered analysis.

This mirrors the logic in scripts/generate_rootcause_report.py but returns JSON-friendly data
for use in API responses and UI.

Usage (internal):
    from app.utils.rootcause import analyze_keyword_rootcause
    result = analyze_keyword_rootcause("chest pain")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from functools import lru_cache
import re

import pandas as pd
import numpy as np


_PROJECT_ROOT = Path(__file__).resolve().parents[3]  # points to python-project/
DATA_PATH = _PROJECT_ROOT / "data" / "mtsamples.csv"


def normalize_header(name: str) -> str:
    return re.sub(r"\s+", "_", name.strip().lower())


def detect_text_and_label_cols(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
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
    return text_col, label_col


def percent(n: int, d: int) -> float:
    if d == 0:
        return 0.0
    return round(n / d * 100.0, 2)


def gini_coefficient(counts: np.ndarray) -> float:
    # Gini for distribution imbalance (0: equal, 1: fully imbalanced)
    if counts.size == 0:
        return 0.0
    sorted_counts = np.sort(counts)
    n = counts.size
    cum = np.cumsum(sorted_counts)
    gini = (n + 1 - 2 * (cum.sum() / (cum[-1] if cum[-1] != 0 else 1))) / n
    return float(gini)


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
        if re.search(rf"\b{re.escape(t)}\b", tx):
            return True
    return False


@lru_cache(maxsize=1)
def _load_csv_cached() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"MTSamples CSV not found at {DATA_PATH}")
    last_exc: Optional[Exception] = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(DATA_PATH, encoding=enc)
        except Exception as e:
            last_exc = e
            continue
    raise RuntimeError(f"Failed to read CSV at {DATA_PATH}: {last_exc}")


def _df_to_records_limited(df: pd.DataFrame, limit: int = 100) -> List[Dict[str, Any]]:
    if df is None:
        return []
    if len(df) > limit:
        df = df.head(limit)
    return df.to_dict(orient="records")


def analyze_keyword_rootcause(keyword: str) -> Dict[str, Any]:
    """
    Analyze root causes on rows where the transcript contains the keyword (case-insensitive).
    Returns a JSON-serializable dict with root causes, suggestions, and supporting stats/tables.
    """
    df = _load_csv_cached().copy()
    n_total = int(df.shape[0])

    text_col, label_col = detect_text_and_label_cols(df)
    if text_col is None or label_col is None:
        return {
            "error": "Could not detect text/label columns",
            "columns": list(df.columns),
            "n_total": n_total,
        }

    # Sanitize and strip
    df[text_col] = df[text_col].astype(str).str.strip()
    df[label_col] = df[label_col].astype(str).str.strip()

    kw = (keyword or "").strip()
    if not kw:
        # If no keyword, consider the entire dataset as filtered
        mask = df[text_col].str.len() > 0
    else:
        mask = df[text_col].str.contains(kw, case=False, na=False)

    fdf = df.loc[mask].copy()
    n_filtered = int(fdf.shape[0])

    # Missingness on filtered
    missing_table = fdf.isna().sum()
    missing_df = pd.DataFrame({
        "column": missing_table.index,
        "missing_count": missing_table.values,
        "missing_pct": (missing_table.values / max(n_filtered, 1) * 100.0).round(2)
    }).sort_values(by=["missing_pct", "missing_count"], ascending=False)

    # Empties in filtered
    empty_text_count = int(((fdf[text_col] == "") | fdf[text_col].isna()).sum())
    empty_label_count = int(((fdf[label_col] == "") | fdf[label_col].isna()).sum())

    # Duplicates (within filtered set)
    dup_all_count = int(fdf.duplicated().sum())
    dup_text_count = int(fdf.duplicated(subset=[text_col]).sum())
    dup_text_label_count = int(fdf.duplicated(subset=[text_col, label_col]).sum())

    dup_all = {"count": dup_all_count, "pct": percent(dup_all_count, n_filtered)}
    dup_text = {"count": dup_text_count, "pct": percent(dup_text_count, n_filtered)}
    dup_text_label = {"count": dup_text_label_count, "pct": percent(dup_text_label_count, n_filtered)}

    # Label distribution in filtered
    if n_filtered > 0:
        label_counts = fdf[label_col].value_counts(dropna=False)
        label_pct = (label_counts / n_filtered * 100.0).round(2)
        label_stats = pd.DataFrame({
            "label": label_counts.index.astype(str),
            "count": label_counts.values.astype(int),
            "pct": label_pct.values
        }).sort_values(by="count", ascending=False)
        counts_arr = label_counts.values.astype(float)
        top_class = label_stats.iloc[0]["label"] if len(label_stats) else ""
        top_share = float(label_stats.iloc[0]["pct"]) if len(label_stats) else 0.0
        gini = round(gini_coefficient(counts_arr), 4) if counts_arr.size else 0.0
    else:
        label_stats = pd.DataFrame(columns=["label", "count", "pct"])
        top_class, top_share, gini = "", 0.0, 0.0

    # Length stats in filtered
    if n_filtered > 0:
        char_len = fdf[text_col].astype(str).str.len()
        word_len = fdf[text_col].astype(str).str.split().apply(len)
        length_stats = pd.DataFrame({
            "metric": ["char_min", "char_p25", "char_median", "char_p75", "char_max",
                       "word_min", "word_p25", "word_median", "word_p75", "word_max"],
            "value": [
                int(char_len.min()), int(char_len.quantile(0.25)), int(char_len.quantile(0.5)),
                int(char_len.quantile(0.75)), int(char_len.max()),
                int(word_len.min()), int(word_len.quantile(0.25)), int(word_len.quantile(0.5)),
                int(word_len.quantile(0.75)), int(word_len.max()),
            ]
        })
        short_word_threshold = 15
        long_word_threshold = 400
        very_short_pct = percent(int((word_len <= short_word_threshold).sum()), n_filtered)
        very_long_pct = percent(int((word_len >= long_word_threshold).sum()), n_filtered)
    else:
        length_stats = pd.DataFrame(columns=["metric", "value"])
        very_short_pct = 0.0
        very_long_pct = 0.0

    # Naive leakage in filtered
    if n_filtered > 0:
        leakage_flags = fdf.apply(lambda r: label_in_text_heuristic(str(r[text_col]), str(r[label_col])), axis=1)
        leakage_overall_pct = percent(int(leakage_flags.sum()), n_filtered)
        leak_by_label = fdf.assign(_leak=leakage_flags).groupby(label_col)["_leak"].agg(["mean", "count"]).reset_index()
        leak_by_label["leakage_pct"] = (leak_by_label["mean"] * 100.0).round(2)
        leak_by_label = leak_by_label.rename(columns={label_col: "label", "count": "n"})
        leak_by_label = leak_by_label.sort_values(by="leakage_pct", ascending=False)[["label", "n", "leakage_pct"]]
    else:
        leakage_overall_pct = 0.0
        leak_by_label = pd.DataFrame(columns=["label", "n", "leakage_pct"])

    # Root cause heuristics and suggestions (on filtered view)
    root_causes: List[str] = []
    suggestions: List[str] = []

    if empty_text_count > 0 or empty_label_count > 0:
        root_causes.append(f"Missing/empty fields in filtered set: text={empty_text_count}, label={empty_label_count}")
        suggestions.append("Drop rows with missing/empty text or label; verify CSV export and encoding issues.")

    if dup_text_count > 0:
        root_causes.append(f"Duplicate texts within filtered set: {dup_text_count} rows ({dup_text['pct']}%)")
        suggestions.append("Deduplicate on text (or text+label) to reduce training leakage and bias.")

    if top_share >= 30 or gini >= 0.5:
        root_causes.append(f"Class imbalance in filtered set: top class '{top_class}' at {round(top_share, 2)}%, Gini={gini}")
        suggestions.append("Consider class-balanced sampling, class weights, or grouping rare labels.")

    if very_short_pct >= 5:
        root_causes.append(f"Very short texts common: {very_short_pct}% have ≤ 15 words")
        suggestions.append("Filter extremely short notes or handle them with dedicated rules/templates.")

    if very_long_pct >= 5:
        root_causes.append(f"Very long texts common: {very_long_pct}% have ≥ 400 words")
        suggestions.append("Ensure consistent max sequence length; consider chunking long notes.")

    if leakage_overall_pct >= 5:
        root_causes.append(f"Potential target leakage in filtered set: {leakage_overall_pct}% include label terms")
        suggestions.append("Mask explicit specialty mentions during training/feature extraction.")

    # Assemble response
    resp: Dict[str, Any] = {
        "keyword": kw,
        "n_total": n_total,
        "n_filtered": n_filtered,
        "text_col": text_col,
        "label_col": label_col,
        "root_causes": root_causes,
        "suggestions": suggestions,
        "stats": {
            "duplicates": {
                "all": dup_all,
                "text": dup_text,
                "text_label": dup_text_label,
            },
            "imbalance": {
                "top_class": top_class,
                "top_share": round(top_share, 2),
                "gini": gini,
                "n_classes": int(label_stats.shape[0]) if n_filtered > 0 else 0,
            },
            "length": {
                "very_short_pct": very_short_pct,
                "very_long_pct": very_long_pct,
            },
            "leakage_overall_pct": leakage_overall_pct,
        },
        "tables": {
            "missingness": _df_to_records_limited(missing_df, limit=100),
            "label_stats": _df_to_records_limited(label_stats, limit=200),
            "leakage_by_label": _df_to_records_limited(leak_by_label, limit=100),
            # Provide a few sample examples
            "examples": _df_to_records_limited(
                fdf[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"}) if n_filtered > 0 else pd.DataFrame(columns=["text", "label"]),
                limit=15
            ),
        },
    }
    return resp
