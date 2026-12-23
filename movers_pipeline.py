#!/usr/bin/env python3
"""MOVERS dataset loader, quality check and exploratory affect analysis.

The script reads the participant CSV files in a streaming/chunked way so that the
full ~13 GB release can be processed on a normal laptop. It produces:

  outputs/participant_summary.csv
  outputs/segment_features.csv
  outputs/quality_summary.csv
  outputs/undocumented_columns.csv
  outputs/correlations_pooled.csv
  outputs/correlations_segment_level.csv
  outputs/contrasts.csv
  outputs/quadrant_means.csv
  outputs/figures/*.png
  outputs/analysis_summary.json
  outputs/movers_overview_report.html

Usage:
  python3 movers_pipeline.py --data-dir /path/to/dataset --out-dir ./outputs
  python3 movers_pipeline.py --limit-participants 2   # quick test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_DATA_DIR = Path("MOVERS_data_1.0.0")  # override with --data-dir

WANTED_COLUMNS = [
    "timestamp_1",
    "stim_type",
    "duration",
    "source_stimuli_name",
    "et_pupil_left",
    "et_pupil_right",
    "gsr_conductance_cal",
    "gsr_raw_stream",
    "gsr_phasic",
    "heart_rate_ppg_alg",
    "valence",
    "joy",
    "sadness",
    "anger",
    "fear",
    "engagement",
    "confusion",
]

FEATURE_META = {
    "pupil_avg": ("mean of left/right pupil diameter (valid positive samples)", "Pupil", "left/right pupil averaged; -1 sentinels removed; no luminance correction"),
    "gsr_conductance": ("calibrated GSR conductance from wearable stream", "GSR", "primary electrodermal measure"),
    "gsr_phasic": ("phasic GSR component from iMotions preprocessing", "GSR", "EDA phasic response"),
    "heart_rate": ("PPG-derived heart rate", "Cardiovascular", "values outside 30-220 bpm removed"),
    "fer_valence": ("AFFDEX facial valence score", "FER", "-100..100 scale; facial-affect output, not self-report"),
    "fer_joy": ("AFFDEX joy score", "FER", "0..100 scale"),
    "fer_sadness": ("AFFDEX sadness score", "FER", "0..100 scale"),
    "fer_anger": ("AFFDEX anger score", "FER", "0..100 scale"),
    "fer_fear": ("AFFDEX fear score", "FER", "0..100 scale"),
    "fer_engagement": ("AFFDEX engagement score", "FER", "0..100 scale"),
    "fer_confusion": ("AFFDEX confusion score", "FER", "0..100 scale"),
}

CHUNK_ROWS = 200_000


def read_dictionary(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / "participant_data_dictionary.csv")


def context_for_eventsource(header: list[str], idx: int) -> str:
    """Resolve repeated EventSource columns by the block that follows them."""
    nxt = ""
    for j in range(idx + 1, min(len(header), idx + 7)):
        if header[j] != "EventSource":
            nxt = header[j]
            break
    if nxt == "SlideEvent":
        return "event_source_1"
    if nxt.startswith("ET_"):
        return "event_source_4"
    if nxt == "Preprocessed GSR":
        return "event_source_5"
    if nxt == "GSR Raw":
        return "event_source_6"
    if nxt == "SampleNumber":
        after = ""
        for j in range(idx + 2, min(len(header), idx + 8)):
            if header[j] != "EventSource":
                after = header[j]
                break
        if after in ("Anger", "Contempt", "Disgust"):
            return "event_source_2"
        if after in ("width", "height", "feature id_1"):
            return "event_source_3"
        if after.startswith("Timestamp RAW"):
            return "event_source_7"
    return f"event_source_unknown_{idx}"


def context_for_samplenum(header: list[str], idx: int) -> str:
    prev = header[idx - 1] if idx > 0 else ""
    nxt = header[idx + 1] if idx + 1 < len(header) else ""
    if prev == "SourceStimuliName" or nxt in ("Anger", "Contempt", "Disgust"):
        return "sample_number_fer"
    if nxt in ("width", "height", "feature id_1"):
        return "sample_number_landmarks"
    if nxt.startswith("Timestamp RAW"):
        return "sample_number_wearable"
    return f"sample_number_unknown_{idx}"


def standardize_columns(header: list[str], dictionary: pd.DataFrame) -> list[str]:
    raw_to_rec = dict(zip(dictionary["raw_column_name"], dictionary["recommended_name"]))
    out = []
    for idx, raw in enumerate(header):
        if raw == "EventSource":
            out.append(context_for_eventsource(header, idx))
        elif raw == "SampleNumber":
            out.append(context_for_samplenum(header, idx))
        else:
            out.append(raw_to_rec.get(raw, raw))
    # Deduplicate any remaining duplicate names while preserving order.
    seen = Counter()
    final = []
    for name in out:
        seen[name] += 1
        final.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return final


def scan_header(path: Path):
    """Return header row index, raw header, and file-level metadata."""
    metadata = {}
    header_idx = None
    header = []
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        for i, row in enumerate(reader):
            if not row:
                continue
            first = row[0].strip().lstrip("\ufeff")
            if first == "Row":
                header_idx = i
                header = [c.strip().lstrip("\ufeff") for c in row]
                break
            if first.startswith("#") and len(row) > 1:
                metadata[first.lstrip("#").strip()] = row[1].strip()
    if header_idx is None:
        raise ValueError(f"No 'Row' header found in {path}")
    return header_idx, header, metadata


def iter_participant_chunks(path: Path, dictionary: pd.DataFrame, usecols=None,
                            chunksize: int = CHUNK_ROWS):
    """Yield standardised chunks from one participant file."""
    header_idx, header, metadata = scan_header(path)
    std = standardize_columns(header, dictionary)
    if usecols:
        wanted = set(usecols)
        idx = [i for i, name in enumerate(std) if name in wanted]
    else:
        idx = list(range(len(std)))
    reader = pd.read_csv(
        path,
        skiprows=header_idx,
        usecols=idx,
        chunksize=chunksize,
        encoding="utf-8-sig",
        encoding_errors="replace",
        low_memory=False,
    )
    for chunk in reader:
        chunk.columns = [std[i] for i in idx]
        yield chunk, metadata, header
    reader.close()


def load_participant(path: str | Path, usecols=None, chunksize=None) -> pd.DataFrame:
    """Public loader: read one participant CSV with recommended column names.

    Metadata rows are skipped automatically; repeated raw names are resolved.
    Set chunksize to return an iterator instead of a single DataFrame.
    """
    path = Path(path)
    dictionary = read_dictionary(path.parent.parent)
    gen = iter_participant_chunks(path, dictionary, usecols=usecols,
                                  chunksize=chunksize or CHUNK_ROWS)
    if chunksize:
        return gen
    frames = [chunk for chunk, _, _ in gen]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_segment_map(stimuli: pd.DataFrame) -> dict[str, list[dict]]:
    mapping = defaultdict(list)
    for r in stimuli.itertuples(index=False):
        start_ms = float(r.Interval_Start_s) * 1000.0
        end_val = r.Interval_End_s
        end_ms = None if str(end_val).strip().lower() == "clip_end" else float(end_val) * 1000.0
        mapping[r.Clip_ID].append({
            "Segment_ID": r.Segment_ID,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "Quadrant": r.Quadrant,
        })
    return dict(mapping)


def finite_between(arr: np.ndarray, lo: float = -np.inf, hi: float = np.inf) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    return arr[np.isfinite(arr) & (arr >= lo) & (arr <= hi)]


def pupil_pair(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    both = np.isfinite(left) & np.isfinite(right) & (left > 0) & (left < 10) & (right > 0) & (right < 10)
    return (left[both] + right[both]) / 2.0


def add_acc(acc, segment: str, metric: str, values: np.ndarray):
    if values.size == 0:
        return
    key = (segment, metric)
    acc[key]["sum"] += float(np.sum(values))
    acc[key]["count"] += int(values.size)
    acc[key]["sumsq"] += float(np.sum(values ** 2))


def analyze_participant(path: Path, dictionary: pd.DataFrame, segment_map: dict) -> tuple[dict, dict, dict]:
    header_idx, header, metadata = scan_header(path)
    std = standardize_columns(header, dictionary)
    available = [c for c in WANTED_COLUMNS if c in std]
    col_pupil = "pupil_avg" if "et_pupil_left" in available and "et_pupil_right" in available else None
    gsr_col = "gsr_conductance" if "gsr_conductance_cal" in available else (
        "gsr_phasic" if "gsr_phasic" in available else None)
    simple_cols = {
        "gsr_conductance": ("gsr_conductance_cal", 0.0, 100.0),
        "gsr_phasic": ("gsr_phasic", -1.0, 1.0),
        "heart_rate": ("heart_rate_ppg_alg", 30.0, 220.0),
        "fer_valence": ("valence", -100.0, 100.0),
        "fer_joy": ("joy", 0.0, 100.0),
        "fer_sadness": ("sadness", 0.0, 100.0),
        "fer_anger": ("anger", 0.0, 100.0),
        "fer_fear": ("fear", 0.0, 100.0),
        "fer_engagement": ("engagement", 0.0, 100.0),
        "fer_confusion": ("confusion", 0.0, 100.0),
    }
    simple_cols = {k: v for k, v in simple_cols.items() if v[0] in available}

    acc = defaultdict(lambda: {"sum": 0.0, "count": 0, "sumsq": 0.0})
    onsets = {}
    windows = []
    rows_total = 0
    events_seen = 0

    for chunk, meta, _ in iter_participant_chunks(path, dictionary, usecols=available):
        rows_total += len(chunk)
        if "stim_type" in chunk and "source_stimuli_name" in chunk and "duration" in chunk:
            ev_mask = chunk["stim_type"].notna() & chunk["source_stimuli_name"].isin(segment_map.keys())
            ev = chunk.loc[ev_mask, ["timestamp_1", "duration", "source_stimuli_name"]].dropna(
                subset=["timestamp_1", "duration"])
            if len(ev):
                for clip, group in ev.groupby("source_stimuli_name", sort=False):
                    events_seen += len(group)
                    if clip in onsets:
                        continue
                    row = group.loc[group["timestamp_1"].idxmin()]
                    onset = float(row["timestamp_1"])
                    duration_ms = float(row["duration"])
                    if not np.isfinite(onset) or not np.isfinite(duration_ms) or duration_ms <= 0:
                        continue
                    onsets[clip] = (onset, duration_ms)
                    for seg in segment_map[clip]:
                        t0 = onset + seg["start_ms"]
                        t1 = onset + (duration_ms if seg["end_ms"] is None else min(seg["end_ms"], duration_ms))
                        windows.append({
                            "segment": seg["Segment_ID"], "clip": clip,
                            "t0": t0, "t1": t1, "quadrant": seg["Quadrant"],
                        })

        if not windows:
            continue
        ts = chunk["timestamp_1"].to_numpy(dtype=float) if "timestamp_1" in chunk else np.array([])
        src = chunk["source_stimuli_name"].to_numpy() if "source_stimuli_name" in chunk else np.array([])
        if ts.size == 0:
            continue
        chunk_t0, chunk_t1 = float(np.nanmin(ts)), float(np.nanmax(ts))
        for w in windows:
            if w["t1"] < chunk_t0 or w["t0"] > chunk_t1:
                continue
            mask = (src == w["clip"]) & (ts >= w["t0"]) & (ts <= w["t1"])
            if not mask.any():
                continue
            if col_pupil:
                vals = pupil_pair(chunk.loc[mask, "et_pupil_left"], chunk.loc[mask, "et_pupil_right"])
                add_acc(acc, w["segment"], "pupil_avg", vals)
            for metric, (raw_col, lo, hi) in simple_cols.items():
                vals = finite_between(chunk.loc[mask, raw_col].to_numpy(dtype=float), lo, hi)
                add_acc(acc, w["segment"], metric, vals)

    participant = path.stem
    rows = []
    for (segment, metric), d in acc.items():
        if d["count"] > 0:
            rows.append({
                "Participant": participant,
                "Segment_ID": segment,
                "metric": metric,
                "mean": d["sum"] / d["count"],
                "n": d["count"],
            })
    return {
        "Participant": participant,
        "file": path.name,
        "size_mb": path.stat().st_size / 1024 / 1024,
        "rows_total": rows_total,
        "header_columns": len(header),
        "n_clips_detected": len(onsets),
        "n_segments_with_signal": len(set(r["Segment_ID"] for r in rows)),
        "age": metadata.get("Respondent Age", ""),
        "gender": metadata.get("Respondent Gender", ""),
        "gaze_calibration": metadata.get("Gaze Calibration", ""),
        "imotions_version": metadata.get("iMotions version", ""),
        "stimuli_event_rows": events_seen,
        "available_signal_columns": ",".join(available),
    }, rows, {"raw_header": header, "std_header": std, "metadata": metadata}


def summarize(participant_rows: list[dict], acc_rows: list[dict],
              ground_truth: pd.DataFrame, stimuli: pd.DataFrame) -> dict:
    seg = pd.DataFrame(acc_rows)
    part = pd.DataFrame(participant_rows)
    if seg.empty:
        raise RuntimeError("No segment signal aggregates were produced")
    wide = seg.pivot_table(index=["Participant", "Segment_ID"], columns="metric",
                           values="mean", aggfunc="first").reset_index()
    counts = seg.pivot_table(index=["Participant", "Segment_ID"], columns="metric",
                             values="n", aggfunc="first").reset_index()
    counts.columns = ["Participant", "Segment_ID"] + [f"n_{c}" for c in counts.columns[2:]]
    wide = wide.merge(counts, on=["Participant", "Segment_ID"], how="left")
    wide = wide.merge(ground_truth, on=["Participant", "Segment_ID"], how="left")
    wide = wide.merge(stimuli[["Segment_ID", "Clip_ID", "Quadrant"]], on="Segment_ID", how="left")
    for feature in FEATURE_META:
        if feature in wide:
            wide[f"z_{feature}"] = wide.groupby("Participant")[feature].transform(
                lambda x: (x - x.mean()) / (x.std(ddof=0) if x.std(ddof=0) > 0 else np.nan)
            )
    quality = []
    n_seg_possible = len(wide)
    for feature in FEATURE_META:
        ncol = f"n_{feature}"
        if ncol in wide:
            good = wide[ncol].fillna(0) > 0
            quality.append({
                "feature": feature,
                "segments_with_signal": int(good.sum()),
                "segments_total": n_seg_possible,
                "coverage_pct": 100.0 * good.mean(),
                "median_samples_per_segment": float(wide.loc[good, ncol].median()) if good.any() else 0.0,
                "total_samples": int(wide[ncol].fillna(0).sum()),
            })
        else:
            quality.append({"feature": feature, "segments_with_signal": 0,
                            "segments_total": n_seg_possible, "coverage_pct": 0.0,
                            "median_samples_per_segment": 0.0, "total_samples": 0})
    return {
        "segment_features": wide,
        "participant_summary": part,
        "quality": pd.DataFrame(quality),
    }


def correlation_tables(seg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    zcols = [f"z_{f}" for f in FEATURE_META if f"z_{f}" in seg.columns]
    pooled = []
    for zc in zcols:
        sub = seg[["Valence", "Arousal", zc]].dropna()
        if len(sub) < 30:
            continue
        for target in ("Valence", "Arousal"):
            r, p = stats.spearmanr(sub[target], sub[zc])
            pooled.append({"feature": zc[2:], "target": target, "spearman_rho": r,
                           "p_value": p, "n_observations": len(sub), "level": "pooled participant-segment"})
    by_seg = seg.groupby("Segment_ID").agg(
        **{zc: (zc, "mean") for zc in zcols},
        Valence=("Valence", "mean"), Arousal=("Arousal", "mean"),
        Quadrant=("Quadrant", "first"),
    ).reset_index()
    cluster = []
    for zc in zcols:
        sub = by_seg[["Valence", "Arousal", zc]].dropna()
        if len(sub) < 10:
            continue
        for target in ("Valence", "Arousal"):
            r, p = stats.spearmanr(sub[target], sub[zc])
            cluster.append({"feature": zc[2:], "target": target, "spearman_rho": r,
                            "p_value": p, "n_segments": len(sub), "level": "segment-level mean"})
    quadrant = by_seg.groupby("Quadrant")[zcols].mean().reset_index()
    contrasts = []
    for name, pos, neg in [
        ("high_vs_low_arousal", "HA", "LA"),
        ("positive_vs_negative_valence", "PV", "NV"),
    ]:
        if "arousal" in name:
            a = by_seg[by_seg["Quadrant"].str.startswith(pos)]
            b = by_seg[by_seg["Quadrant"].str.startswith(neg)]
        else:
            a = by_seg[by_seg["Quadrant"].str.endswith(pos)]
            b = by_seg[by_seg["Quadrant"].str.endswith(neg)]
        for zc in zcols:
            va, vb = a[zc].dropna(), b[zc].dropna()
            if len(va) < 3 or len(vb) < 3:
                continue
            t, p = stats.ttest_ind(va, vb, equal_var=False)
            contrasts.append({
                "contrast": name, "feature": zc[2:],
                "mean_first": a[zc].mean(), "mean_second": b[zc].mean(),
                "t": t, "p_value": p,
                "n_first_segments": len(a), "n_second_segments": len(b),
            })
    return pd.DataFrame(pooled), pd.DataFrame(cluster), pd.DataFrame(contrasts), quadrant


def make_figures(seg: pd.DataFrame, quality: pd.DataFrame, pooled: pd.DataFrame,
                 quadrant: pd.DataFrame, by_seg: pd.DataFrame, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#333333", "axes.labelcolor": "#222222",
        "xtick.color": "#333333", "ytick.color": "#333333",
        "font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
    })
    # 1. Ground-truth circumplex
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    colors = {"HA_NV": "#D1495B", "HA_PV": "#E07A5F", "LA_NV": "#3D5A80", "LA_PV": "#81B29A"}
    for q, g in by_seg.groupby("Quadrant"):
        ax.scatter(g["Valence"], g["Arousal"], s=34, label=q, color=colors.get(q, "#777777"), alpha=0.85)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("Self-report valence (INDSCAL)")
    ax.set_ylabel("Self-report arousal (INDSCAL)")
    ax.set_title("38 stimulus segments in affective space")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = fig_dir / "01_ground_truth_circumplex.png"
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)

    # 2. Signal coverage
    q = quality.sort_values("coverage_pct")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(q["feature"], q["coverage_pct"], color="#457B9D")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Participant-segment cells with valid samples (%)")
    ax.set_title("Signal coverage across 1,710 participant-segment cells")
    fig.tight_layout()
    p = fig_dir / "02_signal_coverage.png"
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)

    # 3. Correlations
    if not pooled.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True)
        for ax, target in zip(axes, ["Valence", "Arousal"]):
            d = pooled[pooled["target"] == target].sort_values("spearman_rho")
            ax.barh(d["feature"], d["spearman_rho"],
                    color=["#2A9D8F" if x > 0 else "#E76F51" for x in d["spearman_rho"]])
            ax.axvline(0, color="#888888", lw=0.8)
            ax.set_title(f"vs {target}")
            ax.set_xlabel("Spearman rho (within-person z-scores)")
        fig.suptitle("Pooled association of physiology/FER with self-reported affect")
        fig.tight_layout()
        p = fig_dir / "03_correlations.png"
        fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)

    # 4. Quadrant means
    if not quadrant.empty and "z_pupil_avg" in quadrant:
        feats = [f for f in ["z_pupil_avg", "z_gsr_phasic", "z_heart_rate", "z_fer_valence", "z_fer_joy", "z_fer_sadness"] if f in quadrant]
        plot_df = quadrant.set_index("Quadrant")[feats].reindex(["HA_PV", "HA_NV", "LA_PV", "LA_NV"])
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        plot_df.plot(kind="bar", ax=ax, width=0.8,
                     color=["#457B9D", "#E76F51", "#2A9D8F", "#F4A261", "#8E6E9E", "#6D6875"])
        ax.set_ylabel("Mean within-person z-score")
        ax.set_xlabel("Stimulus quadrant")
        ax.set_title("Affect-related signals by stimulus quadrant (segment-level means)")
        ax.legend(fontsize=7, ncol=3, frameon=False)
        fig.tight_layout()
        p = fig_dir / "04_quadrant_means.png"
        fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)

    # 5. Segment-level scatter
    pairs = [("z_pupil_avg", "Arousal"), ("z_gsr_phasic", "Arousal"), ("z_fer_valence", "Valence")]
    pairs = [(x, y) for x, y in pairs if x in by_seg and y in by_seg]
    if pairs:
        fig, axes = plt.subplots(1, len(pairs), figsize=(4.2 * len(pairs), 3.8))
        if len(pairs) == 1:
            axes = [axes]
        for ax, (x, y) in zip(axes, pairs):
            ax.scatter(by_seg[y], by_seg[x], s=34, color="#457B9D", alpha=0.8)
            r, _ = stats.spearmanr(by_seg[[x, y]].dropna()[y], by_seg[[x, y]].dropna()[x])
            ax.set_title(f"rho = {r:.2f}")
            ax.set_xlabel(y)
            ax.set_ylabel(x)
        fig.suptitle("Segment-level means (n = 38 segments)")
        fig.tight_layout()
        p = fig_dir / "05_segment_scatter.png"
        fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    return [str(p) for p in paths]


def build_html_report(out_dir: Path, meta: dict) -> str:
    def tbl(name: str, df: pd.DataFrame, max_rows: int = 20) -> str:
        s = df.head(max_rows).copy()
        for c in s.columns:
            if pd.api.types.is_float_dtype(s[c]):
                s[c] = s[c].round(3)
        return f"<h2>{name}</h2>" + s.to_html(index=False, border=0, classes="data", escape=True)

    figs = "".join(
        f'<figure><img src="figures/{Path(p).name}" alt="{Path(p).stem}"/>'
        f'<figcaption>{Path(p).stem.replace("_", " ")}</figcaption></figure>'
        for p in meta["figures"]
    )
    top = pooled = meta["pooled"].sort_values(["target", "spearman_rho"], ascending=[True, False])
    summary = meta["summary"]
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>MOVERS 数据概览与探索性分析</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,"PingFang SC",sans-serif;
max-width:1080px;margin:0 auto;padding:32px 28px 64px;color:#1f2933;line-height:1.65;background:#fff}}
h1{{font-size:28px;margin-bottom:8px}} h2{{font-size:19px;margin-top:36px;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
h3{{font-size:15px;margin-top:24px}} p,li{{font-size:14px}} .muted{{color:#667085}}
table.data{{border-collapse:collapse;width:100%;font-size:12px;margin:12px 0}}
table.data th,table.data td{{border:1px solid #e5e7eb;padding:5px 8px;text-align:left}}
table.data th{{background:#f7f8fa}} figure{{margin:22px 0}} figure img{{max-width:100%;border:1px solid #e5e7eb;border-radius:6px}}
figcaption{{font-size:12px;color:#667085;margin-top:6px}} .callout{{background:#f4f7fb;border-left:4px solid #457B9D;padding:12px 16px;border-radius:4px}}
code{{background:#f3f4f6;padding:1px 5px;border-radius:3px;font-size:12px}}
</style></head><body>
<h1>MOVERS 数据集概览与探索性分析</h1>
<p class="muted">生成时间：{meta['generated_at']} · 数据版本 1.0.0 · 源目录：<code>{meta['data_dir']}</code></p>

<div class="callout"><strong>一句话结论：</strong>{summary['headline']}</div>

<h2>1. 数据集构成</h2>
<ul>
<li>45 名被试，32 个原始视频剪辑，切分为 38 个分析片段；ground truth 共 {meta['n_gt_rows']:,} 行（45 × 38）。</li>
<li>被试数据表共 {len(meta['participant_summary'])} 个 CSV，合计约 {meta['total_size_gb']:.2f} GB；单个文件约 {meta['mean_rows']:,.0f} 行。</li>
<li>元数据：性别 {meta['gender_counts']}；注视校准 {meta['gaze_counts']}；年龄范围 {meta['age_range']}。</li>
<li>标签：效价/唤醒度为 INDSCAL 坐标；片段象限分布 {meta['quadrant_counts']}。</li>
</ul>
{tbl('被试文件与行数（前 20）', meta['participant_summary'][['Participant','size_mb','rows_total','header_columns','n_clips_detected','age','gender','gaze_calibration']])}

<h2>2. 文件结构与解析注意点</h2>
<ul>
<li>每个被试 CSV 以 <code>#</code> 开头的元数据行开始，表格数据从首个单元格为 <code>Row</code> 的行开始。</li>
<li>原始导出存在重复列名 <code>EventSource</code>（7 次）与 <code>SampleNumber</code>（3 次）；脚本按后续字段所在的信号块解析为 event_source_1…7 与 sample_number_fer/landmarks/wearable。</li>
<li>时间戳与时长单位均为<strong>毫秒</strong>（例如片段时长 41,000 ms），而 <code>stimuli_list.csv</code> 的切分点为秒。</li>
<li>本脚本把 <code>SourceStimuliName</code> 视为剪辑 ID，按事件起始时间和 <code>Interval_Start_s/End_s</code> 把 6 个双段剪辑切分为对应 Segment_ID。</li>
<li><strong>字典覆盖问题：</strong>codebook 记录 119 个变量，但实际表头最多出现 {meta['max_header_cols']} 列；未纳入字典的列共 {meta['n_undocumented']} 个，包括 CPU/内存、注视/扫视派生指标等。详见 <code>undocumented_columns.csv</code>。</li>
<li>加速度计变量虽保留，但原数据集说明不建议使用；原始人脸视频不在公开版本中，FER 仅为数值输出。</li>
</ul>

<h2>3. 数据质量与信号覆盖</h2>
{tbl('信号覆盖率', meta['quality'])}
<p class="muted">覆盖率指 {meta['n_participant_segments']:,} 个成功提取到信号的“被试 × 片段”单元中，至少有一个有效信号的比例；样本数以原始采样行数计，不等同于独立观测。</p>
{tbl('未能提取信号的标签单元', meta['missing_cells'])}

<h2>4. 探索性分析结果</h2>
<p>{summary['methods']}</p>
{tbl('合并层面 Spearman 相关（前 20）', top, 20)}
{tbl('片段层面的 Spearman 相关', meta['segment_corr'], 24)}
{tbl('高/低唤醒与正/负效价对比（片段层面 t 检验）', meta['contrasts'], 24)}
<h3>关键发现</h3>
<ul>{''.join(f'<li>{x}</li>' for x in summary['findings'])}</ul>

<h2>5. 可视化</h2>
{figs}

<h2>6. 脚本与复现</h2>
<p>主脚本：<code>movers_pipeline.py</code>。推荐运行方式：</p>
<pre><code>python3 movers_pipeline.py --data-dir "{meta['data_dir']}" --out-dir "{meta['out_dir']}"</code></pre>
<p>单独加载某个被试数据（自动跳过元数据行、标准化重复列名）：</p>
<pre><code>from movers_pipeline import load_participant
df = load_participant("{meta['data_dir']}/Participant_Data/4FoNM.csv")</code></pre>
<p>输出表：<code>segment_features.csv</code>（每个被试-片段的信号均值/样本数/z 分数）、<code>participant_summary.csv</code>、<code>quality_summary.csv</code>、相关与对比表。</p>

<h2>7. 资料、许可与引用</h2>
<ul>
<li><strong>许可：</strong>CC BY-NC-SA 4.0（署名-非商业性使用-相同方式共享）；非商业用途需署名，衍生作品需同样许可。</li>
<li><strong>数据集引用：</strong>请引用 PhysioNet 项目页面显示的引用信息；README 说明永久 DOI 在发表时分配。</li>
<li><strong>关联论文：</strong>{meta['publication']}</li>
<li><strong>伦理：</strong>University of Essex Ethics Committee，ETH2223-0088；符合赫尔辛基宣言；已去标识化，不含原始人脸视频。</li>
<li><strong>联系人：</strong>Vito De Feo (vito.defeo@essex.ac.uk)；Caterina Cinel (ccinel@essex.ac.uk)。</li>
</ul>

<h2>8. 局限</h2>
<ul>
<li>N=45，样本量有限；实验室环境；筛选过影响情绪加工的疾病，不代表临床人群。</li>
<li>瞳孔变化强烈受视频亮度影响，公开数据不含原始视频，无法做亮度校正；本分析仅使用被试内 z 标准化。</li>
<li>相关分析为探索性；合并层面存在重复观测，片段层面仅 38 点；未控制年龄、性别、个体差异与多重比较。</li>
<li>部分被试缺少 FER 或 GSR 预处理块，变量可用性不一致；加速度计不建议使用。</li>
</ul>
</body></html>"""
    path = out_dir / "movers_overview_report.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


def main():
    global CHUNK_ROWS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "outputs")
    ap.add_argument("--limit-participants", type=int, default=0,
                    help="Process only the first N participants (for testing)")
    ap.add_argument("--chunksize", type=int, default=CHUNK_ROWS)
    args = ap.parse_args()

    CHUNK_ROWS = args.chunksize
    data_dir, out_dir = args.data_dir, args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dictionary = read_dictionary(data_dir)
    stimuli = pd.read_csv(data_dir / "stimuli_list.csv")
    gt = pd.read_csv(data_dir / "ground_truth_all_participants.csv")
    segment_map = build_segment_map(stimuli)
    pdir = data_dir / "Participant_Data"
    files = sorted(f for f in pdir.glob("*.csv") if not f.name.startswith("."))
    if args.limit_participants:
        files = files[:args.limit_participants]
    print(f"[1/5] Processing {len(files)} participant files ...", flush=True)

    participant_rows, acc_rows, header_union = [], [], {}
    for i, f in enumerate(files, 1):
        prow, arows, info = analyze_participant(f, dictionary, segment_map)
        participant_rows.append(prow)
        acc_rows.extend(arows)
        header_union[f.name] = info["std_header"]
        if i % 5 == 0 or i == len(files):
            print(f"  processed {i}/{len(files)}: {f.name}", flush=True)

    print("[2/5] Summarising ...", flush=True)
    summarized = summarize(participant_rows, acc_rows, gt, stimuli)
    seg = summarized["segment_features"]
    part = summarized["participant_summary"]
    quality = summarized["quality"]
    seg.to_csv(out_dir / "segment_features.csv", index=False)
    part.to_csv(out_dir / "participant_summary.csv", index=False)
    quality.to_csv(out_dir / "quality_summary.csv", index=False)
    missing_cells = gt.merge(
        seg[["Participant", "Segment_ID"]], on=["Participant", "Segment_ID"],
        how="left", indicator=True,
    )
    missing_cells = missing_cells.loc[
        missing_cells["_merge"] == "left_only",
        ["Participant", "Segment_ID", "Valence", "Arousal"],
    ].reset_index(drop=True)
    missing_cells.to_csv(out_dir / "missing_cells.csv", index=False)

    documented = set(dictionary["recommended_name"])
    undocumented = Counter()
    for name, cols in header_union.items():
        for c in cols:
            if c not in documented and "unknown" not in c:
                undocumented[c] += 1
    undoc_df = pd.DataFrame(sorted(undocumented.items(), key=lambda x: -x[1]),
                            columns=["column", "n_participants"])
    undoc_df.to_csv(out_dir / "undocumented_columns.csv", index=False)

    print("[3/5] Correlations and contrasts ...", flush=True)
    pooled, segment_corr, contrasts, quadrant = correlation_tables(seg)
    pooled.to_csv(out_dir / "correlations_pooled.csv", index=False)
    segment_corr.to_csv(out_dir / "correlations_segment_level.csv", index=False)
    contrasts.to_csv(out_dir / "contrasts.csv", index=False)
    quadrant.to_csv(out_dir / "quadrant_means.csv", index=False)

    by_seg = seg.groupby("Segment_ID").agg(
        **{f"z_{f}": (f"z_{f}", "mean") for f in FEATURE_META if f"z_{f}" in seg},
        Valence=("Valence", "mean"), Arousal=("Arousal", "mean"),
        Quadrant=("Quadrant", "first"),
    ).reset_index()

    print("[4/5] Figures ...", flush=True)
    figs = make_figures(seg, quality, pooled, quadrant, by_seg, out_dir / "figures")

    # Narrative summary generated from the actual numbers.
    def best(target, level_df, col="spearman_rho"):
        d = level_df[level_df["target"] == target].dropna(subset=[col])
        if d.empty:
            return None
        return d.loc[d[col].abs().idxmax()]

    b_val = best("Valence", segment_corr)
    b_ar = best("Arousal", segment_corr)
    findings = []
    if b_val is not None:
        findings.append(
            f"片段层面与自评效价关联最强的是 <strong>{b_val['feature']}</strong>：Spearman ρ = {b_val['spearman_rho']:.2f}，p = {b_val['p_value']:.3g}。")
    if b_ar is not None:
        findings.append(
            f"片段层面与自评唤醒度关联最强的是 <strong>{b_ar['feature']}</strong>：Spearman ρ = {b_ar['spearman_rho']:.2f}，p = {b_ar['p_value']:.3g}。")
    top_cov = quality.sort_values("coverage_pct", ascending=False).iloc[0]
    low_cov = quality.sort_values("coverage_pct").iloc[0]
    findings.append(
        f"信号覆盖最高的是 {top_cov['feature']}（{top_cov['coverage_pct']:.1f}%），最低的是 {low_cov['feature']}（{low_cov['coverage_pct']:.1f}%）。")
    if not missing_cells.empty:
        findings.append(
            f"标签中有 {len(missing_cells)} 个被试-片段单元未匹配到信号事件，集中在被试 "
            f"{missing_cells['Participant'].value_counts().to_dict()}；对应片段为 "
            f"{sorted(missing_cells['Segment_ID'].unique())}。")
    pv = segment_corr[(segment_corr["feature"] == "pupil_avg") & (segment_corr["target"] == "Valence")]
    if not pv.empty and abs(pv.iloc[0]["spearman_rho"]) > 0.3:
        findings.append(
            "瞳孔与自评效价呈较强负相关；这很可能受到视频亮度差异的混淆，"
            "不能直接解释为心理效价或唤醒的神经生理效应。")
    if not contrasts.empty:
        c = contrasts.dropna(subset=["p_value"]).sort_values("p_value").iloc[0]
        findings.append(
            f"最显著的象限对比：{c['contrast']} 上的 {c['feature']}，t = {c['t']:.2f}，p = {c['p_value']:.3g}（片段层面，需多重比较校正）。")
    headline = (
        f"已完成 {len(part)} 名被试、{len(seg)} 个被试-片段单元的信号提取；"
        f"片段层面最强的效价关联为 {b_val['feature'] if b_val is not None else 'N/A'}，"
        f"最强的唤醒关联为 {b_ar['feature'] if b_ar is not None else 'N/A'}。"
    )
    summary = {
        "headline": headline,
        "methods": (
            "对每个被试-片段计算眼动瞳孔均值、GSR 导纳/相位成分、PPG 心率及 AFFDEX 表情分数；"
            "先在被试内对 38 个片段做 z 标准化以去除个体基线与尺度差异，"
            "再报告两类关联：合并层面（1,710 行，存在重复观测）与片段层面（38 个片段均值，较保守）。"
            "象限对比使用片段层面均值的 Welch t 检验。所有 p 值未做多重比较校正。"
        ),
        "findings": findings,
    }

    age_num = pd.to_numeric(part["age"], errors="coerce").dropna()
    summary_json = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "n_participants": len(part),
        "n_gt_rows": len(gt),
        "n_participant_segments": len(seg),
        "n_missing_cells": len(missing_cells),
        "total_size_gb": part["size_mb"].sum() / 1024,
        "mean_rows": float(part["rows_total"].mean()),
        "max_header_cols": int(part["header_columns"].max()),
        "n_undocumented": len(undoc_df),
        "gender_counts": part["gender"].value_counts().to_dict(),
        "gaze_counts": part["gaze_calibration"].value_counts().to_dict(),
        "age_range": f"{age_num.min():.0f}-{age_num.max():.0f}" if len(age_num) else "N/A",
        "quadrant_counts": seg.drop_duplicates("Segment_ID")["Quadrant"].value_counts().to_dict(),
        "publication": (
            "Pansara et al. (2026). Quantifying emotional arousal through pupillary response: "
            "A novel approach for isolating the luminosity effect and predicting affective states. "
            "Brain Informatics. https://doi.org/10.1186/s40708-026-00332-y"
        ),
    }
    (out_dir / "analysis_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[5/5] HTML report ...", flush=True)
    report_meta = dict(summary_json)
    report_meta.update({
        "participant_summary": part, "quality": quality, "pooled": pooled,
        "segment_corr": segment_corr, "contrasts": contrasts,
        "missing_cells": missing_cells, "figures": figs, "summary": summary,
    })
    report = build_html_report(out_dir, report_meta)
    print(f"Done. Report: {report}", flush=True)
    print(f"Headline: {headline}", flush=True)


if __name__ == "__main__":
    main()
