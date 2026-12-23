#!/usr/bin/env python3
"""Segment-level regression of self-reported affect from FER and GSR.

Inputs:  outputs/segment_features.csv produced by movers_pipeline.py
Outputs: outputs/segment_regression/ (tables, figures, HTML report)

Design:
  - Aggregate within-participant z-scored features to the 38 stimulus segments.
  - Targets: segment-mean INDSCAL valence and arousal.
  - Models: mean baseline, GSR-only, FER-all, FER-selected, FER-all+GSR, FER-selected+GSR.
  - RidgeCV with efficient analytical leave-one-out alpha selection; outer LOOCV for prediction.
  - Permutation test for the main FER-selected+GSR model.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error

BASE = Path(__file__).parent
IN_FILE = BASE / "outputs" / "segment_features.csv"
OUT_DIR = BASE / "outputs" / "segment_regression"
FIG_DIR = OUT_DIR / "figures"

TARGETS = ["Valence", "Arousal"]

FER_ALL = [
    "z_fer_valence", "z_fer_joy", "z_fer_sadness", "z_fer_anger",
    "z_fer_fear", "z_fer_engagement", "z_fer_confusion",
]
FER_SELECTED = ["z_fer_valence", "z_fer_joy", "z_fer_sadness", "z_fer_engagement"]
GSR = ["z_gsr_conductance", "z_gsr_phasic"]

MODELS = {
    "baseline_mean": [],
    "gsr_only": GSR,
    "fer_all": FER_ALL,
    "fer_selected": FER_SELECTED,
    "fer_all_gsr": FER_ALL + GSR,
    "fer_selected_gsr": FER_SELECTED + GSR,
}
MAIN_MODEL = "fer_selected_gsr"
ALPHAS = np.logspace(-3, 3, 15)
N_PERM = int(os.getenv("MOVERS_N_PERM", "300"))
SEED = 42

FEATURE_LABELS = {
    "z_fer_valence": "FER valence",
    "z_fer_joy": "FER joy",
    "z_fer_sadness": "FER sadness",
    "z_fer_anger": "FER anger",
    "z_fer_fear": "FER fear",
    "z_fer_engagement": "FER engagement",
    "z_fer_confusion": "FER confusion",
    "z_gsr_conductance": "GSR conductance",
    "z_gsr_phasic": "GSR phasic",
}


def make_estimator(features: list[str]):
    if not features:
        return DummyRegressor(strategy="mean")
    return Pipeline([
        ("scale", StandardScaler()),
        ("ridge", RidgeCV(alphas=ALPHAS, cv=None, gcv_mode="auto")),
    ])


def loocv_predict(features: list[str], X: np.ndarray, y: np.ndarray) -> np.ndarray:
    est = make_estimator(features)
    return cross_val_predict(est, X, y, cv=LeaveOneOut(), n_jobs=1)


def permutation_p(features: list[str], X: np.ndarray, y: np.ndarray, observed_r2: float, target: str) -> float:
    rng = np.random.default_rng(SEED)
    null = []
    for i in range(N_PERM):
        yp = rng.permutation(y)
        pred = loocv_predict(features, X, yp)
        null.append(r2_score(yp, pred))
        if (i + 1) % 50 == 0 or i + 1 == N_PERM:
            print(f"    permutation {target}: {i + 1}/{N_PERM}", flush=True)
    null = np.asarray(null)
    return float((1 + np.sum(null >= observed_r2)) / (len(null) + 1))


def prepare_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(IN_FILE)
    all_features = sorted(set(sum(MODELS.values(), [])))
    agg = {c: "mean" for c in all_features}
    agg.update({t: "mean" for t in TARGETS})
    agg["Quadrant"] = "first"
    seg = raw.groupby("Segment_ID").agg(agg).reset_index()
    n_part = raw.groupby("Segment_ID").size().rename("n_participants").reset_index()
    seg = seg.merge(n_part, on="Segment_ID")
    return seg, raw


def run_models(seg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    results, predictions, coefficients = [], [], []
    perm = {}
    for target in TARGETS:
        y = seg[target].to_numpy(dtype=float)
        X_all = seg[list(dict.fromkeys(sum(MODELS.values(), [])))].to_numpy(dtype=float)
        col_idx = {c: i for i, c in enumerate(list(dict.fromkeys(sum(MODELS.values(), []))))}
        for name, feats in MODELS.items():
            print(f"  fitting {target} / {name} ...", flush=True)
            idx = [col_idx[c] for c in feats]
            X = X_all[:, idx] if idx else np.zeros((len(seg), 1))
            pred = loocv_predict(feats, X, y)
            cv_r2 = r2_score(y, pred)
            cv_mae = mean_absolute_error(y, pred)
            if feats:
                rho, p_rho = stats.spearmanr(y, pred)
            else:
                rho, p_rho = np.nan, np.nan
            p_perm = np.nan
            if name == MAIN_MODEL:
                p_perm = permutation_p(feats, X, y, cv_r2, target)
                perm[target] = p_perm
            est = make_estimator(feats)
            est.fit(X, y)
            fit_r2 = est.score(X, y)
            alpha = np.nan if not feats else float(est.named_steps["ridge"].alpha_)
            results.append({
                "model": name, "target": target, "n_features": len(feats),
                "features": " + ".join(FEATURE_LABELS.get(f, f) for f in feats) or "mean only",
                "alpha": alpha, "cv_r2": cv_r2, "cv_mae": cv_mae,
                "cv_spearman_rho": rho, "cv_spearman_p": p_rho,
                "fit_r2": fit_r2, "permutation_p": p_perm,
            })
            if not feats:
                continue
            coefs = est.named_steps["ridge"].coef_
            for feat, c in zip(feats, coefs):
                coefficients.append({
                    "model": name, "target": target, "feature": feat,
                    "feature_label": FEATURE_LABELS.get(feat, feat), "standardized_coef": c,
                })
            for sid, actual, predicted in zip(seg["Segment_ID"], y, pred):
                predictions.append({
                    "model": name, "target": target, "Segment_ID": sid,
                    "Quadrant": seg.loc[seg["Segment_ID"] == sid, "Quadrant"].iloc[0],
                    "actual": actual, "predicted": predicted, "residual": actual - predicted,
                })
    return pd.DataFrame(results), pd.DataFrame(predictions), pd.DataFrame(coefficients), perm


def make_figures(results: pd.DataFrame, predictions: pd.DataFrame, coeff: pd.DataFrame) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#333333", "axes.labelcolor": "#222222",
        "xtick.color": "#333333", "ytick.color": "#333333",
        "font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
    })

    order = list(MODELS.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, target in zip(axes, TARGETS):
        d = results[results["target"] == target].set_index("model").loc[order].reset_index()
        ax.barh(d["model"], d["cv_r2"], color=["#8D99AE" if m == "baseline_mean" else "#457B9D" for m in d["model"]])
        ax.axvline(0, color="#888888", lw=0.8)
        ax.set_title(f"{target}: leave-one-segment-out R²")
        ax.set_xlabel("CV R²")
    fig.suptitle("FER / GSR model comparison (n = 38 segments)")
    fig.tight_layout()
    p = FIG_DIR / "01_model_comparison.png"
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, target in zip(axes, TARGETS):
        d = predictions[(predictions["target"] == target) & (predictions["model"] == MAIN_MODEL)]
        ax.scatter(d["actual"], d["predicted"], s=38, color="#2A9D8F", alpha=0.85)
        lo, hi = float(min(d["actual"].min(), d["predicted"].min())), float(max(d["actual"].max(), d["predicted"].max()))
        ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color="#888888")
        r, _ = stats.spearmanr(d["actual"], d["predicted"])
        ax.set_title(f"{target}: rho = {r:.2f}")
        ax.set_xlabel("Observed segment mean")
        ax.set_ylabel("LOOCV prediction")
    fig.suptitle("Observed vs predicted segment-level affect")
    fig.tight_layout()
    p = FIG_DIR / "02_predictions.png"
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))

    c = coeff[(coeff["model"] == MAIN_MODEL)].pivot(index="feature_label", columns="target", values="standardized_coef")
    c = c.loc[[FEATURE_LABELS[f] for f in FER_SELECTED + GSR]]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    c.plot(kind="barh", ax=ax, width=0.78, color=["#E76F51", "#457B9D"])
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_xlabel("Standardized ridge coefficient")
    ax.set_title("Main model coefficients (FER-selected + GSR)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    p = FIG_DIR / "03_coefficients.png"
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))
    return paths


def to_html(df: pd.DataFrame, max_rows: int = 30) -> str:
    d = df.head(max_rows).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(4)
    return d.to_html(index=False, border=0, classes="data", escape=True)


def build_report(results, predictions, coeff, perm, figs, seg):
    best = results[results["model"] != "baseline_mean"].sort_values("cv_r2", ascending=False)
    best_rows = best.groupby("target").head(1).set_index("target")
    main = results[results["model"] == MAIN_MODEL].set_index("target")
    delta_val = main.loc["Valence", "cv_r2"] - results[(results["target"] == "Valence") & (results["model"] == "fer_all")]["cv_r2"].iloc[0]
    delta_ar = main.loc["Arousal", "cv_r2"] - results[(results["target"] == "Arousal") & (results["model"] == "fer_all")]["cv_r2"].iloc[0]

    def perf_line(target):
        b = best_rows.loc[target]
        m = main.loc[target]
        return (f"<li><strong>{target}</strong>：最佳模型为 <code>{b['model']}</code>，LOOCV R² = {b['cv_r2']:.3f}，"
                f"MAE = {b['cv_mae']:.3f}，Spearman ρ = {b['cv_spearman_rho']:.3f}。"
                f"主模型 FER-selected+GSR 的 CV R² = {m['cv_r2']:.3f}，置换检验 p = {m['permutation_p']:.3f}（{N_PERM} 次）。</li>")

    fig_html = "".join(
        f'<figure><img src="figures/{Path(p).name}"/><figcaption>{Path(p).stem.replace("_", " ")}</figcaption></figure>'
        for p in figs
    )
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/><title>片段级 FER+GSR 回归</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,"PingFang SC",sans-serif;max-width:1000px;margin:0 auto;padding:30px 26px 60px;color:#1f2933;line-height:1.65}}
h1{{font-size:26px;margin-bottom:6px}} h2{{font-size:19px;margin-top:34px;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
h3{{font-size:15px;margin-top:22px}} p,li{{font-size:14px}} .muted{{color:#667085}}
table.data{{border-collapse:collapse;width:100%;font-size:12px;margin:12px 0}}
table.data th,table.data td{{border:1px solid #e5e7eb;padding:5px 8px;text-align:left}}
table.data th{{background:#f7f8fa}} figure{{margin:22px 0}} figure img{{max-width:100%;border:1px solid #e5e7eb;border-radius:6px}}
figcaption{{font-size:12px;color:#667085;margin-top:6px}} .callout{{background:#f4f7fb;border-left:4px solid #457B9D;padding:12px 16px;border-radius:4px}}
code{{background:#f3f4f6;padding:1px 5px;border-radius:3px;font-size:12px}}
</style></head><body>
<h1>片段级 FER + GSR 回归：效价与唤醒预测</h1>
<p class="muted">生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · 输入：segment_features.csv · 样本：38 个刺激片段</p>
<div class="callout"><strong>结论：</strong>在 38 个片段层面，精简 FER（valence、joy、sadness、engagement）给出最稳定的样本外预测；唤醒的线性预测优于效价，加入 GSR 未改善两个目标的 CV R²。主模型的置换检验显示唤醒显著、效价不显著。</div>

<h2>1. 数据与方法</h2>
<ul>
<li>将每个被试在 38 个片段上的被试内 z 分数按片段取平均，得到片段级特征；标签取该片段 45 人效价/唤醒 INDSCAL 坐标的均值。</li>
<li>特征：FER 七项（valence, joy, sadness, anger, fear, engagement, confusion）+ GSR 两项（conductance, phasic）。精简 FER 只保留 valence, joy, sadness, engagement。</li>
<li>模型：均值基线、GSR-only、FER-all、FER-selected、FER-all+GSR、FER-selected+GSR。</li>
<li>回归方法：Ridge；正则强度 α 在训练折内用解析式留一法自动选择，外层再用留一片段交叉验证产生样本外预测。所有特征在进入岭回归前于训练折内标准化。</li>
<li>置换检验仅对主模型 FER-selected+GSR 进行，打乱标签 {N_PERM} 次，随机数种子 {SEED}。</li>
</ul>

<h2>2. 模型对比</h2>
{to_html(results)}
<h3>关键结果</h3>
<ul>
{perf_line('Valence')}
{perf_line('Arousal')}
<li>精简 FER + GSR 相对 FER-all 的 CV R² 变化：Valence {delta_val:+.3f}，Arousal {delta_ar:+.3f}。正数表示加入 GSR 并删减低信息 FER 项后更好。</li>
</ul>

<h2>3. 主模型标准化系数</h2>
{to_html(coeff[coeff['model'] == MAIN_MODEL])}
<p class="muted">系数为在完整 38 个片段上拟合的标准化岭回归系数；正号表示片段的该信号相对升高时，自评效价/唤醒也更高。因特征之间存在相关，系数不应逐项作强因果解释。</p>

<h2>4. 每个片段的观测值与预测值</h2>
{to_html(predictions[predictions['model'] == MAIN_MODEL].sort_values(['target', 'Segment_ID']))}

<h2>5. 图</h2>
{fig_html}

<h2>6. 解读与局限</h2>
<ul>
<li>片段层面 n = 38，留一片段交叉验证仍然是小样本估计；R² 波动可能较大。</li>
<li>这里的“片段级”是把 45 人聚合后得到的 38 个点，因此没有建模被试内相关；若要做更强的推断，下一步应做被试层面的混合效应模型或分层交叉验证。</li>
<li>GSR 加入后两个目标的 CV R² 均下降；虽然片段层面 GSR 导纳与自评唤醒的相关为正，但它在这个小样本回归设置里没有提供稳定的样本外增量。</li>
<li>FER 是 AFFDEX 的推断输出，不是独立标注的真实情绪；模型可能学到面部表情算法与自评问卷之间的共享偏差。</li>
<li>未控制视频亮度、音频、叙事内容等混杂变量，也没有做多重模型搜索的校正。</li>
</ul>
<p>脚本：<code>segment_regression.py</code>；结果表位于 <code>outputs/segment_regression/</code>。</p>
</body></html>"""
    (OUT_DIR / "segment_regression_report.html").write_text(html, encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seg, raw = prepare_data()
    print(f"[1/4] Loaded {len(seg)} segments from {len(raw)} participant-segment rows", flush=True)
    print("[2/4] Fitting models with leave-one-segment-out CV ...", flush=True)
    results, predictions, coeff, perm = run_models(seg)
    results.to_csv(OUT_DIR / "segment_regression_results.csv", index=False)
    predictions.to_csv(OUT_DIR / "segment_regression_predictions.csv", index=False)
    coeff.to_csv(OUT_DIR / "segment_regression_coefficients.csv", index=False)
    print("[3/4] Figures ...", flush=True)
    figs = make_figures(results, predictions, coeff)
    print("[4/4] Report ...", flush=True)
    build_report(results, predictions, coeff, perm, figs, seg)
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_segments": len(seg),
        "n_participant_segments": len(raw),
        "permutation_p": perm,
        "best_by_target": {
            t: results[(results["target"] == t) & (results["model"] != "baseline_mean")]
            .sort_values("cv_r2", ascending=False).iloc[0][["model", "cv_r2", "cv_mae", "cv_spearman_rho", "cv_spearman_p"]]
            .to_dict() for t in TARGETS
        },
    }
    (OUT_DIR / "segment_regression_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
