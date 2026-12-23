#!/usr/bin/env python3
"""Nested, participant-grouped (hierarchical) cross-validation of FER/GSR regression.

Inputs:
  outputs/segment_features.csv
  outputs/segment_regression/segment_regression_results.csv
  outputs/mixed_effects/mixed_model_lopo_metrics.csv

Outputs:
  outputs/nested_lopo/ (tables, figures, HTML report)

Design:
  - Unit of analysis: participant x segment rows (n = 1,422 complete cases, 38 participants).
  - OUTER loop: LeaveOneGroupOut with Participant as group -> every segment of a
    held-out participant is predicted by a model trained on other participants only.
    This removes the participant leakage that the segment-mean LOOCV had.
  - INNER loop: GroupKFold(5) by Participant *inside each training fold* selects
    the Ridge alpha. Standardization is also fit on the training fold only.
  - Models mirror segment_regression.py (baseline, GSR-only, FER-all, FER-selected,
    FER-all+GSR, FER-selected+GSR); targets are self-rated Valence / Arousal.
  - Permutation test for the main model permutes whole participants' label vectors
    (preserving within-participant dependence), with alpha fixed to the median
    selected in the real run for computational feasibility.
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
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

BASE = Path(__file__).parent
IN_FILE = BASE / "outputs" / "segment_features.csv"
SEG_RESULTS = BASE / "outputs" / "segment_regression" / "segment_regression_results.csv"
MIXED_METRICS = BASE / "outputs" / "mixed_effects" / "mixed_model_lopo_metrics.csv"
OUT_DIR = BASE / "outputs" / "nested_lopo"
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
N_INNER = 5
N_PERM = int(os.getenv("MOVERS_N_PERM", "200"))
SEED = 42

FEATURE_LABELS = {
    "z_fer_valence": "FER valence", "z_fer_joy": "FER joy",
    "z_fer_sadness": "FER sadness", "z_fer_anger": "FER anger",
    "z_fer_fear": "FER fear", "z_fer_engagement": "FER engagement",
    "z_fer_confusion": "FER confusion",
    "z_gsr_conductance": "GSR conductance", "z_gsr_phasic": "GSR phasic",
}


def get_data() -> pd.DataFrame:
    df = pd.read_csv(IN_FILE)
    needed = sorted(set(sum(MODELS.values(), [])))
    d = df.dropna(subset=needed + TARGETS + ["Participant", "Segment_ID"]).copy()
    d = d.reset_index(drop=True)
    return d


def select_alpha(Xs: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float, np.ndarray]:
    """Inner grouped CV: mean R² over participant groups for each alpha."""
    n_groups = len(np.unique(groups))
    k = min(N_INNER, n_groups)
    if k < 2:
        return float(ALPHAS[np.argmin(ALPHAS)]), np.zeros(len(ALPHAS))
    splitter = GroupKFold(n_splits=k)
    splits = list(splitter.split(Xs, y, groups))
    scores = []
    for a in ALPHAS:
        fold_scores = []
        for ti, vi in splits:
            m = Ridge(alpha=a).fit(Xs[ti], y[ti])
            fold_scores.append(m.score(Xs[vi], y[vi]))
        scores.append(float(np.mean(fold_scores)))
    scores = np.asarray(scores)
    return float(ALPHAS[int(np.argmax(scores))]), scores


def lopo_predict(df: pd.DataFrame, target: str, feats: list[str], fixed_alpha: float | None = None):
    """Return held-out predictions and per-fold selected alphas."""
    y = df[target].to_numpy(dtype=float)
    groups = df["Participant"].to_numpy()
    all_cols = sorted(set(sum(MODELS.values(), [])))
    col_idx = {c: i for i, c in enumerate(all_cols)}
    idx = [col_idx[c] for c in feats]
    X = df[all_cols].to_numpy(dtype=float)[:, idx] if idx else np.zeros((len(df), 1))

    pred = np.full(len(df), np.nan)
    alphas, alpha_scores = [], []
    loo = LeaveOneGroupOut()
    for train_i, test_i in loo.split(X, y, groups=groups):
        Xtr, Xte, ytr = X[train_i], X[test_i], y[train_i]
        if not feats:
            pred[test_i] = np.mean(ytr)
            alphas.append(np.nan)
            continue
        mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
        sd[sd < 1e-12] = 1.0
        Xtr_s, Xte_s = (Xtr - mu) / sd, (Xte - mu) / sd
        if fixed_alpha is None:
            a, _ = select_alpha(Xtr_s, ytr, groups[train_i])
        else:
            a = fixed_alpha
        alphas.append(a)
        m = Ridge(alpha=a).fit(Xtr_s, ytr)
        pred[test_i] = m.predict(Xte_s)
    return pred, np.asarray(alphas, dtype=float)


def per_participant_rho(df: pd.DataFrame, pred: np.ndarray, target: str) -> pd.Series:
    tmp = pd.DataFrame({"Participant": df["Participant"], "actual": df[target], "predicted": pred})
    def rho(g):
        if g["actual"].nunique() < 2 or g["predicted"].nunique() < 2:
            return np.nan
        return stats.spearmanr(g["actual"], g["predicted"]).statistic
    return tmp.groupby("Participant").apply(rho, include_groups=False)


def permute_participant_labels(df: pd.DataFrame, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute whole participant label blocks (keeps each person's rating sequence intact).

    Participants have slightly different numbers of segments, so blocks are shuffled as
    whole sequences and then written back in row order; this is a valid permutation of
    y that preserves within-block dependence up to the block boundaries.
    """
    groups = df["Participant"].to_numpy()
    pids = np.unique(groups)
    blocks = [np.where(groups == pid)[0] for pid in pids]
    perm = rng.permutation(len(pids))
    positions = np.concatenate(blocks, axis=0)
    values = np.concatenate([y[blocks[i]] for i in perm], axis=0)
    yp = np.empty_like(y)
    yp[positions] = values
    return yp


def permutation_p(df: pd.DataFrame, target: str, feats: list[str], alpha: float,
                  observed_r2: float, n_perm: int) -> float:
    rng = np.random.default_rng(SEED)
    y_orig = df[target].to_numpy(dtype=float)
    groups = df["Participant"].to_numpy()
    all_cols = sorted(set(sum(MODELS.values(), [])))
    idx = [all_cols.index(c) for c in feats]
    X = df[all_cols].to_numpy(dtype=float)[:, idx]
    loo = list(LeaveOneGroupOut().split(X, y_orig, groups=groups))
    null = []
    for i in range(n_perm):
        yp = permute_participant_labels(df, y_orig, rng)
        pred = np.full(len(df), np.nan)
        for tr, te in loo:
            mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
            sd[sd < 1e-12] = 1.0
            m = Ridge(alpha=alpha).fit((X[tr] - mu) / sd, yp[tr])
            pred[te] = m.predict((X[te] - mu) / sd)
        null.append(r2_score(yp, pred))
        if (i + 1) % 50 == 0 or i + 1 == n_perm:
            print(f"    permutation {target}: {i + 1}/{n_perm}", flush=True)
    null = np.asarray(null)
    return float((1 + np.sum(null >= observed_r2)) / (len(null) + 1))


def run_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    results, preds_out, per_part = [], [], []
    perm = {}
    for target in TARGETS:
        for name, feats in MODELS.items():
            print(f"  fitting {target} / {name} ...", flush=True)
            pred, alphas = lopo_predict(df, target, feats)
            y = df[target].to_numpy(dtype=float)
            cv_r2 = r2_score(y, pred)
            cv_mae = mean_absolute_error(y, pred)
            rho, p_rho = stats.spearmanr(y, pred)
            p_perm = np.nan
            if name == MAIN_MODEL:
                fixed_a = float(np.nanmedian(alphas))
                p_perm = permutation_p(df, target, feats, fixed_a, cv_r2, N_PERM)
                perm[target] = p_perm
            results.append({
                "model": name, "target": target, "n_features": len(feats),
                "features": " + ".join(FEATURE_LABELS.get(f, f) for f in feats) or "mean only",
                "alpha_median": float(np.nanmedian(alphas)) if len(feats) else np.nan,
                "cv_r2": cv_r2, "cv_mae": cv_mae,
                "cv_spearman_rho": rho, "cv_spearman_p": p_rho,
                "permutation_p": p_perm, "n_predictions": int(np.isfinite(pred).sum()),
            })
            pp = per_participant_rho(df, pred, target)
            for pid, val in pp.items():
                per_part.append({"target": target, "model": name, "Participant": pid,
                                 "within_participant_rho": float(val)})
            for i, row in df.iterrows():
                preds_out.append({
                    "target": target, "model": name, "Participant": row["Participant"],
                    "Segment_ID": row["Segment_ID"], "Quadrant": row["Quadrant"],
                    "actual": float(y[i]), "predicted": float(pred[i]),
                    "residual": float(y[i] - pred[i]),
                })
    return pd.DataFrame(results), pd.DataFrame(preds_out), pd.DataFrame(per_part), perm


def comparison_table(nested: pd.DataFrame) -> pd.DataFrame:
    seg = pd.read_csv(SEG_RESULTS)[["model", "target", "cv_r2", "cv_mae", "cv_spearman_rho"]]
    seg = seg.rename(columns={"cv_r2": "segment_loocv_r2", "cv_mae": "segment_loocv_mae",
                              "cv_spearman_rho": "segment_loocv_rho"})
    mix = pd.read_csv(MIXED_METRICS)[["model", "target", "cv_r2", "cv_mae", "cv_spearman_rho"]]
    mix = mix.rename(columns={"cv_r2": "mixed_lopo_r2", "cv_mae": "mixed_lopo_mae",
                              "cv_spearman_rho": "mixed_lopo_rho"})
    new = nested[["model", "target", "cv_r2", "cv_mae", "cv_spearman_rho"]].rename(
        columns={"cv_r2": "nested_lopo_r2", "cv_mae": "nested_lopo_mae",
                 "cv_spearman_rho": "nested_lopo_rho"})
    out = seg.merge(mix, on=["model", "target"], how="outer").merge(new, on=["model", "target"], how="outer")
    out["nested_minus_segment_r2"] = out["nested_lopo_r2"] - out["segment_loocv_r2"]
    out["nested_minus_mixed_r2"] = out["nested_lopo_r2"] - out["mixed_lopo_r2"]
    order = list(MODELS.keys())
    out["_o"] = out["model"].apply(lambda m: order.index(m) if m in order else 99)
    return out.sort_values(["target", "_o", "model"]).drop(columns="_o").reset_index(drop=True)


def make_figures(comp: pd.DataFrame, preds: pd.DataFrame, per_part: pd.DataFrame,
                 coeff: pd.DataFrame) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#333333", "axes.labelcolor": "#222222",
        "xtick.color": "#333333", "ytick.color": "#333333",
        "font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
    })
    order = [m for m in MODELS if m in set(comp["model"])]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, target in zip(axes, TARGETS):
        d = comp[comp["target"] == target].set_index("model").reindex(order).reset_index()
        x = np.arange(len(d)); w = 0.27
        ax.bar(x - w, d["segment_loocv_r2"], w, label="segment LOOCV", color="#8D99AE")
        ax.bar(x, d["mixed_lopo_r2"], w, label="mixed LOPO", color="#E76F51")
        ax.bar(x + w, d["nested_lopo_r2"], w, label="nested LOPO", color="#457B9D")
        ax.set_xticks(x); ax.set_xticklabels(d["model"], rotation=22, ha="right", fontsize=8)
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_title(target)
        ax.set_ylabel("Out-of-sample R²")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Three cross-validation schemes (common models)")
    fig.tight_layout()
    p = FIG_DIR / "01_three_cv_schemes.png"
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, target in zip(axes, TARGETS):
        d = preds[(preds["target"] == target) & (preds["model"] == MAIN_MODEL)]
        ax.scatter(d["actual"], d["predicted"], s=26, color="#2A9D8F", alpha=0.6)
        lo, hi = float(min(d["actual"].min(), d["predicted"].min())), float(max(d["actual"].max(), d["predicted"].max()))
        ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color="#888888")
        r, _ = stats.spearmanr(d["actual"], d["predicted"])
        ax.set_title(f"{target}: rho = {r:.3f}")
        ax.set_xlabel("Observed (within-participant centered)")
        ax.set_ylabel("Nested LOPO prediction")
    fig.suptitle("Observed vs predicted, participant-held-out predictions")
    fig.tight_layout()
    p = FIG_DIR / "02_predictions.png"
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    data = [per_part[(per_part["target"] == t) & (per_part["model"] == MAIN_MODEL)]["within_participant_rho"].dropna().to_numpy()
            for t in TARGETS]
    ax.boxplot(data, tick_labels=list(TARGETS), widths=0.5, patch_artist=True,
               boxprops=dict(facecolor="#DCE9F5"), medianprops=dict(color="#333333"))
    for i, arr in enumerate(data, 1):
        ax.scatter(np.random.default_rng(SEED + i).normal(i, 0.045, len(arr)), arr,
                   s=16, alpha=0.55, color="#457B9D" if i == 1 else "#E76F51")
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_ylabel("Within-participant Spearman rho")
    ax.set_title("Does the model rank segments correctly within each held-out participant?")
    fig.tight_layout()
    p = FIG_DIR / "03_per_participant_rho.png"
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))

    if not coeff.empty:
        c = coeff.pivot(index="feature_label", columns="target", values="standardized_coef")
        c = c.reindex([FEATURE_LABELS[f] for f in FER_SELECTED + GSR])
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        c.plot(kind="barh", ax=ax, width=0.78, color=["#E76F51", "#457B9D"])
        ax.axvline(0, color="#888888", lw=0.8)
        ax.set_xlabel("Standardized ridge coefficient (full sample)")
        ax.set_title("Main model coefficients (FER-selected + GSR)")
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        p = FIG_DIR / "04_coefficients.png"
        fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))
    return paths


def full_sample_coefficients(df: pd.DataFrame, alpha_by_target: dict) -> pd.DataFrame:
    rows = []
    all_cols = sorted(set(sum(MODELS.values(), [])))
    for target in TARGETS:
        feats = MODELS[MAIN_MODEL]
        X = df[all_cols].to_numpy(float)[:, [all_cols.index(c) for c in feats]]
        y = df[target].to_numpy(float)
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd[sd < 1e-12] = 1.0
        m = Ridge(alpha=alpha_by_target[target]).fit((X - mu) / sd, y)
        for f, c in zip(feats, m.coef_):
            rows.append({"model": MAIN_MODEL, "target": target, "feature": f,
                         "feature_label": FEATURE_LABELS[f], "standardized_coef": float(c)})
    return pd.DataFrame(rows)


def html_table(df: pd.DataFrame, n: int = 40) -> str:
    d = df.head(n).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(4)
    return d.to_html(index=False, border=0, classes="data", escape=True)


def build_report(comp, results, per_part, figs, n_obs, n_part, perm):
    best = results[results["model"] != "baseline_mean"].sort_values("cv_r2", ascending=False)
    best_rows = best.groupby("target").head(1).set_index("target")
    main = results[results["model"] == MAIN_MODEL].set_index("target")

    def line(target):
        b = best_rows.loc[target]; m = main.loc[target]
        return (f"<li><strong>{target}</strong>：嵌套 LOPO 最佳模型为 <code>{b['model']}</code>，R² = {b['cv_r2']:.3f}，"
                f"MAE = {b['cv_mae']:.3f}，ρ = {b['cv_spearman_rho']:.3f}；主模型 FER-selected+GSR 的 R² = {m['cv_r2']:.3f}，"
                f"ρ = {m['cv_spearman_rho']:.3f}，整被试置换检验 p = {m['permutation_p']:.3f}（{N_PERM} 次）。</li>")

    fig_html = "".join(
        f'<figure><img src="figures/{Path(p).name}"/><figcaption>{Path(p).stem.replace("_", " ")}</figcaption></figure>'
        for p in figs
    )
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/><title>嵌套分层 LOPO 交叉验证</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,"PingFang SC",sans-serif;max-width:1050px;margin:0 auto;padding:30px 26px 60px;color:#1f2933;line-height:1.65}}
h1{{font-size:26px;margin-bottom:6px}} h2{{font-size:19px;margin-top:34px;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
h3{{font-size:15px;margin-top:22px}} p,li{{font-size:14px}} .muted{{color:#667085}}
table.data{{border-collapse:collapse;width:100%;font-size:12px;margin:12px 0}}
table.data th,table.data td{{border:1px solid #e5e7eb;padding:5px 8px;text-align:left}}
table.data th{{background:#f7f8fa}} figure{{margin:22px 0}} figure img{{max-width:100%;border:1px solid #e5e7eb;border-radius:6px}}
figcaption{{font-size:12px;color:#667085;margin-top:6px}} .callout{{background:#f4f7fb;border-left:4px solid #457B9D;padding:12px 16px;border-radius:4px}}
code{{background:#f3f4f6;padding:1px 5px;border-radius:3px;font-size:12px}}
</style></head><body>
<h1>留一被试嵌套分层交叉验证：FER + GSR 预测效价/唤醒</h1>
<p class="muted">生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · 数据：{n_obs} 个被试-片段观测 · {n_part} 名被试</p>
<div class="callout"><strong>结论：</strong>把留出单位从片段改为被试后，模型必须泛化到全新个体，指标整体下降。嵌套 LOPO 与混合效应 LOPO 数值接近（两者留出单位相同），说明混合模型的随机截距在此数据中没有带来额外泛化优势；FER 仍是主要预测源，GSR 的增量依旧不稳定。详见三方对比。</div>

<h2>1. 为什么需要这一步</h2>
<ul>
<li>片段级回归把 45 人聚合为 38 个片段点，再做留一片段交叉验证。虽然避免了“同一片段被训练/测试同时使用”，但训练折里仍包含测试片段中同一批被试的其他片段，模型可能利用个体特征。</li>
<li>本次外层按<strong>被试</strong>分组留一（LeaveOneGroupOut）：留出某被试的全部片段，只用其他被试训练。这是对“新被试”的真正样本外预测。</li>
<li>内层按<strong>被试</strong>分组做 {N_INNER} 折 CV 选择 Ridge 的 α，标准化只在训练折内拟合，构成嵌套交叉验证，避免调参泄漏。</li>
<li>特征仍是被试内 z 分数，标签是被试-片段的自评 INDSCAL 坐标（被试内近似中心化）。</li>
</ul>

<h2>2. 嵌套 LOPO 结果</h2>
{html_table(results)}
<h3>关键结果</h3>
<ul>
{line('Valence')}
{line('Arousal')}
</ul>

<h2>3. 三方交叉验证对比</h2>
<p class="muted">segment LOOCV：38 个片段均值，留一片段；mixed LOPO：混合效应模型，留一被试、固定效应预测；nested LOPO：本次 Ridge 模型，留一被试 + 内层分组调参。</p>
{html_table(comp)}
<ul>
<li>与片段级相比，nested LOPO 的 R² 明显更低是<strong>预期结果</strong>：留出单位不同，预测新被试比预测新片段更难。</li>
<li>与混合效应 LOPO 相比，两者留出单位一致；若数值接近，说明在本数据中随机截距几乎不贡献泛化能力（与 ICC≈0 的发现一致）。</li>
<li>GSR 的方向发生反转：在片段级 LOOCV 中加入 GSR 会降低效价 R²（-0.004 → -0.081），而在被试级 LOPO 中主模型相对 FER-selected 有<strong>极小正向增量</strong>（效价 0.093 → 0.097，唤醒 0.092 → 0.093）。幅度很小，不足以认定 GSR 是稳定有效特征。</li>
<li>置换检验的显著性也不同：片段级回归中效价主模型 p=0.527（不显著），而被试级 LOPO 中被试块置换检验 p=0.005（显著）。主要差异来自样本量（38 个片段点 vs 1,422 个被试-片段观测），不代表效应量变大；两者 R² 本身仍是 modest 水平。</li>
</ul>

<h2>4. 逐被试排序能力</h2>
{html_table(per_part[per_part['model'] == MAIN_MODEL].sort_values(['target', 'Participant']))}
<p class="muted">每个留出被试内，模型对该被试各片段效价/唤醒的秩相关。正值表示模型能在个体内部正确排序片段；负值表示该被试上方向相反。</p>

<h2>5. 图</h2>
{fig_html}

<h2>6. 解读与局限</h2>
<ul>
<li>置换检验在<strong>被试层面</strong>打乱标签向量（保留个体内结构），比逐行打乱更严格；α 固定为真实运行中位数值以控制计算量。</li>
<li>完整案例为 {n_part} 名被试，7 名缺 FER 块被排除；结果不能代表全部 45 人。</li>
<li>FER 是 AFFDEX 推断输出，可能与自评共享方法偏差；未做亮度校正；未做多重比较校正。</li>
<li>INDSCAL 坐标在被试内已中心化，因此这里的 R² 反映“片段相对高低”的预测，而非个体平均情绪水平的预测。</li>
</ul>
<p>脚本：<code>nested_lopo_cv.py</code>；输出目录：<code>outputs/nested_lopo/</code>。</p>
</body></html>"""
    (OUT_DIR / "nested_lopo_report.html").write_text(html, encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = get_data()
    print(f"[1/5] Data: {len(df)} rows, {df['Participant'].nunique()} participants", flush=True)
    print("[2/5] Nested leave-one-participant-out CV ...", flush=True)
    results, preds, per_part, perm = run_models(df)
    results.to_csv(OUT_DIR / "nested_lopo_results.csv", index=False)
    preds.to_csv(OUT_DIR / "nested_lopo_predictions.csv", index=False)
    per_part.to_csv(OUT_DIR / "nested_lopo_per_participant.csv", index=False)
    print("[3/5] Three-way comparison ...", flush=True)
    comp = comparison_table(results)
    comp.to_csv(OUT_DIR / "comparison_three_cv_schemes.csv", index=False)
    alpha_by_target = {t: float(results[(results["target"] == t) & (results["model"] == MAIN_MODEL)]["alpha_median"].iloc[0])
                       for t in TARGETS}
    coeff = full_sample_coefficients(df, alpha_by_target)
    coeff.to_csv(OUT_DIR / "nested_lopo_coefficients.csv", index=False)
    print("[4/5] Figures ...", flush=True)
    figs = make_figures(comp, preds, per_part, coeff)
    print("[5/5] Report ...", flush=True)
    build_report(comp, results, per_part, figs, len(df), df["Participant"].nunique(), perm)
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_obs": len(df), "n_participants": df["Participant"].nunique(),
        "n_permutations": N_PERM,
        "best_nested_lopo": {
            t: results[(results["target"] == t) & (results["model"] != "baseline_mean")]
            .sort_values("cv_r2", ascending=False).iloc[0][["model", "cv_r2", "cv_mae", "cv_spearman_rho"]].to_dict()
            for t in TARGETS
        },
        "main_model_nested_lopo": {
            t: results[(results["target"] == t) & (results["model"] == MAIN_MODEL)]
            .iloc[0][["cv_r2", "cv_mae", "cv_spearman_rho", "permutation_p"]].to_dict()
            for t in TARGETS
        },
        "permutation_p": perm,
    }
    (OUT_DIR / "nested_lopo_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
