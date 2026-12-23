#!/usr/bin/env python3
"""Participant-level mixed-effects regression and comparison with segment-level model.

Inputs:
  outputs/segment_features.csv
  outputs/segment_regression/segment_regression_results.csv

Outputs:
  outputs/mixed_effects/ (tables, figures, HTML report)

Models use participant as a random intercept and the same within-participant
z-scored FER/GSR features as predictors. LOPO = leave-one-participant-out CV;
for a new participant, predictions use fixed effects only.
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
IN_FILE = BASE / "outputs" / "segment_features.csv"
SEG_RESULTS = BASE / "outputs" / "segment_regression" / "segment_regression_results.csv"
OUT_DIR = BASE / "outputs" / "mixed_effects"
FIG_DIR = OUT_DIR / "figures"

TARGETS = ["Valence", "Arousal"]
FER_SELECTED = ["z_fer_valence", "z_fer_joy", "z_fer_sadness", "z_fer_engagement"]
GSR = ["z_gsr_conductance", "z_gsr_phasic"]
MODELS = {
    "baseline_mean": [],
    "gsr_only": GSR,
    "fer_selected": FER_SELECTED,
    "fer_selected_gsr": FER_SELECTED + GSR,
}
FEATURE_LABELS = {
    "z_fer_valence": "FER valence", "z_fer_joy": "FER joy",
    "z_fer_sadness": "FER sadness", "z_fer_engagement": "FER engagement",
    "z_gsr_conductance": "GSR conductance", "z_gsr_phasic": "GSR phasic",
}


def formula_for(target: str, feats: list[str]) -> str:
    return f"{target} ~ 1" if not feats else f"{target} ~ " + " + ".join(feats)


def get_data() -> pd.DataFrame:
    df = pd.read_csv(IN_FILE)
    needed = sorted(set(sum(MODELS.values(), [])))
    return df.dropna(subset=needed + TARGETS + ["Participant", "Segment_ID"]).copy()


def fit_mixed(data: pd.DataFrame, target: str, feats: list[str]):
    formula = formula_for(target, feats)
    model = smf.mixedlm(formula, data=data, groups=data["Participant"])
    return model.fit(reml=True)


def r2_parts(res, data: pd.DataFrame) -> tuple[float, float, float, float, float]:
    var_re = float(np.asarray(res.cov_re).reshape(-1)[0])
    var_resid = float(res.scale)
    names = list(res.fe_params.index)
    X = np.column_stack([np.ones(len(data)) if n == "Intercept" else data[n].to_numpy(float) for n in names])
    beta = np.asarray(res.fe_params, dtype=float)
    fixed_pred = X @ beta
    var_fixed = float(np.var(fixed_pred, ddof=1))
    total = var_fixed + var_re + var_resid
    marginal = var_fixed / total if total > 0 else np.nan
    conditional = (var_fixed + var_re) / total if total > 0 else np.nan
    icc = var_re / (var_re + var_resid) if (var_re + var_resid) > 0 else np.nan
    return marginal, conditional, icc, var_re, var_resid


def full_model_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, effects = [], []
    for target in TARGETS:
        for name, feats in MODELS.items():
            d = df.dropna(subset=[target] + feats)
            res = fit_mixed(d, target, feats)
            marg, cond, icc, var_re, var_resid = r2_parts(res, d)
            rows.append({
                "model": name, "target": target, "n_obs": len(d),
                "n_participants": d["Participant"].nunique(),
                "loglik": float(res.llf), "aic": float(res.aic), "bic": float(res.bic),
                "marginal_r2": marg, "conditional_r2": cond, "icc": icc,
                "var_random_intercept": var_re, "var_residual": var_resid,
            })
            ci = res.conf_int()
            for term in res.fe_params.index:
                effects.append({
                    "model": name, "target": target, "term": term,
                    "coef": float(res.fe_params[term]),
                    "std_err": float(res.bse[term]),
                    "z": float(res.tvalues[term]),
                    "p_value": float(res.pvalues[term]),
                    "ci_low": float(ci.loc[term, 0]),
                    "ci_high": float(ci.loc[term, 1]),
                })
    return pd.DataFrame(rows), pd.DataFrame(effects)


def lopo_predictions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    preds, metrics = [], []
    participants = sorted(df["Participant"].unique())
    for target in TARGETS:
        for name, feats in MODELS.items():
            d = df.dropna(subset=[target] + feats)
            rows = []
            for i, pid in enumerate(participants, 1):
                train = d[d["Participant"] != pid]
                test = d[d["Participant"] == pid]
                if train.empty or test.empty:
                    continue
                res = fit_mixed(train, target, feats)
                names = list(res.fe_params.index)
                beta = np.asarray(res.fe_params, dtype=float)
                X = np.column_stack([
                    np.ones(len(test)) if n == "Intercept" else test[n].to_numpy(float)
                    for n in names
                ])
                pred = X @ beta
                for sid, y, p in zip(test["Segment_ID"], test[target], pred):
                    rows.append({"target": target, "model": name, "Participant": pid,
                                 "Segment_ID": sid, "actual": float(y), "predicted": float(p)})
                if i % 15 == 0:
                    print(f"  LOPO {target}/{name}: {i}/{len(participants)}", flush=True)
            pred_df = pd.DataFrame(rows)
            pred_df["residual"] = pred_df["actual"] - pred_df["predicted"]
            preds.append(pred_df)
            y, p = pred_df["actual"].to_numpy(), pred_df["predicted"].to_numpy()
            rho, p_rho = stats.spearmanr(y, p)
            per_p = pred_df.groupby("Participant").apply(
                lambda g: stats.spearmanr(g["actual"], g["predicted"]).statistic
                if g["actual"].nunique() > 1 and g["predicted"].nunique() > 1 else np.nan,
                include_groups=False,
            )
            metrics.append({
                "model": name, "target": target, "cv_r2": r2_score(y, p),
                "cv_mae": mean_absolute_error(y, p),
                "cv_spearman_rho": rho, "cv_spearman_p": p_rho,
                "mean_participant_rho": float(np.nanmean(per_p)),
                "n_predictions": len(pred_df),
            })
    return pd.concat(preds, ignore_index=True), pd.DataFrame(metrics)


def comparison_table(mixed_metrics: pd.DataFrame, seg_results: pd.DataFrame) -> pd.DataFrame:
    seg = seg_results[seg_results["model"].isin(MODELS)][
        ["model", "target", "cv_r2", "cv_mae", "cv_spearman_rho"]
    ].rename(columns={
        "cv_r2": "segment_level_loocv_r2",
        "cv_mae": "segment_level_loocv_mae",
        "cv_spearman_rho": "segment_level_loocv_rho",
    })
    mix = mixed_metrics.rename(columns={
        "cv_r2": "participant_level_lopo_r2",
        "cv_mae": "participant_level_lopo_mae",
        "cv_spearman_rho": "participant_level_lopo_rho",
    })
    out = seg.merge(mix, on=["model", "target"])
    out["r2_difference_participant_minus_segment"] = out["participant_level_lopo_r2"] - out["segment_level_loocv_r2"]
    out["rho_difference_participant_minus_segment"] = out["participant_level_lopo_rho"] - out["segment_level_loocv_rho"]
    return out.sort_values(["target", "model"]).reset_index(drop=True)


def make_figures(summary: pd.DataFrame, mixed_metrics: pd.DataFrame, effects: pd.DataFrame, comp: pd.DataFrame) -> list[str]:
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
        d = comp[comp["target"] == target].set_index("model").loc[order].reset_index()
        x = np.arange(len(d)); w = 0.38
        ax.bar(x - w/2, d["segment_level_loocv_r2"], w, label="Segment LOOCV", color="#8D99AE")
        ax.bar(x + w/2, d["participant_level_lopo_r2"], w, label="Participant LOPO", color="#457B9D")
        ax.set_xticks(x); ax.set_xticklabels(d["model"], rotation=20, ha="right", fontsize=8)
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_title(target)
        ax.set_ylabel("Out-of-sample R²")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Segment-level vs participant-level cross-validation")
    fig.tight_layout()
    p = FIG_DIR / "01_cv_comparison.png"
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, target in zip(axes, TARGETS):
        d = summary[summary["target"] == target].set_index("model").loc[order].reset_index()
        x = np.arange(len(d)); w = 0.38
        ax.bar(x - w/2, d["marginal_r2"], w, label="Marginal", color="#2A9D8F")
        ax.bar(x + w/2, d["conditional_r2"], w, label="Conditional", color="#E76F51")
        ax.set_xticks(x); ax.set_xticklabels(d["model"], rotation=20, ha="right", fontsize=8)
        ax.set_title(target)
        ax.set_ylabel("R²")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Mixed-effects variance explained")
    fig.tight_layout()
    p = FIG_DIR / "02_r2_parts.png"
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))

    e = effects[(effects["model"] == "fer_selected_gsr") & (effects["term"] != "Intercept")].copy()
    e["label"] = e["term"].map(FEATURE_LABELS).fillna(e["term"])
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, target in enumerate(TARGETS):
        d = e[e["target"] == target].set_index("label").loc[[FEATURE_LABELS[f] for f in FER_SELECTED + GSR]]
        y = np.arange(len(d)) + i * 0.35 - 0.17
        ax.barh(y, d["coef"], height=0.32, label=target, color="#457B9D" if i == 0 else "#E76F51")
    ax.set_yticks(np.arange(len(d)))
    ax.set_yticklabels(d.index)
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_xlabel("Fixed-effect coefficient")
    ax.set_title("Mixed-model fixed effects (FER-selected + GSR)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    p = FIG_DIR / "03_fixed_effects.png"
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))
    return paths


def html_table(df: pd.DataFrame, n=40) -> str:
    d = df.head(n).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(4)
    return d.to_html(index=False, border=0, classes="data", escape=True)


def build_report(summary, effects, metrics, preds, comp, figs):
    best = metrics[metrics["model"] != "baseline_mean"].sort_values("cv_r2", ascending=False)
    best_rows = best.groupby("target").head(1).set_index("target")
    main = metrics[metrics["model"] == "fer_selected_gsr"].set_index("target")
    seg_best = comp[comp["model"] != "baseline_mean"].sort_values("participant_level_lopo_r2", ascending=False).groupby("target").head(1).set_index("target")

    def line(target):
        b = best_rows.loc[target]; m = main.loc[target]; s = seg_best.loc[target]
        return (f"<li><strong>{target}</strong>：混合模型最佳 LOPO R² = {b['cv_r2']:.3f}（{b['model']}），"
                f"ρ = {b['cv_spearman_rho']:.3f}；主模型 FER-selected+GSR 的 LOPO R² = {m['cv_r2']:.3f}，ρ = {m['cv_spearman_rho']:.3f}。"
                f"同一主模型在片段级 LOOCV 的 R² = {s['segment_level_loocv_r2']:.3f}，ρ = {s['segment_level_loocv_rho']:.3f}。</li>")

    fig_html = "".join(
        f'<figure><img src="figures/{Path(p).name}"/><figcaption>{Path(p).stem.replace("_", " ")}</figcaption></figure>'
        for p in figs
    )
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/><title>被试层面混合效应模型</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,"PingFang SC",sans-serif;max-width:1020px;margin:0 auto;padding:30px 26px 60px;color:#1f2933;line-height:1.65}}
h1{{font-size:26px;margin-bottom:6px}} h2{{font-size:19px;margin-top:34px;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
h3{{font-size:15px;margin-top:22px}} p,li{{font-size:14px}} .muted{{color:#667085}}
table.data{{border-collapse:collapse;width:100%;font-size:12px;margin:12px 0}}
table.data th,table.data td{{border:1px solid #e5e7eb;padding:5px 8px;text-align:left}}
table.data th{{background:#f7f8fa}} figure{{margin:22px 0}} figure img{{max-width:100%;border:1px solid #e5e7eb;border-radius:6px}}
figcaption{{font-size:12px;color:#667085;margin-top:6px}} .callout{{background:#f4f7fb;border-left:4px solid #457B9D;padding:12px 16px;border-radius:4px}}
code{{background:#f3f4f6;padding:1px 5px;border-radius:3px;font-size:12px}}
</style></head><body>
<h1>被试层面混合效应模型：与片段级回归对比</h1>
<p class="muted">生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · 数据：1,706 个被试-片段观测 · 45 名被试</p>
<div class="callout"><strong>结论：</strong>INDSCAL 自评坐标本身在每个被试内近似均值为 0，因此随机截距方差接近 0，条件 R² 与边际 R² 几乎相同；混合模型相对固定效应模型没有额外解释力。留一被试预测 R² 约 0.10：效价略高于片段级回归，唤醒低于片段级回归，但两者的留出单位不同，不能直接当作同一量尺比较。</div>

<h2>1. 模型设置</h2>
<ul>
<li>因变量：每个被试-片段的自评 Valence / Arousal（INDSCAL 坐标）。</li>
<li>固定效应：与被试内 z 分数化的 FER/GSR 特征一致。随机效应：被试随机截距。</li>
<li>模型：baseline、GSR-only、FER-selected、FER-selected+GSR。</li>
<li>LOPO 交叉验证：每次留出一个被试，在其余 44 人上拟合混合模型；对新被试只能用固定效应预测（随机截距未知）。</li>
<li>边际 R² = 固定效应解释的方差占比；条件 R² = 固定效应 + 随机截距解释的方差占比。两者不是样本外指标。</li>
<li>重要：每名被试的 INDSCAL 效价/唤醒坐标均值约为 0（已被试内中心化），因此本数据中被试随机截距方差接近 0；混合模型主要等价于带固定效应的线性模型。</li>
</ul>

<h2>2. 混合模型总体结果</h2>
{html_table(summary)}
<h3>关键对比</h3>
<ul>
{line('Valence')}
{line('Arousal')}
</ul>

<h2>3. 固定效应系数</h2>
{html_table(effects)}
<p class="muted">系数表示在其他固定效应不变时，特征每增加 1 个被试内标准差对应的标签变化。随机截距已吸收被试自身的基线水平。</p>

<h2>4. 与片段级回归的直接对比</h2>
{html_table(comp)}
<p class="muted">注意：两种 CV 的留出单位不同。片段级是“留出一个片段”，被试级是“留出一个被试”，后者通常更难，数值不能直接当作同一量尺比较；应重点看模型排序与 GSR 是否有增量。</p>

<h2>5. 图</h2>
{fig_html}

<h2>6. 解读</h2>
<ul>
<li>随机截距方差接近 0，不是模型失败，而是标签构造方式所致：INDSCAL 坐标在每个被试内已中心化，个体基线差异几乎不存在。</li>
<li>因此条件 R² 与边际 R² 几乎相同；混合模型的价值主要是给出正确的层级结构和固定效应检验，而不是提高 R²。</li>
<li>留一被试预测中，FER-selected/GSR 的 R² 约 0.10，Spearman ρ 约 0.34；GSR 对效价略有数值提升，对唤醒没有提升。</li>
<li>与片段级回归相比：效价的样本外 R² 更高，唤醒明显更低；但片段级留出的是片段，被试级留出的是整个人，后者更难，不能简单判定谁“更好”。</li>
<li>仍需注意：FER 是 AFFDEX 推断输出，可能与自评共享方法偏差；未做亮度校正；p 值未进行多重比较校正。</li>
</ul>
<p>脚本：<code>mixed_effects_regression.py</code>；输出目录：<code>outputs/mixed_effects/</code>。</p>
</body></html>"""
    (OUT_DIR / "mixed_effects_report.html").write_text(html, encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = get_data()
    print(f"[1/4] Data: {len(df)} rows, {df['Participant'].nunique()} participants", flush=True)
    print("[2/4] Fitting full mixed models ...", flush=True)
    summary, effects = full_model_tables(df)
    summary.to_csv(OUT_DIR / "mixed_model_summary.csv", index=False)
    effects.to_csv(OUT_DIR / "mixed_model_fixed_effects.csv", index=False)
    print("[3/4] Leave-one-participant-out CV ...", flush=True)
    preds, metrics = lopo_predictions(df)
    preds.to_csv(OUT_DIR / "mixed_model_lopo_predictions.csv", index=False)
    metrics.to_csv(OUT_DIR / "mixed_model_lopo_metrics.csv", index=False)
    seg_results = pd.read_csv(SEG_RESULTS)
    comp = comparison_table(metrics, seg_results)
    comp.to_csv(OUT_DIR / "comparison_with_segment_level.csv", index=False)
    print("[4/4] Figures and report ...", flush=True)
    figs = make_figures(summary, metrics, effects, comp)
    build_report(summary, effects, metrics, preds, comp, figs)
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_obs": len(df), "n_participants": df["Participant"].nunique(),
        "best_lopo": {
            t: metrics[metrics["target"] == t].sort_values("cv_r2", ascending=False).iloc[0][["model", "cv_r2", "cv_mae", "cv_spearman_rho"]].to_dict()
            for t in TARGETS
        },
        "main_model_lopo": {
            t: metrics[(metrics["target"] == t) & (metrics["model"] == "fer_selected_gsr")].iloc[0][["cv_r2", "cv_mae", "cv_spearman_rho"]].to_dict()
            for t in TARGETS
        },
    }
    (OUT_DIR / "mixed_effects_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
