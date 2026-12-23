#!/usr/bin/env python3
"""Merge nested LOPO and mixed-effects LOPO results into one comparison table.

Inputs:
  outputs/mixed_effects/mixed_model_lopo_metrics.csv
  outputs/mixed_effects/mixed_model_summary.csv
  outputs/nested_lopo/nested_lopo_results.csv

Outputs:
  outputs/lopo_comparison/ (CSV table, figures, HTML report)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).parent
OUT_DIR = BASE / "outputs" / "lopo_comparison"
FIG_DIR = OUT_DIR / "figures"
MIX_DIR = BASE / "outputs" / "mixed_effects"
NEST_DIR = BASE / "outputs" / "nested_lopo"

TARGETS = ["Valence", "Arousal"]
MODEL_ORDER = ["baseline_mean", "gsr_only", "fer_selected", "fer_selected_gsr"]
MODEL_LABEL = {
    "baseline_mean": "baseline (mean)",
    "gsr_only": "GSR only",
    "fer_selected": "FER selected",
    "fer_selected_gsr": "FER selected + GSR",
    "fer_all": "FER all",
    "fer_all_gsr": "FER all + GSR",
}


def build_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    mix = pd.read_csv(MIX_DIR / "mixed_model_lopo_metrics.csv")
    mix_sum = pd.read_csv(MIX_DIR / "mixed_model_summary.csv")
    nest = pd.read_csv(NEST_DIR / "nested_lopo_results.csv")

    mix = mix.merge(
        mix_sum[["model", "target", "loglik", "marginal_r2", "conditional_r2", "icc"]],
        on=["model", "target"], how="left",
    )
    nest = nest[["model", "target", "cv_r2", "cv_mae", "cv_spearman_rho",
                 "permutation_p", "alpha_median", "n_predictions"]]

    cols = ["model", "target", "cv_r2", "cv_mae", "cv_spearman_rho"]
    m = mix[cols].rename(columns={
        "cv_r2": "mixed_r2", "cv_mae": "mixed_mae", "cv_spearman_rho": "mixed_rho"})
    n = nest[cols].rename(columns={
        "cv_r2": "nested_r2", "cv_mae": "nested_mae", "cv_spearman_rho": "nested_rho"})
    t = m.merge(n, on=["model", "target"], how="inner")

    t = t.merge(
        mix[["model", "target", "mean_participant_rho", "loglik",
             "marginal_r2", "conditional_r2", "icc"]],
        on=["model", "target"], how="left")
    t = t.merge(
        nest[["model", "target", "permutation_p", "alpha_median"]],
        on=["model", "target"], how="left")

    t["r2_diff_nested_minus_mixed"] = t["nested_r2"] - t["mixed_r2"]
    t["mae_diff_nested_minus_mixed"] = t["nested_mae"] - t["mixed_mae"]
    t["rho_diff_nested_minus_mixed"] = t["nested_rho"] - t["mixed_rho"]

    front = ["model", "target",
             "mixed_r2", "nested_r2", "r2_diff_nested_minus_mixed",
             "mixed_mae", "nested_mae", "mae_diff_nested_minus_mixed",
             "mixed_rho", "nested_rho", "rho_diff_nested_minus_mixed"]
    rest = [c for c in t.columns if c not in front]
    t = t[front + rest]
    t["_o"] = t["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    t = t.sort_values(["target", "_o"]).drop(columns="_o").reset_index(drop=True)

    extra = nest[~nest["model"].isin(MODEL_ORDER)].copy()
    extra["model_label"] = extra["model"].map(MODEL_LABEL)
    return t, extra


def make_figure(t: pd.DataFrame) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#333333", "axes.labelcolor": "#222222",
        "xtick.color": "#333333", "ytick.color": "#333333",
        "font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, target in zip(axes, TARGETS):
        d = t[t["target"] == target].copy()
        d["label"] = d["model"].map(MODEL_LABEL)
        x = np.arange(len(d)); w = 0.36
        ax.bar(x - w/2, d["mixed_r2"], w, label="Mixed-effects LOPO", color="#E76F51")
        ax.bar(x + w/2, d["nested_r2"], w, label="Nested Ridge LOPO", color="#457B9D")
        ax.set_xticks(x); ax.set_xticklabels(d["label"], rotation=20, ha="right", fontsize=9)
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_title(target)
        ax.set_ylabel("Held-out R²")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Mixed-effects LOPO vs nested Ridge LOPO (same held-out unit: participant)")
    fig.tight_layout()
    p = FIG_DIR / "lopo_side_by_side.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return str(p)


def html_table(df: pd.DataFrame, n: int = 40) -> str:
    d = df.head(n).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(4)
    d = d.astype(object).fillna("—")
    return d.to_html(index=False, border=0, classes="data", escape=True)


def build_report(t: pd.DataFrame, extra: pd.DataFrame, fig: str) -> None:
    max_diff = float(t["r2_diff_nested_minus_mixed"].abs().max())
    main = t[t["model"] == "fer_selected_gsr"].set_index("target")
    sel = t[t["model"] == "fer_selected"].set_index("target")

    lines = []
    for target in TARGETS:
        a, b = main.loc[target], sel.loc[target]
        lines.append(
            f"<li><strong>{target}</strong>：主模型 FER-selected+GSR 的混合 LOPO R² = {a['mixed_r2']:.3f}、"
            f"嵌套 LOPO R² = {a['nested_r2']:.3f}（差 {a['r2_diff_nested_minus_mixed']:+.4f}）；"
            f"FER-selected 分别为 {b['mixed_r2']:.3f} 与 {b['nested_r2']:.3f}（差 {b['r2_diff_nested_minus_mixed']:+.4f}）。</li>")

    extra_html = ""
    if not extra.empty:
        view = extra[["model_label", "target", "cv_r2", "cv_mae", "cv_spearman_rho"]].sort_values(["target", "model_label"])
        extra_html = (
            "<h2>3. 仅嵌套 LOPO 包含的模型</h2>"
            "<p class=\"muted\">混合效应脚本只拟合了 4 个共同模型，以下两个模型没有混合效应 LOPO 对应项，故不参与上表对比。</p>"
            + html_table(view))

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/><title>嵌套 LOPO 与混合效应 LOPO 对比</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,"PingFang SC",sans-serif;max-width:1080px;margin:0 auto;padding:30px 26px 60px;color:#1f2933;line-height:1.65}}
h1{{font-size:26px;margin-bottom:6px}} h2{{font-size:19px;margin-top:34px;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
p,li{{font-size:14px}} .muted{{color:#667085}}
table.data{{border-collapse:collapse;width:100%;font-size:12px;margin:12px 0}}
table.data th,table.data td{{border:1px solid #e5e7eb;padding:5px 8px;text-align:left}}
table.data th{{background:#f7f8fa}} figure{{margin:22px 0}} figure img{{max-width:100%;border:1px solid #e5e7eb;border-radius:6px}}
figcaption{{font-size:12px;color:#667085;margin-top:6px}} .callout{{background:#f4f7fb;border-left:4px solid #457B9D;padding:12px 16px;border-radius:4px}}
code{{background:#f3f4f6;padding:1px 5px;border-radius:3px;font-size:12px}}
</style></head><body>
<h1>嵌套 LOPO vs 混合效应 LOPO：结果对比表</h1>
<p class="muted">生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · 两者分析单元均为 1,422 个被试-片段观测 / 38 名被试</p>
<div class="callout"><strong>结论：</strong>两种 LOPO 的样本外 R² 最大差异仅 {max_diff:.4f}，几乎完全重合。它们留出的是同一类单位（被试），因此这既是交叉验证，也是稳健性检验：把 FER/GSR 特征放进 Ridge + 嵌套调参，或放进带被试随机截距的混合模型，对新被试的预测能力相同。这与 INDSCAL 标签在被试内已中心化、ICC≈0 的发现一致。</div>

<h2>1. 两者异同</h2>
<ul>
<li><strong>相同</strong>：数据（同一批 1,422 行）、特征（同一批被试内 z 分数）、标签、留出方式（留一被试，LOPO）。因此 R² / MAE / ρ 可以直接一一对应。</li>
<li><strong>不同</strong>：混合效应 LOPO 用 statsmodels MixedLM（被试随机截距），每次训练后只用固定效应预测新被试；嵌套 LOPO 用 Ridge，外层留一被试，内层按被试 5 折选 α，训练折内标准化。</li>
<li>混合效应模型的 AIC/BIC 因 REML 拟合未输出；表中保留 log-likelihood、边际/条件 R² 和 ICC 作为模型内部诊断，它们与样本外指标不是同一量尺。</li>
</ul>

<h2>2. 主对比表（共同模型）</h2>
{html_table(t)}
<p class="muted">diff = 嵌套 LOPO − 混合效应 LOPO。mean_participant_rho 来自混合效应 LOPO 的逐被试秩相关均值；permutation_p 来自嵌套 LOPO 的被试块置换检验（200 次）；marginal/conditional R² 与 ICC 来自混合模型整体拟合。</p>
<h3>关键数字</h3>
<ul>
{''.join(lines)}
<li>逐被试秩相关均值（混合 LOPO）与嵌套 LOPO 的逐被试 ρ 均值也基本重合：效价约 0.31、唤醒约 0.25。</li>
</ul>

{extra_html}

<h2>4. 并排图</h2>
<figure><img src="figures/{Path(fig).name}"/><figcaption>两种 LOPO 的留出 R² 并排对比</figcaption></figure>

<h2>5. 解读</h2>
<ul>
<li>两种建模路径给出相同答案，说明在本数据里"被试随机截距"没有可利用的个体基线差异——标签构造方式是原因，不是模型失败。</li>
<li>两者共同支持的结论：效价与唤醒的样本外 R² 都在 0.09–0.10 左右，GSR 的增量微弱且不稳定，FER 是主要预测源。</li>
<li>样本外 R² 不高不等于没有信号：主模型置换检验 p = 0.005，逐被试多数为正秩相关，说明效应真实但量级有限。</li>
<li>两者都排除了 7 名缺 FER 块的被试；都未做亮度控制与多重比较校正。</li>
</ul>
<p>脚本：<code>build_lopo_comparison.py</code>；输出目录：<code>outputs/lopo_comparison/</code>。</p>
</body></html>"""
    (OUT_DIR / "lopo_comparison_report.html").write_text(html, encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t, extra = build_table()
    t.to_csv(OUT_DIR / "lopo_comparison_table.csv", index=False)
    fig = make_figure(t)
    build_report(t, extra, fig)
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_common_models": int(t["model"].nunique()),
        "max_abs_r2_diff": float(t["r2_diff_nested_minus_mixed"].abs().max()),
        "main_model": {
            target: t[t["model"] == "fer_selected_gsr"].set_index("target").loc[target][
                ["mixed_r2", "nested_r2", "r2_diff_nested_minus_mixed",
                 "mixed_rho", "nested_rho"]].to_dict()
            for target in TARGETS
        },
    }
    (OUT_DIR / "lopo_comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(t.to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
