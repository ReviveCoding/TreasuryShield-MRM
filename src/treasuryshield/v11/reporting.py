from __future__ import annotations

import html
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from .calibration import pit_values
from .common import FIG, QCOLS, REP, ROOT

plt.style.use("seaborn-v0_8-whitegrid")


def savefig(name: str) -> None:
    plt.tight_layout();plt.savefig(FIG/name,dpi=160,bbox_inches="tight");plt.close()


def heatmap(frame: pd.DataFrame, fmt: str = ".2f", annotate: bool = False, center: float | None = None) -> None:
    values=frame.to_numpy(float)
    vmax=np.nanmax(np.abs(values-center)) if center is not None and values.size else None
    plt.imshow(values,aspect="auto",cmap="coolwarm" if center is not None else "viridis",
               vmin=(center-vmax if vmax is not None else None),vmax=(center+vmax if vmax is not None else None))
    plt.colorbar();plt.xticks(range(len(frame.columns)),frame.columns,rotation=45,ha="right");plt.yticks(range(len(frame.index)),frame.index)
    if annotate and values.size<=100:
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                if np.isfinite(values[i,j]): plt.text(j,i,format(values[i,j],fmt),ha="center",va="center",fontsize=7,color="white")


def figures(final: pd.DataFrame, calibration: pd.DataFrame, pit: pd.DataFrame, seq: pd.DataFrame,
            slices: pd.DataFrame, inter: pd.DataFrame, tree_payload: dict, drift: pd.DataFrame,
            selective: pd.DataFrame, ranking: pd.DataFrame, challenger: pd.DataFrame,
            explanations: pd.DataFrame, stress: pd.DataFrame, monitoring: pd.DataFrame,
            classifier: pd.DataFrame, finals: dict[str,pd.DataFrame]) -> list[str]:
    names=[]
    def done(name): savefig(name);names.append(name)
    c=calibration[(calibration.scope=="overall")&(calibration["quantile"].isin(QCOLS))]
    for model,g in c.groupby("model"): plt.plot(g.nominal,g.empirical_coverage,marker="o",label=model)
    plt.plot([0,.9],[0,.9],"k--");plt.xlabel("Nominal quantile");plt.ylabel("Empirical coverage");plt.legend(fontsize=6,ncol=2);done("01_quantile_coverage_curve.png")
    q=final.groupby("report_period").apply(lambda x:pd.Series({"coverage":(x.actual<x.q05).mean(),"exceptions":(x.actual<x.q05).sum()}),include_groups=False).reset_index()
    plt.bar(q.report_period,q.coverage);plt.axhline(.05,color="red",ls="--");plt.xticks(rotation=45);plt.ylabel("Q05 exception rate");done("02_quarterly_q05_exception_chart.png")
    ordered=final.sort_values(["forecast_origin","bank_id"]);x=(ordered.actual<ordered.q05).to_numpy();runs=[];n=0
    for v in x:
        if v:n+=1
        elif n:runs.append(n);n=0
    if n:runs.append(n)
    plt.hist(runs,bins=np.arange(1,max(runs,default=1)+2)-.5);plt.xlabel("Consecutive exception run length");plt.ylabel("Count");done("03_exception_run_length.png")
    plt.hist(pit_values(final),bins=20,range=(0,1),density=True);plt.axhline(1,color="red",ls="--");plt.xlabel("Approximate PIT");done("04_pit_histogram.png")
    heat=calibration[(calibration.scope=="quarter")&calibration["quantile"].isin(QCOLS)&calibration.model.eq("B8_lightgbm_quantile")].pivot(index="quantile",columns="group",values="empirical_coverage")
    heatmap(heat,annotate=True);plt.xlabel("Quarter");done("05_calibration_heatmap.png")
    s=seq[seq["quantile"].eq("q05")].groupby("policy")[["pinball","baseline_pinball"]].mean();s.plot(kind="bar");plt.ylabel("Q05 pinball");done("06_sequential_recalibration.png")
    raw=pd.read_parquet(ROOT/"artifacts"/"stress_event_classification.parquet");te=raw[raw.split.eq("final_locked")]
    if te.empty: te=raw[raw.split.str.contains("final",case=False,na=False)]
    for definition,g in te.groupby("definition"):
        frac,mean=calibration_curve(g.event,g.probability,n_bins=10,strategy="quantile");plt.plot(mean,frac,marker="o",label=definition)
    plt.plot([0,1],[0,1],"k--");plt.legend();plt.xlabel("Predicted");plt.ylabel("Observed");done("07_stress_event_reliability.png")
    for num,(slice_name,title) in enumerate((("size_band","Size"),("cash_assets","Liquidity / deposit structure")),8):
        h=slices[(slices.slice_name==slice_name)&(slices.weighting=="equal_bank")].pivot_table(index="slice_value",values=["q05_pinball","q05_coverage"])
        heatmap(h,fmt=".3f",annotate=True);plt.title(title);done(f"{num:02d}_{slice_name}_heatmap.png")
    if not inter.empty:
        h=inter.pivot_table(index="slice_name",columns="slice_value",values="q05_pinball");heatmap(h);done("10_intersection_slice_heatmap.png")
    else: plt.text(.5,.5,"No intersections passed n >= 1,000",ha="center");plt.axis("off");done("10_intersection_slice_heatmap.png")
    plt.figure(figsize=(12,7));plt.text(.01,.99,tree_payload["rules"],family="monospace",va="top");plt.axis("off");done("11_error_tree.png")
    d=drift[drift.scope.eq("ood_decile")];plt.plot(d.mean_ood,d.q05_pinball,marker="o");plt.xlabel("Mean OOD score");plt.ylabel("Q05 pinball");done("12_ood_decile_vs_loss.png")
    d=drift[~drift.scope.isin(["final_all","ood_decile"])].groupby("scope").psi.mean();d.plot(marker="o");plt.xticks(rotation=45);plt.ylabel("Mean PSI");done("13_drift_timeline.png")
    plt.plot(selective.reviewed_share,selective.residual_q05_pinball,marker="o");plt.xlabel("Reviewed share");plt.ylabel("Residual Q05 pinball");done("14_selective_review_frontier.png")
    plt.plot(ranking.review_budget,ranking.event_capture,marker="o");plt.plot([0,1],[0,1],"k--");plt.xlabel("Review budget");plt.ylabel("Severe-outflow capture");done("15_top_k_capture.png")
    top=challenger.groupby("challenger").delta_q05_pinball_selected_minus_challenger.mean().sort_values();top.plot(kind="barh");plt.xlabel("Selected minus challenger Q05 loss");done("16_challenger_delta_by_slice.png")
    e=explanations[explanations.scope.eq("quarter")].pivot_table(index="feature",columns="group",values="importance").fillna(0);heatmap(e,center=0);done("17_feature_importance_stability.png")
    e=explanations[explanations.scope.eq("local")].head(25).sort_values("importance");plt.barh(np.arange(len(e)),e.importance);plt.yticks(np.arange(len(e)),(e["group"].astype(str)+": "+e.feature).tolist(),fontsize=6);done("18_local_explanation_examples.png")
    s=stress.groupby("analysis").delta_shortfall_vs_champion.apply(lambda x:np.mean(np.abs(x)));s.plot(kind="bar");plt.ylabel("Mean absolute shortfall probability delta");done("19_model_vs_scenario_uncertainty.png")
    s=stress[(stress.analysis=="scenario_assumption_uncertainty")].pivot_table(index="driver",columns="setting",values="delta_shortfall_vs_champion");s.plot(kind="barh");plt.xlabel("Delta shortfall probability");done("20_stress_driver_tornado.png")
    levels={"GREEN":0,"WATCH":1,"REVIEW":2,"RECALIBRATE":3,"REDEVELOP":4};plt.step(monitoring.quarter,monitoring.status.map(levels),where="mid");plt.yticks(list(levels.values()),list(levels));plt.xticks(rotation=45);done("21_monitoring_control_chart.png")
    champ=calibration[(calibration.scope=="quarter")&(calibration["quantile"]=="q05")].pivot(index="group",columns="model",values="pinball");heatmap(champ);plt.xlabel("Champion / challenger");done("22_champion_challenger_dashboard.png")
    return names


def html_table(frame: pd.DataFrame, limit: int=50) -> str:
    return frame.head(limit).to_html(index=False,border=0,float_format=lambda x:f"{x:.6g}")


def write_reports(data: dict[str,pd.DataFrame], findings: list[dict], figure_names:list[str]) -> list[str]:
    style="""<style>body{font-family:Segoe UI,Arial;max-width:1200px;margin:30px auto;color:#18222c}table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:6px;border-bottom:1px solid #ddd;text-align:left}h1,h2{color:#123b5d}.tag{background:#e8f1f8;padding:4px 8px;border-radius:5px}img{max-width:100%}.warn{border-left:5px solid #c47b00;padding:10px;background:#fff6e5}</style>"""
    common="<p class='warn'><b>Scientific status:</b> This is a v1.1 diagnostic validation extension. The original v1 locked result is unchanged. Post-hoc findings and pseudo-live recalibration are not new confirmatory holdout results.</p>"
    specs=[
      ("01_post_model_validation_report.html","Post-Model Validation Report",["calibration","slices","drift","selective","challenger"]),
      ("02_calibration_and_backtesting_report.html","Calibration and Distribution Backtesting",["calibration","pit","sequential","classifier"]),
      ("03_slicing_and_error_analysis_report.html","Slicing and Error Analysis",["slices","intersections","taxonomy","challenger"]),
      ("04_drift_ood_monitoring_report.html","Drift, OOD, and Monitoring",["drift","monitoring"]),
      ("05_decision_and_selective_review_report.html","Decision and Selective Review",["selective","ranking"]),
      ("06_stress_attribution_report.html","Stress Attribution",["stress"]),
      ("07_v1_1_executive_addendum.html","TreasuryShield v1.1 Executive Addendum",["calibration","slices","selective","stress","monitoring"]),
    ]
    outputs=[]
    for filename,title,keys in specs:
        parts=[f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>{style}</head><body><h1>{html.escape(title)}</h1>{common}"]
        if filename.startswith("07_"):
            parts.append("<h2>Evidence classification</h2><ul><li><b>Original v1 locked finding:</b> B8 LightGBM remains the frozen selected model; its locked metrics were not rewritten.</li><li><b>Prelock-frozen analyses:</b> slice cutoffs, OOD reference, error-tree rules, severe-outflow threshold, selective-review thresholds, and recalibration window.</li><li><b>New post-hoc diagnostics:</b> calibration, PIT, slices, errors, drift, explanations, stress attribution, and monitoring.</li><li><b>Exploratory operational replay:</b> R0–R6 use only strictly matured outcomes and do not replace v1.</li></ul>")
        for key in keys:
            frame=data[key];parts.append(f"<h2>{html.escape(key.replace('_',' ').title())}</h2><p>Rows stored: {len(frame):,}. The table below is a concise view; complete evidence is in Parquet and the v1.1 DuckDB.</p>{html_table(frame)}")
        parts.append("<h2>Findings and limitations</h2><ul>"+"".join(f"<li><b>{html.escape(f['finding'])}</b>: {html.escape(f['evidence'])} Remediation: {html.escape(f['remediation'])}</li>" for f in findings)+"</ul>")
        related=[n for n in figure_names if any(word in n for word in title.lower().split()[:2])][:3]
        parts.extend(f"<img src='../../figures/v1_1/{n}' alt='{n}'>" for n in related)
        parts.append("</body></html>");(REP/filename).write_text("".join(parts),encoding="utf-8");outputs.append(filename)
    manifest=f"""# TreasuryShield v1.1 reproducibility manifest

Generated: {datetime.now(timezone.utc).isoformat()}

## Scientific boundary

The v1 selection, prediction files, locked result, preregistration, reports, and results database were hashed before this extension. New evidence is stored under the v1.1 namespaces. Sequential recalibration is an exploratory pseudo-live replay with strict target maturity checks.

## Execution

`python -m treasuryshield.v11.pipeline`

## Evidence

- Freeze: `artifacts/v1_1_analysis/v1_freeze_manifest.json`
- Diagnostic database: `artifacts/v1_1_analysis/results_v1_1.duckdb`
- Audit: `artifacts/v1_1_analysis/v1_1_audit.json`
- Cutoffs: `artifacts/v1_1_analysis/slice_cutoffs_prelock.json`
- State: `.treasuryshield/v1_1_run_state.json`

## Assumptions

PIT uses a monotone piecewise-linear approximation from seven stored quantiles. Stress attribution is a common-random-number diagnostic on identical sampled profiles. Explanation reason codes use a prelock-fitted surrogate where persisted fitted LightGBM objects are unavailable; stored v1 gain importance is retained separately. No causal interpretation is warranted.
"""
    (REP/"08_v1_1_reproducibility_manifest.md").write_text(manifest,encoding="utf-8");outputs.append("08_v1_1_reproducibility_manifest.md")
    return outputs
