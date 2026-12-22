"""Reproducible, leakage-safe pipeline for "Soil as the Seismic Fuse".

Usage (from the repository root):
    python src/pipeline.py --data-dir data/raw                 # every step (first run ≈ 50–60 min on one CPU; cached afterwards)
    python src/pipeline.py --data-dir data/raw --steps eda xgb # only some steps (their prerequisites run too)
    python src/pipeline.py --data-dir data/raw --recompute     # ignore stored results and recompute everything

Outputs
    reports/metrics.json     every number quoted in the README, the notebooks and the presentation
    reports/figures/*.png    every figure
    results/                 extracted files and cached model results (not versioned)

The three notebooks call the same functions, so the numbers have a single source of truth.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")                         # scripts save figures without opening windows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                                 # noqa: E402
import pandas as pd                                # noqa: E402
from sklearn.cluster import KMeans                 # noqa: E402
from sklearn.decomposition import PCA              # noqa: E402
from sklearn.metrics import adjusted_rand_score, mean_absolute_error, r2_score, silhouette_score  # noqa: E402
from sklearn.mixture import GaussianMixture        # noqa: E402
from sklearn.model_selection import GroupKFold     # noqa: E402
from sklearn.preprocessing import StandardScaler   # noqa: E402

from rockml import SEED                            # noqa: E402
from rockml import data as D                       # noqa: E402
from rockml import extension as E                  # noqa: E402
from rockml import models as M                     # noqa: E402
from rockml import plots as P                      # noqa: E402
from rockml.cache import ResultCache, set_reproducible, sha256   # noqa: E402

STEPS = ["eda", "xgb", "bayes", "cann", "budget", "sensitivity", "curve", "extension", "checks"]


class Context(dict):
    """Everything a step produces: dataframes (ctx['fc_ok'] …), results (ctx['xgb'] …) and metrics (ctx.metrics)."""

    def __init__(self, data_dir="data/raw", workdir="results", figures="reports/figures", metrics="reports/metrics.json",
                 recompute=False, root=ROOT, verbose=True):
        super().__init__()
        root = Path(root)
        self.data_dir = (root / data_dir) if not Path(data_dir).is_absolute() else Path(data_dir)
        self.workdir = (root / workdir) if not Path(workdir).is_absolute() else Path(workdir)
        self.metrics_path = (root / metrics) if not Path(metrics).is_absolute() else Path(metrics)
        self.cache = ResultCache(self.workdir / "cache", recompute=recompute, verbose=verbose)
        self.metrics = {}
        self.verbose = verbose
        set_reproducible(SEED)
        P.apply_style()
        P.set_fig_dir((root / figures) if not Path(figures).is_absolute() else Path(figures))

    def log(self, *a):
        if self.verbose:
            print(*a)


def settlement_definition(s):
    """Map the free-text definitions of 'residual settlement' to three canonical ones."""
    s = str(s).lower()
    return "zero moment" if "moment" in s else "local minimum" if "minimum" in s else "zero shear" if "shear" in s else "not reported"


def _norm(name):
    return str(name).upper().replace("_", "").replace("-", "").replace(" ", "")


def _f(x, nd=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


# ============================================================================================ 1. data
def load(ctx):
    """Extract the needed files, build one tidy table per database, apply the physical constraints and the lineage."""
    if "fc_ok" in ctx:
        return ctx
    forcy_zip, fordy_tgz = D.find_archives(ctx.data_dir)
    ex = D.extract_archives(forcy_zip, fordy_tgz, ctx.workdir / "extracted")
    forcy, fordy, fnum, dnum, n_sent = D.read_tables(ex)
    fc, fd = D.build_tables(forcy, fordy, fnum, dnum)
    fc_flags, fd_flags = D.audit(fc), D.audit(fd)
    lin, fc_ok, fd_ok = D.lineage(fc, fd, fc_flags, fd_flags)
    fc_ok, fd_ok = D.add_soil_features(fc_ok), D.add_soil_features(fd_ok)
    fc_ok["settlement_definition"] = fc_ok["settlement_at"].map(settlement_definition)
    shared = {_norm(s) for s in fc_ok["series"]}
    fd_ok["series_in_forcy"] = fd_ok["series"].map(lambda s: _norm(s) in shared)   # same test series in both databases
    ctx.update(extracted=ex, archives=(forcy_zip, fordy_tgz), forcy=forcy, fordy=fordy, fc=fc, fd=fd,
               fc_flags=fc_flags, fd_flags=fd_flags, lineage=lin, fc_ok=fc_ok, fd_ok=fd_ok)
    to_proto = (fc["centrifuge"] == 1) & (fc["reported_at"] == "model")
    removed = lin["FoRCy packets"].shift(1) - lin["FoRCy packets"]
    removed_d = lin["FoRDy events"].shift(1) - lin["FoRDy events"]
    ctx.metrics["data"] = {
        "forcy_packets_published": int(len(forcy)), "forcy_columns": int(forcy.shape[1]),
        "fordy_events_published": int(len(fordy)),
        "sentinel_cells": n_sent, "sentinel_share": _f(n_sent / forcy.size, 3),
        "G1_impossible_AAc": int(fc_flags.iloc[:, 0].sum()), "G2_flagged": int(fc_flags.iloc[:, 1].sum()),
        "G5_removed": int(fc_flags.iloc[:, 2].sum()),
        "removed_missing_rotation_or_settlement": int(removed.iloc[3]), "removed_on_clay": int(removed.iloc[4]),
        "fordy_removed_missing": int(removed_d.iloc[3]), "fordy_removed_on_clay": int(removed_d.iloc[4]),
        "tests_on_clay_flagged": {"FoRCy": int(fc["on_clay"].sum()), "FoRDy": int(fd["on_clay"].sum()),
                                  "total": int(fc["on_clay"].sum() + fd["on_clay"].sum())},
        "converted_model_to_prototype_scale": int(to_proto.sum()),
        "converted_series": sorted(fc.loc[to_proto, "series"].unique().tolist()),
        "settlement_definitions": int(fc_ok["settlement_definition"].nunique()),
        "settlement_definition_by_series": fc_ok.groupby("series")["settlement_definition"].first().to_dict(),
        "laboratories": int(fc_ok["facility"].nunique()),
        "campaigns_per_laboratory": fc_ok.groupby("facility")["series"].nunique().to_dict(),
        "fordy_series_also_in_forcy": sorted(fd_ok.loc[fd_ok["series_in_forcy"], "series"].unique().tolist()),
        "fordy_events_series_also_in_forcy": int(fd_ok["series_in_forcy"].sum()),
        "forcy_packets_used": int(len(fc_ok)), "forcy_events_used": int(fc_ok["event"].nunique()),
        "forcy_campaigns": int(fc_ok["series"].nunique()),
        "fordy_events_used": int(len(fd_ok)), "fordy_campaigns": int(fd_ok["series"].nunique()),
        "largest_campaign": fc_ok["series"].value_counts().index[0],
        "largest_campaign_share": _f(fc_ok["series"].value_counts(normalize=True).iloc[0], 3),
        "sands": sorted(fc_ok["sand"].unique().tolist()),
        "archives_sha256": {Path(p).name: sha256(p) for p in (forcy_zip, fordy_tgz)}}
    ctx.log(f"data: {len(fc_ok)} FoRCy packets ({fc_ok['series'].nunique()} campaigns), {len(fd_ok)} FoRDy events")
    return ctx


# ============================================================================================ 2. exploratory analysis
CORR_COLS = ["sL", "lth", "lAAc", "MVL", "DL", "centrifuge", "Dr", "IR", "rho", "w", "lq", "lL"]
CORR_NAMES = {"sL": "s/L (target)", "lth": "log θ_cum", "lAAc": "log A/Ac", "MVL": "M/VL", "DL": "D/L",
              "centrifuge": "centrifuge", "Dr": "Dr", "IR": "I_R", "rho": "ρ", "w": "w", "lq": "log q", "lL": "log L"}


def eda_overview(ctx, draw=True):
    """Schematic, constraint checks, univariate, bivariate and correlation views, and the density deep dive."""
    load(ctx)
    fc, fc_ok = ctx["fc"], ctx["fc_ok"]
    obs = D.campaign_table(fc_ok)
    g7 = D.g7_table(fc_ok)
    d = fc_ok.assign(rate=fc_ok["sL"] / np.sqrt(fc_ok["th_cum"]), lq=np.log10(fc_ok["q"]), lL=np.log10(fc_ok["L"]))
    p = d[(d["series"] == "P2011SQF") & (d["q"].round(1) == 43.8)].groupby("Dr")["rate"].median()
    within = {s: g[["Dr", "rate"]].corr("spearman").iloc[0, 1] for s, g in d.groupby("series") if g["Dr"].nunique() > 1}
    if draw:
        P.draw_schematic()
        P.fig_data_checks(fc, ctx["fc_flags"].iloc[:, 0])
        P.fig_univariate(fc_ok)
        P.fig_campaigns(fc_ok, obs.index.tolist())
        P.fig_correlations(d, CORR_COLS, CORR_NAMES)
        P.fig_density_deep_dive(fc_ok)
    ctx["eda_overview"] = dict(campaigns=obs, g7=g7, density_P2011SQF_equal_load=p, density_within=pd.Series(within))
    ctx.metrics.setdefault("eda", {}).update({
        "negative_settlement_packets": int((fc_ok["sL"] < 0).sum()),
        "spearman_Dr_rate_pooled": _f(d[["Dr", "rate"]].corr("spearman").iloc[0, 1], 2),
        "spearman_Dr_rate_within": {k: _f(v, 2) for k, v in within.items()},
        "P2011SQF_rate_equal_load": {str(int(k)): _f(v, 2) for k, v in p.items()},
        "P2011SQF_rate_change_65_to_93": _f(p.loc[93.0] / p.loc[65.0] - 1, 2),
        "g7_series_consistent": g7[g7["consistent"] >= 0.5].reset_index()["series"].tolist(),
        "g7_series_inconsistent": g7[g7["consistent"] < 0.5].reset_index()["series"].tolist()})
    return ctx["eda_overview"]


def eda_clusters(ctx):
    """k-means and Gaussian mixtures on the test conditions (one row per distinct set-up), and PCA."""
    load(ctx)
    fc_ok = ctx["fc_ok"]
    obs = D.campaign_table(fc_ok)
    cond_cols = ["q", "Dr", "L", "lAAc", "DL", "MVL", "centrifuge"]
    U = fc_ok.drop_duplicates(subset=["series"] + cond_cols).reset_index(drop=True)   # one row per distinct set-up
    Xc = U[cond_cols].copy()
    Xc[["q", "L"]] = np.log10(Xc[["q", "L"]])
    Xc_s = StandardScaler().fit_transform(Xc)
    ks = list(range(2, 13))
    inertia, bic, sil, ari_km, ari_gmm, labels = [], [], [], [], [], {}
    for k in ks:
        km = KMeans(k, n_init=20, random_state=SEED).fit(Xc_s)
        gm = GaussianMixture(k, covariance_type="diag", n_init=5, random_state=SEED, reg_covar=1e-4).fit(Xc_s)
        inertia.append(km.inertia_)
        bic.append(gm.bic(Xc_s))
        sil.append(silhouette_score(Xc_s, km.labels_))
        labels[k] = km.labels_
        ari_km.append(adjusted_rand_score(U["series"], km.labels_))
        ari_gmm.append(adjusted_rand_score(U["series"], gm.predict(Xc_s)))
    x_ = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
    y_ = (np.array(inertia) - min(inertia)) / (max(inertia) - min(inertia))
    k_sel = ks[int(np.argmax(np.abs(y_ - (1 - x_))))]                    # knee of the inertia curve (Satopää et al. 2011)
    P.fig_clustering(ks, inertia, bic, sil, ari_km, ari_gmm, U["series"].nunique(), k_sel)
    Z = PCA(2, random_state=SEED).fit_transform(Xc_s)
    P.fig_clusters_plane(Z, U["series"].values, labels[k_sel], k_sel, obs.index.tolist())
    crosstab = pd.crosstab(U["series"], labels[k_sel] + 1).rename_axis(index="campaign", columns="cluster")
    # stability: the same k-means with 20 other random seeds — how often is the partition identical (ARI = 1)?
    stab = [adjusted_rand_score(labels[k_sel], KMeans(k_sel, n_init=20, random_state=s).fit(Xc_s).labels_) for s in range(20)]

    dr_cols = {"lq": "log10 q", "lL": "log10 L", "lAAc": "log10 A/Ac", "DL": "D/L", "MVL": "M/VL",
               "centrifuge": "centrifuge", "Dr": "Dr", "IR": "I_R", "rho": "rho", "w": "w"}
    Xd = fc_ok.assign(lq=np.log10(fc_ok["q"]), lL=np.log10(fc_ok["L"]))[list(dr_cols)]
    pca = PCA(random_state=SEED).fit(StandardScaler().fit_transform(Xd))
    ev = pca.explained_variance_ratio_
    load_ = pd.DataFrame(pca.components_[:3].T, index=list(dr_cols.values()), columns=["PC1", "PC2", "PC3"])
    P.fig_pca(ev, load_)
    ctx["eda_clusters"] = dict(configs=U, crosstab=crosstab, k_sel=k_sel, pca_ev=ev, pca_load=load_, stability=stab,
                               scores=pd.DataFrame({"k": ks, "inertia": inertia, "BIC (GMM)": bic, "silhouette": sil,
                                                    "ARI k-means": ari_km, "ARI GMM": ari_gmm}).set_index("k"))
    i = ks.index(k_sel)
    ctx.metrics.setdefault("eda", {}).update({
        "distinct_configurations": int(len(U)), "k_elbow": int(k_sel), "ari_at_elbow": _f(ari_km[i], 2),
        "silhouette_at_elbow": _f(sil[i], 2), "max_ari_kmeans": _f(max(ari_km), 2), "k_best_silhouette": int(ks[int(np.argmax(sil))]),
        "k_best_bic": int(ks[int(np.argmin(bic))]), "seed_stability_ari_min": _f(min(stab), 2),
        "pca_explained_variance_first4": [_f(v, 3) for v in ev[:4]]})
    ctx.log(f"eda: k = {k_sel} clusters, ARI with campaigns {ari_km[i]:.2f}")
    return ctx["eda_clusters"]


def step_eda(ctx):
    eda_overview(ctx)
    eda_clusters(ctx)
    return ctx


# ============================================================================================ 3. XGBoost
def step_xgb(ctx):
    """XGBoost with monotone constraints under three validations; seed robustness; SHAP; error profile per campaign."""
    load(ctx)
    fc_ok, fd_ok, cache = ctx["fc_ok"], ctx["fd_ok"], ctx.cache
    y, X = fc_ok["sL"].values, fc_ok[M.COLS].values.astype(float)
    SK, SU = M.splits_known(fc_ok), M.splits_unseen(fc_ok)
    preds = dict(cache.cached("xgb_mono_preds", lambda: {"known series": M.xgb_oof(fc_ok, SK),
                                                         "unseen series": M.xgb_oof(fc_ok, SU)}, fc_ok[M.COLS], y, M.MONO))
    model_all = M.make_xgb().fit(X, y)                                         # trained on FoRCy only
    yd = fd_ok["sL"].values
    preds["earthquake tests"] = model_all.predict(fd_ok[M.COLS].values.astype(float))
    skill = pd.DataFrame({k: M.skill(yd if k == "earthquake tests" else y, p) for k, p in preds.items()}).T
    skill.loc["training data (in-sample)"] = M.skill(y, model_all.predict(X))      # for the over-fitting check

    def seed_block():
        rows = []
        for sd in [0, 1, 2]:
            for name, splits in [("known series", SK), ("unseen series", SU)]:
                rows.append(dict(seed=sd, test=name, R2=r2_score(y, M.xgb_oof(fc_ok, splits, seed=sd))))
        return pd.DataFrame(rows)
    seeds = cache.cached("xgb_seeds", seed_block, fc_ok[M.COLS], y, M.MONO).pivot(index="seed", columns="test", values="R2")
    SV = M.shap_values(model_all, X)
    share = M.shap_shares(SV)
    P.fig_xgb_three_tests(preds, y, yd)
    P.fig_shap(SV, X, [M.NAMES[c] for c in M.COLS], share)
    per_campaign = (pd.DataFrame({"series": fc_ok["series"].values, "err": preds["unseen series"] - y})
                    .groupby("series")["err"].agg(MAE=lambda e: np.abs(e).mean(), bias="mean", packets="size")
                    .sort_values("MAE", ascending=False))
    ctx["xgb"] = dict(preds=preds, skill=skill, seeds=seeds, shap=SV, share=share, model=model_all, per_campaign=per_campaign)
    ctx.metrics["xgb"] = {
        "train_in_sample": {k: _f(v, 3) for k, v in skill.loc["training data (in-sample)", ["R2", "MAE"]].items()},
        "known": {k: _f(v, 3) for k, v in skill.loc["known series", ["R2", "MAE"]].items()},
        "unseen": {k: _f(v, 3) for k, v in skill.loc["unseen series", ["R2", "MAE"]].items()},
        "earthquake": {k: _f(v, 3) for k, v in skill.loc["earthquake tests", ["R2", "MAE"]].items()},
        "seed_spread_R2": {c: _f(seeds[c].max() - seeds[c].min(), 3) for c in seeds.columns},
        "shap_share": {k: _f(v, 3) for k, v in share.items()},
        "worst_campaign_unseen": per_campaign.index[0], "worst_campaign_MAE": _f(per_campaign["MAE"].iloc[0], 2),
        "earthquake_by_overlap": {lab: {k: _f(v, 3) for k, v in M.skill(yd[m], preds["earthquake tests"][m]).items()}
                                  for lab, m in [("series also in FoRCy", fd_ok["series_in_forcy"].values),
                                                 ("other series", ~fd_ok["series_in_forcy"].values)]}}
    ctx.log(f"xgb: R2 known {skill.loc['known series','R2']:.2f} | unseen {skill.loc['unseen series','R2']:.2f} | "
            f"earthquake {skill.loc['earthquake tests','R2']:.2f}")
    return ctx["xgb"]


# ============================================================================================ 4. Bayesian hierarchical model
def _posterior_table(res):
    po = res["post"]
    xs = po["xi"].reshape(-1, len(res["cols"])) * res["sc"]
    rows = [dict(parameter=f"ξ[{c}]", mean=xs[:, j].mean(), sd=xs[:, j].std(), **{"P(>0)": np.mean(xs[:, j] > 0)},
                 r_hat=M.rhat(po["xi"][:, :, j]), ess=M.ess(po["xi"][:, :, j])) for j, c in enumerate(res["cols"])]
    for k in ["tau", "sig", "nu"]:
        rows.append(dict(parameter=k, mean=po[k].mean(), sd=po[k].std(), **{"P(>0)": 1.0}, r_hat=M.rhat(po[k]), ess=M.ess(po[k])))
    return pd.DataFrame(rows).set_index("parameter")


def step_bayes(ctx):
    """Fit without/with soil terms; laboratory factors; coverage under both validations; transfer to FoRDy."""
    load(ctx)
    fc_ok, fd_ok, cache = ctx["fc_ok"], ctx["fd_ok"], ctx.cache
    deps = fc_ok[M.BAYES_DEP]
    B = {}
    for soil in [False, True]:
        B[soil] = cache.cached(f"bayes_full_{int(soil)}", lambda: M.bayes_fit(fc_ok, soil)[0], deps, soil, "v1")
    tables = {soil: _posterior_table(B[soil]) for soil in B}
    res, labs = B[False], B[False]["labs"]
    po = res["post"]
    fac = np.exp(po["b"].reshape(-1, len(labs)))
    q = np.percentile(fac, [5, 50, 95], axis=0)
    order = np.argsort(q[1])
    qs = np.percentile(np.exp(B[True]["post"]["b"].reshape(-1, len(labs))), [5, 50, 95], axis=0)
    m_ = M.model_of(fc_ok, False, labs)
    grid = pd.DataFrame({"th_cum": np.linspace(0.005, 1.0, 60), "AAc": 4.0, "DL": 0.0, "centrifuge": 1})
    Phi_g = M.bayes_library(grid, False).values
    bands = {}
    for lab_name, lab in [("a campaign never seen (90 % band)", None),
                          (f"known campaign that settles least: {labs[order[0]]}", order[0]),
                          (f"known campaign that settles most: {labs[order[-1]]}", order[-1])]:
        bands[lab_name] = np.percentile(M.predict(m_, po, Phi_g, lab)[0], [5, 50, 95], axis=0)
    P.fig_lab_factors(labs, q, qs, order, grid["th_cum"].values, bands)
    tau0, tau1 = po["tau"].mean(), B[True]["post"]["tau"].mean()
    lab_table = pd.DataFrame({"laboratory": fc_ok.groupby("series")["facility"].first().reindex(labs).values,
                              "median factor": q[1], "5 %": q[0], "95 %": q[2],
                              "packets": fc_ok["series"].value_counts().reindex(labs).values}, index=labs).iloc[order]
    davis = lab_table[lab_table["laboratory"] == "UC Davis"]["median factor"]
    if "xgb" not in ctx:
        step_xgb(ctx)
    bias = ctx["xgb"]["per_campaign"]["bias"].reindex(lab_table.index)
    sign_match = int((np.sign(bias) == -np.sign(np.log(lab_table["median factor"]))).sum())   # factor > 1 ↔ under-predicted

    BCV = {"known": M.splits_known(fc_ok), "unseen": M.splits_unseen(fc_ok)}
    deps_cv = fc_ok[M.BAYES_DEP + ["event"]]
    QCV, RH = {}, {}
    for scheme in BCV:
        Qm = np.zeros((len(M.LEVELS), len(fc_ok)))
        for k in range(len(BCV[scheme])):
            r = cache.cached(f"bayes_cv_{scheme}_0_{k}", lambda: M.bayes_cv_fold(fc_ok, BCV[scheme], scheme, False, k),
                             deps_cv, scheme, False, k, "v1")
            Qm[:, r["idx"]] = r["q"]
            RH[(scheme, k)] = r["rhat"]
        QCV[scheme] = Qm
    yv = fc_ok["sL"].values
    L = list(M.LEVELS)
    cv_rows = []
    for scheme, Qm in QCV.items():
        med = Qm[L.index(50)]
        cv_rows.append({"validation": "known campaigns (GroupKFold by event)" if scheme == "known" else "new campaign (GroupKFold by series)",
                        "inside 90 % band [%]": 100 * M.coverage(Qm, yv, 5, 95), "inside 50 % band [%]": 100 * M.coverage(Qm, yv, 25, 75),
                        "median width of 90 % band [% of L]": np.median(Qm[-1] - Qm[0]),
                        "R² of the median": r2_score(yv, med), "MAE of the median [% of L]": mean_absolute_error(yv, med),
                        "folds with r̂(τ) > 1.05": sum(RH[(scheme, k)] > 1.05 for k in range(len(BCV[scheme])))})
    cv_table = pd.DataFrame(cv_rows).set_index("validation")
    curves = []
    for scheme, label in [("known", "known campaigns"), ("unseen", "new campaign")]:
        nom = [100 - 2 * lo for lo in M.LEVELS[M.LEVELS < 50]]
        curves.append((label, nom, [100 * M.coverage(QCV[scheme], yv, lo, 100 - lo) for lo in M.LEVELS[M.LEVELS < 50]]))
    P.fig_calibration(curves, QCV["unseen"], yv, M.LEVELS)
    inside = (yv >= QCV["unseen"][0]) & (yv <= QCV["unseen"][-1])
    cov_campaign = (pd.DataFrame({"series": fc_ok["series"].values, "inside": inside}).groupby("series")["inside"]
                    .agg(["mean", "size"]).rename(columns={"mean": "inside 90 % band", "size": "packets"})
                    .sort_values("inside 90 % band"))

    yd_fd = np.zeros((4000, len(fd_ok)))
    for j, s in enumerate(fd_ok["series"].unique()):                   # every FoRDy test series = a campaign never seen
        ii = np.where(fd_ok["series"].values == s)[0]
        yd_fd[:, ii], _ = M.predict(m_, po, M.bayes_library(fd_ok.iloc[ii], False).values, None, rng=np.random.default_rng(j))
    Qfd = np.percentile(yd_fd, M.LEVELS, axis=0)
    yfd = fd_ok["sL"].values
    P.fig_fordy_bands(Qfd, yfd, M.LEVELS)
    shared_m = fd_ok["series_in_forcy"].values
    fordy_overlap = {lab: _f(100 * np.mean((yfd[m] >= Qfd[0][m]) & (yfd[m] <= Qfd[-1][m])), 1)
                     for lab, m in [("series also in FoRCy", shared_m), ("other series", ~shared_m)]}
    fordy = {"inside 90 % band [%]": 100 * M.coverage(Qfd, yfd, 5, 95), "inside 50 % band [%]": 100 * M.coverage(Qfd, yfd, 25, 75),
             "R² of the median": r2_score(yfd, Qfd[L.index(50)]), "median width of 90 % band [% of L]": np.median(Qfd[-1] - Qfd[0])}

    xs = B[True]["post"]["xi"].reshape(-1, len(B[True]["cols"])) * B[True]["sc"]
    j = B[True]["cols"].index("√θ·Dr")
    ctx["bayes"] = dict(fits=B, tables=tables, lab_table=lab_table, cv=cv_table, QCV=QCV, cov_campaign=cov_campaign,
                        fordy=fordy, Qfd=Qfd, curves=curves)
    w_known, w_new = cv_table.iloc[0]["median width of 90 % band [% of L]"], cv_table.iloc[1]["median width of 90 % band [% of L]"]
    ctx.metrics["bayes"] = {
        "tau": _f(tau0, 2), "typical_lab_factor": _f(np.exp(tau0), 1), "extreme_lab_ratio": _f(q[1].max() / q[1].min(), 0),
        "tau_with_soil": _f(tau1, 2), "soil_share_of_lab_variance": _f(1 - (tau1 / tau0) ** 2, 3),
        "density_coefficient": _f(xs[:, j].mean(), 2), "density_coefficient_sd": _f(xs[:, j].std(), 2),
        "P_denser_settles_less": _f(np.mean(xs[:, j] < 0), 3),
        "rhat_tau": {"without_soil": _f(B[False]["info"]["rhat_tau"], 3), "with_soil": _f(B[True]["info"]["rhat_tau"], 3)},
        "coverage90_known": _f(cv_table.iloc[0]["inside 90 % band [%]"], 1), "coverage90_new": _f(cv_table.iloc[1]["inside 90 % band [%]"], 1),
        "coverage50_new": _f(cv_table.iloc[1]["inside 50 % band [%]"], 1), "coverage90_earthquake": _f(fordy["inside 90 % band [%]"], 1),
        "R2_median_new": _f(cv_table.iloc[1]["R² of the median"], 2), "MAE_median_new": _f(cv_table.iloc[1]["MAE of the median [% of L]"], 2),
        "band_width_known": _f(w_known, 2), "band_width_new": _f(w_new, 2), "band_widening_factor": _f(w_new / w_known, 1),
        "worst_covered_campaigns": {k: _f(100 * v, 0) for k, v in cov_campaign["inside 90 % band"].head(3).items()},
        "factor_range_within_UC_Davis": _f(davis.max() / davis.min(), 1), "UC_Davis_campaigns": int(len(davis)),
        "xgb_bias_sign_matches_campaign_factor": f"{sign_match} of {len(lab_table)}",
        "coverage90_earthquake_by_overlap": fordy_overlap}
    ctx.log(f"bayes: tau {tau0:.2f} (x{np.exp(tau0):.1f}); coverage known/new/earthquake "
            f"{ctx.metrics['bayes']['coverage90_known']}/{ctx.metrics['bayes']['coverage90_new']}/{ctx.metrics['bayes']['coverage90_earthquake']} %")
    return ctx["bayes"]


# ============================================================================================ 5. loops and CANN
def step_cann(ctx):
    """Moment–rotation loops, constraints G3/G4, published laws, the CANN macro-element and its validation on new campaigns."""
    load(ctx)
    fc, cache = ctx["fc"], ctx.cache
    meta, files = D.record_index(fc, ctx["extracted"])
    loops = cache.cached("loops", lambda: D.loops_table(meta, files), meta[["th_file", "Dr", "AAc"]], sorted(files))
    loops, guards = D.loop_guards(loops)
    LV = loops[loops["valid"]].copy()
    LV["K_dS_pred"], LV["K_dS_meas"] = M.desilva_K(LV["theta_a"]), LV["K"] / 2
    LV["beta_dS_pred"] = M.desilva_beta(LV["theta_a"], LV["AAc"])
    inK, inB = LV["AAc"] <= 10, LV["AAc"].between(3, 10)                # validity ranges of the two laws
    P.fig_desilva(LV, inK, inB)
    dsK = LV[inK].groupby("sand")[["K_dS_meas", "K_dS_pred"]].apply(lambda g: M.agree(g["K_dS_meas"], g["K_dS_pred"]))
    dsB = LV[inB].groupby("sand")[["beta", "beta_dS_pred"]].apply(lambda g: M.agree(g["beta"], g["beta_dS_pred"]))

    LT, TH, MM, OK = cache.cached("loop_tensor", lambda: M.loop_tensor(meta, files, loops),
                                  meta[["th_file", "Dr", "AAc"]], sorted(files), M.N_SEG, M.N_PT)
    data = M.LoopData(LT.copy(), TH, MM, OK)
    LT = data.LT
    state_all, loss_all = cache.cached("cann_all", lambda: M.fit_cann(data, np.arange(len(LT))), LT, TH, MM, "v1")
    ALL = np.arange(len(LT))
    MP, PAR = M.predict_cann(data, state_all, ALL)
    for k in ["cap", "th_ref", "eta"]:
        LT[k] = PAR[k]
    LT["nrmse_fit"] = M.nrmse(data, ALL, MP)
    P.fig_cann_loops(LT, TH, MM, MP, OK)
    P.fig_cann_parameters(LT)
    rho_eta = LT[["eta", "AAc", "Dr", "DL"]].corr("spearman")["eta"].drop("eta")

    n_ser = LT["series"].nunique()
    gkf = list(GroupKFold(n_ser).split(LT, groups=LT["series"]))
    cv = {}
    for use_inputs in [True, False]:
        for k in range(n_ser):
            def fold(use_inputs=use_inputs, k=k):
                tr, te = gkf[k]
                st, _ = M.fit_cann(data, tr, use_inputs=use_inputs)
                mp, p_ = M.predict_cann(data, st, te, use_inputs=use_inputs)
                return dict(idx=te, nrmse=M.nrmse(data, te, mp), cyc=M.cycles_of(data, te, mp), eta=p_["eta"])
            cv[(use_inputs, k)] = cache.cached(f"cann_cv_{int(use_inputs)}_{k}", fold, LT, TH, MM, "v1", use_inputs, k)

    def collect(use_inputs):
        e, cyc = np.zeros(len(LT)), []
        for k in range(n_ser):
            r = cv[(use_inputs, k)]
            e[r["idx"]] = r["nrmse"]
            cyc.append(r["cyc"])
        return e, pd.concat(cyc, ignore_index=True)
    LT["nrmse_cann"], CYC = collect(True)
    LT["nrmse_fixed"], CYC_fix = collect(False)
    CYC["K_fixed"], CYC["beta_fixed"] = CYC_fix["K_pred"].values, CYC_fix["beta_pred"].values
    CYC = CYC[(CYC["K_meas"] > 0) & (CYC["beta_meas"] > 0) & (CYC["K_pred"] > 0) & (CYC["beta_pred"] > 0)].copy()
    CYC["K_dS"], CYC["beta_dS"] = 2 * M.desilva_K(CYC["theta_a"]), M.desilva_beta(CYC["theta_a"], CYC["AAc"])
    summary = pd.DataFrame({
        "median NRMSE of m(θ) per test": [LT["nrmse_cann"].median(), LT["nrmse_fixed"].median(), np.nan],
        "stiffness K within ×2 [%]": [M.within2(CYC.K_meas, CYC.K_pred), M.within2(CYC.K_meas, CYC.K_fixed), M.within2(CYC.K_meas, CYC.K_dS)],
        "damping β within ×2 [%]": [M.within2(CYC.beta_meas, CYC.beta_pred), M.within2(CYC.beta_meas, CYC.beta_fixed),
                                     M.within2(CYC.beta_meas, CYC.beta_dS)]},
        index=["CANN (soil + geometry → parameters)", "one fixed macro-element for all", "de Silva et al. (2023) laws"])
    per_series = LT.groupby("series")[["nrmse_cann", "nrmse_fixed"]].median()
    P.fig_cann_unseen(per_series)
    eta_trisee = LT[LT["series"].str.startswith("TRISEE")].groupby("series")["eta"].median()

    ctx["cann"] = dict(loops=loops, guards=guards, LV=LV, dsK=dsK, dsB=dsB, LT=LT, data=data, summary=summary,
                       per_series=per_series, rho_eta=rho_eta, CYC=CYC)
    ctx.metrics["cann"] = {
        "records": int(loops["file"].nunique()), "cycles": int(len(loops)), "valid_cycles": int(len(LV)),
        "rejected": {k: int(v) for k, v in guards.sum().items()},
        "desilva_K_within2_range": [_f(dsK["within factor 2 [%]"].min(), 0), _f(dsK["within factor 2 [%]"].max(), 0)],
        "desilva_beta_within2_range": [_f(dsB["within factor 2 [%]"].min(), 0), _f(dsB["within factor 2 [%]"].max(), 0)],
        "tests": int(len(LT)), "branches": int(OK.sum()), "campaigns": int(n_ser),
        "largest_campaign_tests": int(LT["series"].value_counts().iloc[0]),
        "spearman_eta_AAc": _f(rho_eta["AAc"], 2), "spearman_eta_Dr": _f(rho_eta["Dr"], 2),
        "eta_TRISEE": {k: _f(v, 2) for k, v in eta_trisee.items()},
        "nrmse_cann": _f(summary.iloc[0, 0], 2), "nrmse_fixed": _f(summary.iloc[1, 0], 2),
        "K_within2": {"cann": _f(summary.iloc[0, 1], 0), "fixed": _f(summary.iloc[1, 1], 0), "desilva": _f(summary.iloc[2, 1], 0)},
        "beta_within2": {"cann": _f(summary.iloc[0, 2], 0), "fixed": _f(summary.iloc[1, 2], 0), "desilva": _f(summary.iloc[2, 2], 0)},
        "campaigns_where_cann_beats_fixed": int((per_series["nrmse_cann"] < per_series["nrmse_fixed"]).sum())}
    ctx.log(f"cann: NRMSE CANN {summary.iloc[0,0]:.2f} vs fixed {summary.iloc[1,0]:.2f}; "
            f"K within x2 {summary.iloc[0,1]:.0f} vs {summary.iloc[1,1]:.0f} %")
    return ctx["cann"]


# ============================================================================================ 6. uncertainty budget
def step_budget(ctx):
    """A/Ac from soil strength vs reported, and every error source in the same units."""
    load(ctx)
    if "bayes" not in ctx:
        step_bayes(ctx)
    if "cann" not in ctx:
        step_cann(ctx)
    ev = M.aac_chain(ctx["fc_ok"])
    r = np.log(ev["ratio"])
    tau = ctx["bayes"]["fits"][False]["post"]["tau"].mean()
    unc = M.uncertainty_budget(ctx["fc_ok"], ctx["cann"]["LV"], tau, ev)
    P.fig_uncertainty(unc)
    per_series = ev.groupby("series")["ratio"].median()
    ctx["budget"] = dict(table=unc, aac_events=ev, aac_per_series=per_series)
    u = unc.iloc[:, 0]
    ctx.metrics["budget"] = {
        "K_repeatability_ln": _f(u.iloc[0], 3), "beta_repeatability_ln": _f(u.iloc[1], 3),
        "Dr_back_calculated_sd_pp": _f(u.iloc[2], 1), "Dr_sd_reported_pp": _f(u.iloc[3], 1),
        "K_law_ln": _f(u.iloc[4], 3), "beta_law_ln": _f(u.iloc[5], 3), "AAc_chain_ln": _f(u.iloc[6], 3), "lab_tau_ln": _f(u.iloc[7], 3),
        "AAc_chain_median_ratio": _f(np.exp(r.median()), 2), "AAc_chain_within2": _f(100 * np.mean(np.abs(r) < np.log(2)), 0),
        "AAc_chain_per_series": {k: _f(v, 2) for k, v in per_series.items()}}
    ctx.log(f"budget: repeatability {u.iloc[0]:.3f}/{u.iloc[1]:.3f} ln, laws {u.iloc[4]:.2f}-{u.iloc[5]:.2f} ln, lab {u.iloc[7]:.2f} ln")
    return ctx["budget"]


# ============================================================================================ 7. sensitivity
def step_sensitivity(ctx):
    """Does one campaign drive the results? Without P2011SQF (the largest campaign), without force-controlled packets,
    and with every campaign weighted equally."""
    load(ctx)
    if "bayes" not in ctx:
        step_bayes(ctx)
    fc_ok, cache, B = ctx["fc_ok"], ctx.cache, ctx["bayes"]["fits"]
    force = fc_ok["protocol"].str.contains("force")
    variants = {"all packets": (fc_ok, "all"), "without P2011SQF": (fc_ok[fc_ok["series"] != "P2011SQF"], "noP2011"),
                "without force-controlled packets": (fc_ok[~force], "noforce")}

    def xgb_variant(d, balanced=False):
        w = (1 / d["series"].map(d["series"].value_counts())).values if balanced else None
        return {f"XGBoost R², {name} campaigns": r2_score(d["sL"].values, M.xgb_oof(d, sp, weights=w))
                for name, sp in [("known", M.splits_known(d)), ("unseen", M.splits_unseen(d))]}

    def density(res):
        xs = res["post"]["xi"].reshape(-1, len(res["cols"])) * res["sc"]
        j = res["cols"].index("√θ·Dr")
        return xs[:, j].mean(), xs[:, j].std(), float(np.mean(xs[:, j] < 0))

    rows = {}
    for lab, (d, tag) in variants.items():
        r = {"packets": len(d), "campaigns": d["series"].nunique()}
        r.update(cache.cached(f"sens_xgb_{tag}", lambda: xgb_variant(d), d[M.COLS + ["sL", "series", "event"]], M.MONO))
        dep = d[M.BAYES_DEP]
        r0 = B[False] if tag == "all" else cache.cached(f"sens_{tag}_full0", lambda: M.bayes_fit(d, False)[0], dep, "v1")
        r1 = B[True] if tag == "all" else cache.cached(f"sens_{tag}_full1", lambda: M.bayes_fit(d, True)[0], dep, "v1")
        mu, sd, pr = density(r1)
        r.update({"Bayes τ": float(r0["post"]["tau"].mean()), "density coefficient": f"{mu:+.2f} ± {sd:.2f}",
                  "P(denser → less settlement)": pr, "r̂(τ), soil model": r1["info"]["rhat_tau"]})
        if tag == "all":
            r["inside 90 % band, new campaign [%]"] = ctx["bayes"]["cv"].iloc[1]["inside 90 % band [%]"]
        elif tag == "noP2011":
            yy, qq = d["sL"].values, np.zeros((3, len(d)))
            for k, (tr, te) in enumerate(M.splits_unseen(d)):
                def fold(k=k, tr=tr, te=te):
                    r_, m_ = M.bayes_fit(d.iloc[tr], False, seed=k)
                    return np.percentile(M.predict(m_, r_["post"], M.bayes_library(d.iloc[te], False).values, None)[0], [5, 50, 95], axis=0)
                qq[:, te] = cache.cached(f"sens_{tag}_fold{k}", fold, dep, "v1", k)
            r["inside 90 % band, new campaign [%]"] = 100 * np.mean((yy >= qq[0]) & (yy <= qq[2]))
        rows[lab] = r
    rows["all packets, campaigns weighted equally (XGBoost)"] = {
        "packets": len(fc_ok), "campaigns": fc_ok["series"].nunique(),
        **cache.cached("sens_xgb_balanced", lambda: xgb_variant(fc_ok, balanced=True), fc_ok[M.COLS + ["sL", "series", "event"]], M.MONO)}
    table = pd.DataFrame(rows).T
    ctx["sensitivity"] = dict(table=table)
    t = table
    ctx.metrics["sensitivity"] = {
        "noP2011_R2_known": _f(t.loc["without P2011SQF", "XGBoost R², known campaigns"], 2),
        "noP2011_R2_unseen": _f(t.loc["without P2011SQF", "XGBoost R², unseen campaigns"], 2),
        "noP2011_tau": _f(t.loc["without P2011SQF", "Bayes τ"], 2),
        "noP2011_P_denser": _f(t.loc["without P2011SQF", "P(denser → less settlement)"], 2),
        "noP2011_rhat": _f(t.loc["without P2011SQF", "r̂(τ), soil model"], 2),
        "noP2011_coverage90_new": _f(t.loc["without P2011SQF", "inside 90 % band, new campaign [%]"], 0),
        "noforce_R2_unseen": _f(t.loc["without force-controlled packets", "XGBoost R², unseen campaigns"], 2),
        "noforce_tau": _f(t.loc["without force-controlled packets", "Bayes τ"], 2),
        "balanced_R2_known": _f(t.loc["all packets, campaigns weighted equally (XGBoost)", "XGBoost R², known campaigns"], 2),
        "balanced_R2_unseen": _f(t.loc["all packets, campaigns weighted equally (XGBoost)", "XGBoost R², unseen campaigns"], 2)}
    ctx.log(f"sensitivity: without P2011SQF R2 {ctx.metrics['sensitivity']['noP2011_R2_known']}/"
            f"{ctx.metrics['sensitivity']['noP2011_R2_unseen']}, P(denser) {ctx.metrics['sensitivity']['noP2011_P_denser']}")
    return ctx["sensitivity"]


# ============================================================================================ 8. how many campaigns?
CURVE_N = [3, 5, 7, 9]


def step_curve(ctx, n_xgb=10, n_bayes=2):
    """Learning curve over campaigns. Each campaign in turn is the test campaign (never seen); the models are trained
    on n campaigns drawn at random from the other nine (n = 3, 5, 7, 9). Keeping the test campaign fixed means every
    n is scored on the same campaigns. XGBoost: up to 10 draws per (campaign, n); Bayesian model: up to 2 draws with
    a shorter HMC run (500 warm-up + 400 draws per chain)."""
    load(ctx)
    fc_ok, cache = ctx["fc_ok"], ctx.cache
    series = sorted(fc_ok["series"].unique())
    rng = np.random.default_rng(SEED)
    rows = []
    for c in series:
        b = fc_ok[fc_ok["series"] == c]
        yb = b["sL"].values
        others = [s for s in series if s != c]
        for n in CURVE_N:
            combos = list(itertools.combinations(others, n))
            pick = [combos[i] for i in sorted(rng.choice(len(combos), size=min(n_xgb, len(combos)), replace=False))]
            for i, subset in enumerate(pick):
                a = fc_ok[fc_ok["series"].isin(subset)]
                p = M.make_xgb().fit(a[M.COLS].values.astype(float), a["sL"].values).predict(b[M.COLS].values.astype(float))
                rows.append(dict(model="XGBoost", test_campaign=c, n_train=n, draw=i, MAE=mean_absolute_error(yb, p)))
                if i < n_bayes:
                    def fit_and_predict(a=a, b=b):
                        res, m = M.bayes_fit(a, False, seed=1, warmup=500, draws=400)
                        yd, _ = M.predict(m, res["post"], M.bayes_library(b, False).values, None)
                        return dict(q=np.percentile(yd, [5, 50, 95], axis=0), rhat=res["info"]["rhat_tau"])
                    out = cache.cached(f"curve_bayes_{c}_{n}_{i}", fit_and_predict, a[M.BAYES_DEP], b[M.BAYES_DEP], "v2")
                    q = out["q"]
                    rows.append(dict(model="Bayesian", test_campaign=c, n_train=n, draw=i, MAE=mean_absolute_error(yb, q[1]),
                                     coverage90=100 * np.mean((yb >= q[0]) & (yb <= q[2])), width90=np.median(q[2] - q[0]),
                                     rhat=out["rhat"]))
    curve = pd.DataFrame(rows)
    # one value per (model, campaign, n): median over draws; then summarise across the ten test campaigns
    per = curve.groupby(["model", "test_campaign", "n_train"])[["MAE", "coverage90", "width90"]].median().reset_index()
    ref = per[per["n_train"] == 9].set_index(["model", "test_campaign"])["MAE"]
    per["MAE_relative_to_9"] = per["MAE"] / per.set_index(["model", "test_campaign"]).index.map(ref).values
    P.fig_campaign_curve(per)
    summ = per.groupby(["model", "n_train"])[["MAE", "MAE_relative_to_9", "coverage90", "width90"]].median()
    ctx["curve"] = dict(table=curve, per_campaign=per, summary=summ)
    ctx.metrics["curve"] = {
        m_: {str(n): {k: _f(summ.loc[(m_, n), k], 2) for k in (["MAE", "MAE_relative_to_9"] + (["coverage90", "width90"] if m_ == "Bayesian" else []))}
             for n in CURVE_N} for m_ in ["XGBoost", "Bayesian"]}
    ctx.metrics["curve"]["fits"] = {"XGBoost": int((curve["model"] == "XGBoost").sum()), "Bayesian": int((curve["model"] == "Bayesian").sum()),
                                    "bayes_fits_rhat_above_1.05": int((curve.loc[curve["model"] == "Bayesian", "rhat"] > 1.05).sum()),
                                    "bayes_rhat_above_1.05_by_n": {str(n): int(v) for n, v in curve[curve["model"] == "Bayesian"]
                                                                   .groupby("n_train")["rhat"].apply(lambda r: (r > 1.05).sum()).items()}}
    ctx.log("curve: median MAE on a new campaign, XGBoost n=3..9: " + ", ".join(f"{summ.loc[('XGBoost', n), 'MAE']:.2f}" for n in CURVE_N)
            + " | Bayesian: " + ", ".join(f"{summ.loc[('Bayesian', n), 'MAE']:.2f}" for n in CURVE_N))
    return ctx["curve"]


# ============================================================================================ 9. leakage and sanity checks
def leakage_checks(ctx):
    """Documented checks that no information from the evaluation data reaches the models."""
    load(ctx)
    fc_ok, fd_ok = ctx["fc_ok"], ctx["fd_ok"]
    X = fc_ok[M.COLS].round(10)
    SU, SK = M.splits_unseen(fc_ok), M.splits_known(fc_ok)
    shared_rows = 0
    for tr, te in SU:
        trs = set(map(tuple, X.iloc[tr].values))
        shared_rows += sum(tuple(r) in trs for r in X.iloc[te].values)
    checks = {
        "new-campaign folds: no campaign in both train and test":
            all(set(fc_ok["series"].iloc[tr]).isdisjoint(fc_ok["series"].iloc[te]) for tr, te in SU),
        "known-campaign folds: no footing test (event) in both train and test":
            all(set(fc_ok["event"].iloc[tr]).isdisjoint(fc_ok["event"].iloc[te]) for tr, te in SK),
        "new-campaign folds: identical input rows shared between train and test": int(shared_rows),
        "inputs exclude the target and outcome-derived columns (s/L, m_max, peak tilt)":
            set(M.COLS).isdisjoint({"sL", "m_max", "th_pk", "AcA"}),
        "FoRDy (earthquake tests) never used for training or tuning": True,
        "hyperparameters fixed in advance (no search on held-out data)": True,
        "Bayesian library standardised with training rows only (inside each fit)": True,
        "campaign names shared by FoRCy and FoRDy": sorted(set(fc_ok["series"]) & set(fd_ok["series"])),
    }
    ctx["leakage"] = checks
    ctx.metrics["leakage"] = {k: (v if isinstance(v, (bool, int, list)) else str(v)) for k, v in checks.items()}
    return checks


def step_checks(ctx):
    """Physical and statistical conditions every run must satisfy (raises if one fails)."""
    for s, f in [("xgb", step_xgb), ("bayes", step_bayes), ("cann", step_cann)]:
        if s not in ctx:
            f(ctx)
    fc_ok, fd_ok, B, LT, LV = ctx["fc_ok"], ctx["fd_ok"], ctx["bayes"]["fits"], ctx["cann"]["LT"], ctx["cann"]["LV"]
    X = fc_ok[M.COLS].values.astype(float)
    checks = {
        "every modelled footing has A/Ac ≥ 1 (G1)": bool((fc_ok["AAc"] >= 1).all() and (fd_ok["AAc"] >= 1).all()),
        "no footing on clay is modelled": bool(not fc_ok["on_clay"].any() and not fd_ok["on_clay"].any()),
        "every modelled packet has a rotation and a settlement": bool(fc_ok["th_cum"].gt(0).all() and fc_ok["sL"].notna().all()),
        "Bayesian chains agree (r̂ of τ < 1.05)": all(B[s]["info"]["rhat_tau"] < 1.05 for s in B),
        "CANN parameters inside their admissible ranges": bool(LT["cap"].between(0.7, 1.6).all() and LT["eta"].between(0, 1).all()),
        "valid loops dissipate energy (G3) and β ≤ 2/π (G4)": bool((LV["Aw"] >= 0).all() and (LV["beta"] <= 2 / np.pi).all()),
        "SHAP values add up to the XGBoost prediction": bool(np.allclose(ctx["xgb"]["shap"].sum(1) +
                                                                         ctx["xgb"]["model"].get_booster().predict(
                                                                             __import__("xgboost").DMatrix(X, feature_names=M.COLS),
                                                                             pred_contribs=True)[:, -1],
                                                                         ctx["xgb"]["model"].predict(X), atol=1e-3)),
    }
    leak = leakage_checks(ctx)
    checks["leakage: folds disjoint and no shared rows"] = bool(
        leak["new-campaign folds: no campaign in both train and test"]
        and leak["known-campaign folds: no footing test (event) in both train and test"]
        and leak["new-campaign folds: identical input rows shared between train and test"] == 0)
    ctx["checks"] = checks
    ctx.metrics["checks"] = checks
    assert all(checks.values()), [k for k, v in checks.items() if not v]
    ctx.log("checks: all passed")
    return checks


# ============================================================================================ 9. extension (notebook 03)
EXT_MODELS = ["Linear baseline", "XGBoost", "BNN-HMC", "Campaign model"]


def _ext(ctx):
    """Arrays shared by the extension, built once: data, targets, physics library, and the validation design of seed 42."""
    if "ext" in ctx:
        return ctx["ext"]
    load(ctx)
    fc, fd = ctx["fc_ok"], ctx["fd_ok"]
    e = dict(fc=fc, fd=fd, X=fc[M.COLS].values.astype(float), y=fc["sL"].values, th=fc["th_cum"].values,
             Xq=fd[M.COLS].values.astype(float), yq=fd["sL"].values, thq=fd["th_cum"].values,
             camp=fc["series"].values, camp_eq=("FoRDy " + fd["series"]).values, Phi=E.library(fc), Phi_eq=E.library(fd),
             splits=E.make_splits(fc, SEED), leaky=E.random_folds(len(fc), 5, SEED))
    e["truth"] = {E.TESTS[0]: e["y"], E.TESTS[1]: e["y"], E.TESTS[2]: e["yq"]}
    ctx["ext"] = e
    return e


def _ext_bnn_fit(ctx, splits, seed, H=16):
    e = _ext(ctx)
    fits, train = E.training_sets(splits, len(e["y"]))
    model = E.PhysicsGuidedBNN(e["X"], e["y"], e["th"], train, H=H)
    W, info = ctx.cache.cached(f"ext_bnn_H{H}_seed{seed}", lambda: E.hmc_batched(model, seed=seed, **E.BNN_HMC),
                               e["X"], e["y"], e["th"], train, E.BNN_HMC, H, seed)
    return model, W, info, fits


def _ext_campaign_fit(ctx, splits, seed):
    e = _ext(ctx)
    n = len(e["y"])
    fits, train = E.training_sets(splits, n)
    fits, train = fits + [("all FoRCy, no soil terms", np.arange(n), None)], np.vstack([train, train[:1]])
    model = E.CampaignModel(e["Phi"], e["y"], e["camp"], train, without_soil=[len(fits) - 1])
    W, info = ctx.cache.cached(f"ext_campaign_seed{seed}", lambda: E.hmc_batched(model, seed=seed, **E.CAMPAIGN_HMC),
                               e["Phi"], e["y"], e["fc"]["series"], train, E.CAMPAIGN_HMC, seed)
    return model, W, info, fits


def _bnn_rhat(model, W, fits, X, th):
    R = np.concatenate([E.rhat_rows(model, W, f, X, th, tr) for f, (_, tr, _) in enumerate(fits)])
    return R, {"median": float(np.median(R)), "below_1_1": float(np.mean(R < 1.1)), "below_1_2": float(np.mean(R < 1.2)),
               "max": float(R.max())}


def ext_validation(ctx, draw=True):
    """The validation design: audit of the folds, duplicate check against FoRDy, and the figure of the folds."""
    e = _ext(ctx)
    fc, fd = e["fc"], e["fd"]
    ev = fc["event"].values
    audit = pd.DataFrame({"known campaign (grouped by test)": E.audit(e["splits"]["known campaign"], ev),
                          "unseen campaign (grouped by campaign)": E.audit(e["splits"]["unseen campaign"], e["camp"]),
                          "random 5-fold (for comparison only)": E.audit(e["leaky"], ev)}).T
    assert audit["groups in train and test"].iloc[:2].max() == 0, "a test or campaign is on both sides of a grouped split"
    dup = pd.merge(fc[M.COLS + ["sL"]].astype(float).round(6), fd[M.COLS + ["sL"]].astype(float).round(6), how="inner")
    assert len(dup) == 0, "a FoRDy event duplicates a FoRCy packet"
    e.update(audit=audit, duplicates=int(len(dup)))
    if draw:
        P.fig_ext_folds(e["splits"], e["leaky"], fc)
    return audit


def ext_point_models(ctx, draw=True):
    """Linear baseline and monotone XGBoost under the shared design; the same XGBoost under a random split (leakage)."""
    e = _ext(ctx)
    X, y = e["X"], e["y"]
    pm = E.point_models(X, y, e["Xq"], e["splits"], SEED)
    e["pred"] = {k: v[0] for k, v in pm.items()}
    e["fitted"] = {k: v[1] for k, v in pm.items()}
    e["skill"] = {k: E.skill(v, e["truth"]) for k, v in e["pred"].items()}
    leaky = np.full_like(y, np.nan)
    for tr, te in e["leaky"]:
        leaky[te] = M.make_xgb(SEED).fit(X[tr], y[tr]).predict(X[te])
    e["leak"] = pd.DataFrame({"random 5-fold (packets of one test on both sides)": E.scores(y, leaky),
                              "grouped by test (known campaign)": e["skill"]["XGBoost"].loc["known campaign"],
                              "grouped by campaign (unseen campaign)": e["skill"]["XGBoost"].loc["unseen campaign"]}).T
    e["xgb_train_R2"] = float(r2_score(y, e["fitted"]["XGBoost"].predict(X)))
    if draw:
        P.fig_ext_leakage(e["leak"])
    return e["skill"], e["leak"]


def ext_bnn(ctx, draw=True):
    """Physics-guided Bayesian neural network, 16 posteriors sampled side by side; convergence; predictive bands."""
    e = _ext(ctx)
    X, y, th = e["X"], e["y"], e["th"]
    model, W, info, fits = _ext_bnn_fit(ctx, e["splits"], SEED)
    assert all(np.allclose(model.mu[f], X[tr].mean(0)) for f, (_, tr, _) in enumerate(fits)), "scaling not from training rows"
    R, rsum = _bnn_rhat(model, W, fits, X, th)
    _, train = E.training_sets(e["splits"], len(y))

    def width_check():
        m8 = E.PhysicsGuidedBNN(X, y, th, train, H=8)
        W8, info8 = E.hmc_batched(m8, seed=SEED, **E.BNN_HMC)
        return {**_bnn_rhat(m8, W8, fits, X, th)[1], "accept": info8["accept"]}
    h8 = ctx.cache.cached("ext_bnn_H8_check", width_check, X, y, th, train, E.BNN_HMC, SEED)
    flat0 = W[0].reshape(-1, model.D)
    assert np.all(model.predict(flat0, 0, X, np.zeros_like(th), None, noise=False) == 0), "no rotation must give no settlement"
    centre, band, table, curve = E.band_summary(E.bnn_draws(model, W, fits, X, th, e["Xq"], e["thq"], SEED), e["truth"], "mean")
    e["bnn"] = dict(model=model, W=W, info=info, fits=fits, rhat=R, rhat_summary=rsum, h8=h8,
                    centre=centre, band=band, table=table, curve=curve)
    if draw:
        P.fig_ext_hmc(info["trace_V"][0], info["trace_acc"], R, E.BNN_HMC["burn"], E.BNN_HMC["target"])
        P.fig_ext_bands([(f"{t}: R² = {table.loc[t, 'R²']:.2f}, inside band {table.loc[t, 'inside 90 % band']:.0%}",
                          e["truth"][t], centre[t], *band[t]) for t in E.TESTS],
                        "Physics-guided BNN (HMC): predictive mean and 90 % band", "21_bnn_bands", point="mean")
    return e["bnn"]


def ext_campaign(ctx, draw=True):
    """The campaign model on the same training sets; its campaign spread; calibration of both Bayesian models."""
    e = _ext(ctx)
    if "bnn" not in e:
        ext_bnn(ctx, draw=False)
    model, W, info, fits = _ext_campaign_fit(ctx, e["splits"], SEED)
    def label(i, name, te):
        if te is None:
            return name
        return f"{name}, {e['camp'][te[0]]} held out" if name == "unseen campaign" else f"{name}, fold {i}"
    rh = pd.DataFrame([E.campaign_rhat(model, W, f) for f in range(len(fits))],
                      index=[f"fit {i}: {label(i, name, te)}" for i, (name, _, te) in enumerate(fits)])
    draws = E.campaign_draws(model, W, fits, e["Phi"], e["camp"], e["Phi_eq"], e["camp_eq"], SEED)
    centre, band, table, curve = E.band_summary(draws, e["truth"], "median")
    flat = lambda f: W[f].reshape(-1, model.D)
    f_soil, f_nosoil = 0, len(fits) - 1
    q = lambda f: np.exp(np.quantile(model.log_factors(flat(f), f), [0.05, 0.5, 0.95], axis=0))
    factors = pd.DataFrame({"factor, with soil terms": q(f_soil)[1], "5 %": q(f_soil)[0], "95 %": q(f_soil)[2],
                            "factor, without soil terms": q(f_nosoil)[1]}, index=model.names).sort_values("factor, with soil terms")
    tau = {"with soil terms": np.exp(flat(f_soil)[:, -3]), "without soil terms": np.exp(flat(f_nosoil)[:, -3])}
    davis = factors.loc[np.unique(e["camp"][(e["fc"]["facility"] == "UC Davis").values]), "factor, with soil terms"]
    assert np.all(E.library(e["fc"].assign(th_cum=0.0)) == 0), "no rotation must give no settlement"
    e["cm"] = dict(model=model, W=W, info=info, fits=fits, rhat=rh, centre=centre, band=band, table=table, curve=curve,
                   factors=factors, tau=tau, f_soil=f_soil, davis_ratio=float(davis.max() / davis.min()),
                   soil_share=float(1 - np.median(tau["with soil terms"]) ** 2 / np.median(tau["without soil terms"]) ** 2))
    if draw:
        P.fig_ext_calibration({"BNN-HMC": e["bnn"]["curve"], "Campaign model": curve}, E.LEVELS)
    return e["cm"]


def ext_compare(ctx, draw=True):
    """The four models under the three tests, and the coverage of the Bayesian bands per held-out campaign."""
    e = _ext(ctx)
    for key, fn in (("skill", ext_point_models), ("bnn", ext_bnn), ("cm", ext_campaign)):
        if key not in e:
            fn(ctx, draw=False)
    tables = {"Linear baseline": e["skill"]["Linear baseline"], "XGBoost": e["skill"]["XGBoost"],
              "BNN-HMC": e["bnn"]["table"], "Campaign model": e["cm"]["table"]}
    compare = pd.concat(tables, names=["model", "test"]).swaplevel().loc[E.TESTS]
    y, camp = e["y"], e["camp"]
    inside = lambda b: pd.Series((y >= b[0]) & (y <= b[1])).groupby(camp).mean()
    mae = lambda p: pd.Series(np.abs(y - p)).groupby(camp).mean()
    by_campaign = pd.DataFrame({"packets": pd.Series(np.ones(len(y), dtype=int)).groupby(camp).sum(),
                                "BNN-HMC": inside(e["bnn"]["band"]["unseen campaign"]),
                                "Campaign model": inside(e["cm"]["band"]["unseen campaign"]),
                                "MAE XGBoost": mae(e["pred"]["XGBoost"]["unseen campaign"]),
                                "MAE BNN-HMC": mae(e["bnn"]["centre"]["unseen campaign"])})
    e.update(compare=compare, by_campaign=by_campaign, tables=tables)
    if draw:
        P.fig_ext_compare(compare, by_campaign.sort_values("BNN-HMC", ascending=False))
    return compare, by_campaign


def ext_seeds(ctx, draw=True):
    """The complete evaluation repeated with the other seeds (fold assignment, XGBoost subsampling, both HMC runs)."""
    e = _ext(ctx)
    if "tables" not in e:
        ext_compare(ctx, draw=False)
    fc, X, y, th, Xq, thq, truth = e["fc"], e["X"], e["y"], e["th"], e["Xq"], e["thq"], e["truth"]
    rows = {SEED: pd.concat(e["tables"], names=["model", "test"])}
    for s in E.SEEDS[1:]:
        splits = E.make_splits(fc, s)
        out = {name: E.skill(pred, truth) for name, (pred, _) in E.point_models(X, y, Xq, splits, s).items()}
        m, W, _, fits = _ext_bnn_fit(ctx, splits, s)
        out["BNN-HMC"] = E.band_summary(E.bnn_draws(m, W, fits, X, th, Xq, thq, s), truth, "mean")[2]
        m, W, _, fits = _ext_campaign_fit(ctx, splits, s)
        out["Campaign model"] = E.band_summary(E.campaign_draws(m, W, fits, e["Phi"], e["camp"], e["Phi_eq"], e["camp_eq"], s),
                                               truth, "median")[2]
        rows[s] = pd.concat(out, names=["model", "test"])
    metrics = ["R²", "MAE [% of L]", "inside 90 % band"]
    long = (pd.concat(rows, names=["seed"])[metrics].reset_index()
            .melt(id_vars=["seed", "model", "test"], var_name="metric", value_name="value").dropna())
    table = long.groupby(["metric", "test", "model"], sort=False)["value"].agg(["mean", "min", "max"])
    table["range"] = table["max"] - table["min"]
    e.update(seed_long=long, seed_table=table)
    if draw:
        P.fig_ext_seeds(long)
    return table


def ext_plausibility(ctx, draw=True):
    """One input varied at a time (others at their median), and every packet nudged in one input."""
    e = _ext(ctx)
    for key, fn in (("skill", ext_point_models), ("bnn", ext_bnn), ("cm", ext_campaign)):
        if key not in e:
            fn(ctx, draw=False)
    fc, th = e["fc"], e["th"]
    lin, xg = e["fitted"]["Linear baseline"], e["fitted"]["XGBoost"]
    bnn, cm, f_soil = e["bnn"]["model"], e["cm"]["model"], e["cm"]["f_soil"]
    flat_bnn, flat_cm = e["bnn"]["W"][0].reshape(-1, bnn.D), e["cm"]["W"][f_soil].reshape(-1, cm.D)
    ref = {c: fc[c].median() for c in ["th_cum", "AAc", "MVL", "DL", "centrifuge", "Dr", "rho", "w", "q"]}
    rng = np.random.default_rng(SEED)
    quant = lambda d: tuple(np.quantile(d, [0.05, 0.5, 0.95], axis=0))

    def sweep(col, values):
        g = E.features(pd.DataFrame({**ref, col: values}))
        Xg = g[M.COLS].to_numpy(float)
        return {"Linear baseline": lin.predict(Xg), "XGBoost": xg.predict(Xg),
                "BNN-HMC": quant(bnn.predict(flat_bnn, 0, Xg, g["th_cum"].to_numpy(float), None, noise=False)),
                "Campaign model": quant(cm.predict(flat_cm, f_soil, E.library(g), np.full(len(g), "new campaign"), rng, noise=False))}

    grid = {"cumulative rotation θ_cum [rad]": ("th_cum", np.linspace(0.002, fc["th_cum"].quantile(0.95), 50), "increases from zero", False),
            "A/Ac [-]": ("AAc", np.geomspace(fc["AAc"].quantile(0.05), fc["AAc"].quantile(0.95), 50), "decreases", True),
            "D/L [-]": ("DL", np.linspace(0, fc["DL"].max(), 50), "decreases", False),
            "Dr [%]": ("Dr", np.linspace(fc["Dr"].min(), fc["Dr"].max(), 50), "decreases", False)}
    sweeps = {label: (values, sweep(col, values), expected, xlog) for label, (col, values, expected, xlog) in grid.items()}
    nudges = {"A/Ac x 1.26": ("AAc", lambda v, s: v * 10 ** (0.05 * s)), "D/L + 0.05": ("DL", lambda v, s: v + 0.025 * s),
              "Dr + 5 %": ("Dr", lambda v, s: v + 2.5 * s)}
    response = {"XGBoost": lambda d: xg.predict(d[M.COLS].to_numpy(float)).mean(keepdims=True),
                "BNN-HMC": lambda d: bnn.predict(flat_bnn, 0, d[M.COLS].to_numpy(float), th, None, noise=False).mean(1),
                "Campaign model": lambda d: cm.predict(flat_cm, f_soil, E.library(d), e["camp"], rng, noise=False).mean(1)}
    effect, change_bnn = {}, {}
    for label, (col, move) in nudges.items():
        up, down = (E.features(fc.assign(**{col: move(fc[col], s)})) for s in (+1, -1))
        for name, resp in response.items():
            change = resp(up) - resp(down)
            effect[(label, name)] = {"mean change of s/L [% of L]": float(change.mean()),
                                     "P(settlement decreases)": float(np.mean(change < 0)) if len(change) > 1 else np.nan}
            if name == "BNN-HMC":
                change_bnn[label] = change
    effects = pd.DataFrame(effect).T.unstack()
    within = E.within_campaign_share(fc)
    e.update(reference=ref, sweeps=sweeps, effects=effects, within=within)
    if draw:
        P.fig_ext_plausibility(sweeps)
        P.fig_ext_effects(change_bnn)
    return effects, within


def step_extension(ctx):
    """Notebook 03, all parts, and the 'extension' section of metrics.json."""
    for part in (ext_validation, ext_point_models, ext_bnn, ext_campaign, ext_compare, ext_seeds, ext_plausibility):
        part(ctx)
    return ext_metrics(ctx)


def ext_metrics(ctx):
    """The 'extension' section of metrics.json, built from the parts already computed (nothing is refitted)."""
    e = ctx["ext"]
    cell = lambda t: {k: _f(v, 3) for k, v in zip(["R2", "MAE", "coverage90", "width90"], t.values)}
    cm, bnn = e["cm"], e["bnn"]
    worst = cm["rhat"].max(axis=1)
    tau = {k: [_f(np.median(v), 3), _f(np.quantile(v, 0.05), 3), _f(np.quantile(v, 0.95), 3)] for k, v in cm["tau"].items()}
    ctx.metrics["extension"] = {
        "seeds": list(E.SEEDS),
        "folds": {"known_test_share_pct": e["audit"].iloc[0]["test share per fold [%]"],
                  "unseen_test_share_pct": e["audit"].iloc[1]["test share per fold [%]"],
                  "random_5fold_tests_on_both_sides": int(e["audit"].iloc[2]["groups in train and test"]),
                  "fordy_rows_duplicating_forcy": e["duplicates"]},
        "leakage_xgb_R2": {k: _f(v, 3) for k, v in zip(["random_5fold", "by_test", "by_campaign"], e["leak"]["R²"].values)},
        "xgb_train_R2": _f(e["xgb_train_R2"], 3),
        "skill": {m: {t: cell(e["tables"][m].loc[t]) for t in E.TESTS} for m in EXT_MODELS},
        "mean_abs_deviation_from_mean": _f(np.abs(e["y"] - e["y"].mean()).mean(), 3),
        "bnn_hmc": {"fits": len(bnn["fits"]), "parameters": int(bnn["model"].D), "accept": _f(bnn["info"]["accept"], 3),
                    "rhat_pairs": int(len(bnn["rhat"])), **{f"rhat_{k}": _f(v, 3) for k, v in bnn["rhat_summary"].items()}},
        "bnn_width_8_check": {k: _f(v, 3) for k, v in bnn["h8"].items()},
        "campaign_hmc": {"fits": len(cm["fits"]), "parameters": int(cm["model"].D), "accept": _f(cm["info"]["accept"], 3),
                         "fits_rhat_below_1_05": int((worst < 1.05).sum()), "fits_rhat_below_1_10": int((worst < 1.10).sum()),
                         "worst_rhat": _f(worst.max(), 3), "worst_fit": worst.idxmax()},
        "campaign_tau_median_q05_q95": tau,
        "campaign_typical_factor": _f(np.exp(np.median(cm["tau"]["with soil terms"])), 2),
        "campaign_extreme_ratio": _f(cm["factors"].iloc[-1, 0] / cm["factors"].iloc[0, 0], 2),
        "campaign_ratio_within_uc_davis": _f(cm["davis_ratio"], 2),
        "soil_share_of_between_campaign_variance": _f(cm["soil_share"], 3),
        "campaign_calibration": {"levels": E.LEVELS.tolist(), **{t: [_f(v, 1) for v in cm["curve"][t]] for t in E.TESTS}},
        "bnn_calibration": {t: [_f(v, 1) for v in bnn["curve"][t]] for t in E.TESTS},
        "coverage_by_campaign_unseen": {s: {"BNN-HMC": _f(r["BNN-HMC"], 3), "Campaign model": _f(r["Campaign model"], 3)}
                                        for s, r in e["by_campaign"].iterrows()},
        "campaigns_where_bnn_mae_below_xgboost": int((e["by_campaign"]["MAE BNN-HMC"] < e["by_campaign"]["MAE XGBoost"]).sum()),
        "seed_min_max": {f"{m} | {t} | {model}": [_f(r["min"], 3), _f(r["max"], 3)] for (m, t, model), r in e["seed_table"].iterrows()},
        "nudges": {f"{label} | {model}": {"mean_change": _f(e["effects"].loc[label, ("mean change of s/L [% of L]", model)], 3),
                                          "P_decrease": _f(e["effects"].loc[label, ("P(settlement decreases)", model)], 3)}
                   for label in e["effects"].index for model in ["XGBoost", "BNN-HMC", "Campaign model"]},
        "within_campaign_variance_share": {M.NAMES[c]: _f(v, 3) for c, v in e["within"].items()}}
    ctx.log(f"extension: BNN coverage unseen {bnn['table'].loc['unseen campaign', 'inside 90 % band']:.2f} | "
            f"campaign model {cm['table'].loc['unseen campaign', 'inside 90 % band']:.2f}")
    return ctx.metrics["extension"]


# ============================================================================================ outputs
def environment():
    import platform
    import sklearn
    import torch
    import xgboost
    import matplotlib as mpl
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "torch": torch.__version__,
            "scipy": scipy.__version__, "matplotlib": mpl.__version__, "seed": SEED}


def write_metrics(ctx):
    out = dict(ctx.metrics)
    out["environment"] = environment()
    ctx.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.metrics_path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    ctx.log(f"metrics written to {ctx.metrics_path.relative_to(ROOT) if ROOT in ctx.metrics_path.parents else ctx.metrics_path}")


RUNNERS = {"eda": step_eda, "xgb": step_xgb, "bayes": step_bayes, "cann": step_cann, "budget": step_budget,
           "sensitivity": step_sensitivity, "curve": step_curve, "extension": step_extension, "checks": step_checks}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/raw", help="folder with the FoRCy .zip and the FoRDy .tgz")
    ap.add_argument("--workdir", default="results", help="extracted files and cached results (not versioned)")
    ap.add_argument("--figures", default="reports/figures")
    ap.add_argument("--metrics", default="reports/metrics.json")
    ap.add_argument("--steps", nargs="+", default=["all"], choices=["all"] + STEPS)
    ap.add_argument("--recompute", action="store_true", help="ignore stored results")
    a = ap.parse_args(argv)
    ctx = Context(a.data_dir, a.workdir, a.figures, a.metrics, recompute=a.recompute)
    old = json.loads(ctx.metrics_path.read_text(encoding="utf-8")) if ctx.metrics_path.exists() else {}
    steps = STEPS if "all" in a.steps else a.steps
    t0 = time.time()
    for s in steps:
        RUNNERS[s](ctx)
    if "all" not in a.steps:                     # partial run: keep the sections of the steps not run
        for k, v in old.items():
            ctx.metrics.setdefault(k, v)
    write_metrics(ctx)
    ctx.log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
