"""Models: XGBoost with monotone constraints, a Bayesian hierarchical model sampled with hand-written HMC,
a constitutive ANN (CANN) for moment–rotation loops, published laws, and the uncertainty budget.

Leakage rules followed everywhere: every model, scaler and standardisation is fitted on the training fold only;
folds never split a campaign (GroupKFold by series) or a footing test (GroupKFold by event); hyperparameters are
fixed in advance (no tuning on held-out data); the earthquake database (FoRDy) is never used for training.
"""
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.optimize import brentq
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from . import SEED
from .data import SOIL, bolton_IR, read_th, split_cycles

torch.set_default_dtype(torch.float64)

# =========================================================================================== validation schemes
def splits_known(df, n=5):
    """'Known campaigns': GroupKFold by event — packets of one footing test never split, but its campaign is in training."""
    return list(GroupKFold(n).split(df, groups=df["event"]))


def splits_unseen(df):
    """'New campaign': GroupKFold by series — each fold holds out one whole campaign (laboratory / test family)."""
    return list(GroupKFold(df["series"].nunique()).split(df, groups=df["series"]))


# =========================================================================================== XGBoost
COLS = ["lth", "lAAc", "MVL", "DL", "centrifuge", "Dr", "IR", "rho", "w"]
NAMES = {"lth": "log θ_cum", "lAAc": "log A/Ac", "MVL": "M/VL", "DL": "D/L", "centrifuge": "centrifuge",
         "Dr": "Dr", "IR": "I_R", "rho": "ρ", "w": "w"}
GROUP = {"lth": "rocking demand", "lAAc": "design", "MVL": "design", "DL": "design", "centrifuge": "test type",
         "Dr": "soil", "IR": "soil", "rho": "soil", "w": "soil"}
MONO = {"lAAc": -1, "DL": -1, "Dr": -1}       # settlement may only decrease with A/Ac, embedment and density


def make_xgb(seed=SEED):
    """Fixed hyperparameters (chosen before validation, not tuned on held-out data)."""
    return xgb.XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            random_state=seed, n_jobs=1, monotone_constraints=tuple(MONO.get(c, 0) for c in COLS))


def xgb_oof(df, splits, seed=SEED, weights=None):
    """Out-of-fold predictions: each fold is predicted by a model that never saw it."""
    X, y = df[COLS].values.astype(float), df["sL"].values
    p = np.zeros_like(y)
    for tr, te in splits:
        p[te] = make_xgb(seed).fit(X[tr], y[tr], sample_weight=None if weights is None else weights[tr]).predict(X[te])
    return p


def skill(y, p):
    return {"R2": float(r2_score(y, p)), "MAE": float(mean_absolute_error(y, p)), "n": int(len(y))}


def shap_values(model, X):
    """Exact TreeSHAP from XGBoost itself (no extra package); base + sum of contributions = prediction."""
    contrib = model.get_booster().predict(xgb.DMatrix(X, feature_names=COLS), pred_contribs=True)
    assert np.allclose(contrib.sum(1), model.predict(X), atol=1e-3)
    return contrib[:, :-1]


def shap_shares(SV):
    imp = pd.Series(np.abs(SV).mean(0), index=COLS)
    share = imp.groupby(imp.index.map(GROUP)).sum()
    return share / share.sum()


# =========================================================================================== Bayesian hierarchical model
def zero_sum_basis(J):
    """Orthonormal J x (J-1) basis of {z : sum z = 0}: z = H @ u with u ~ N(0, I) is a zero-sum normal."""
    Q, _ = np.linalg.qr(np.c_[np.ones(J), np.eye(J)[:, : J - 1]])
    return torch.tensor(Q[:, 1:])


class HierSettlement:
    """asinh(s/L) ~ StudentT(nu, asinh(exp(b_lab) · Phi @ xi), sigma)

    Phi    physics library; every term is zero when θ_cum = 0 (no rotation → no settlement, constraint G6)
    b_lab  = tau · z, z zero-sum normal: one multiplicative laboratory factor per campaign, geometric mean 1
    priors xi ~ N(0, 5) on the standardised library; tau, sigma ~ HalfNormal(1); nu ~ Gamma(2, 0.1)
    The library is standardised with the standard deviation of the TRAINING rows only.
    """

    def __init__(self, Phi, y, lab_idx, J):
        self.sc = Phi.std(0)
        self.sc[self.sc == 0] = 1
        self.X = torch.tensor(Phi / self.sc)
        self.y = torch.tensor(np.arcsinh(y))
        self.idx = torch.tensor(lab_idx, dtype=torch.long)
        self.J, self.P = J, Phi.shape[1]
        self.H = zero_sum_basis(J)
        self.D = self.P + 1 + (J - 1) + 2           # xi, log tau, u, log sigma, log nu

    def unpack(self, q):
        P, J = self.P, self.J
        return q[:, :P], q[:, P], q[:, P + 1: P + J], q[:, P + J], q[:, P + J + 1]

    def logp(self, q):
        xi, ltau, u, lsig, lnu = self.unpack(q)
        tau, sig, nu = ltau.exp(), lsig.exp(), lnu.exp()
        b = tau[:, None] * (u @ self.H.T)
        mu = torch.asinh(torch.exp(b[:, self.idx]) * (xi @ self.X.T))
        zr = (self.y - mu) / sig[:, None]
        nu_ = nu[:, None]
        ll = (torch.lgamma((nu_ + 1) / 2) - torch.lgamma(nu_ / 2) - 0.5 * torch.log(nu_ * math.pi)
              - torch.log(sig[:, None]) - (nu_ + 1) / 2 * torch.log1p(zr ** 2 / nu_)).sum(1)
        lp = (-0.5 * (xi / 5) ** 2).sum(1) - 0.5 * (u ** 2).sum(1)
        lp = lp - 0.5 * tau ** 2 + ltau - 0.5 * sig ** 2 + lsig + (2 - 1) * lnu - 0.1 * nu + lnu
        return ll + lp

    def constrained(self, Q):
        q = torch.tensor(Q.reshape(-1, self.D))
        xi, ltau, u, lsig, lnu = self.unpack(q)
        b = ltau.exp()[:, None] * (u @ self.H.T)
        C, S = Q.shape[:2]
        out = {"xi": xi / torch.tensor(self.sc), "tau": ltau.exp(), "b": b, "sig": lsig.exp(), "nu": lnu.exp()}
        return {k: v.numpy().reshape(C, S, *v.shape[1:]) for k, v in out.items()}


def hmc(model, chains=4, warmup=600, draws=600, n_leap=24, target=0.8, seed=0):
    """Plain Hamiltonian Monte Carlo, all chains in parallel; warm-up adapts the step size (dual averaging,
    Hoffman & Gelman 2014) and a diagonal mass matrix."""
    g = torch.Generator().manual_seed(seed)
    q = 0.1 * torch.randn(chains, model.D, generator=g)
    minv = torch.ones(model.D)

    def grad(q):
        q = q.detach().clamp(-30, 30).requires_grad_(True)
        lp = model.logp(q)
        g_ = torch.autograd.grad(lp.sum(), q)[0]
        bad = ~torch.isfinite(lp) | ~torch.isfinite(g_).all(1)      # diverging trajectory → rejected
        lp = lp.detach().masked_fill(bad, -math.inf)
        g_[bad] = 0
        return lp, g_

    lp, gr = grad(q)
    eps, mu_da, hbar, leps_bar, k = 0.05, math.log(0.5), 0.0, 0.0, 0
    keep, acc_all, warm = [], [], []
    for it in range(warmup + draws):
        p = torch.randn(chains, model.D, generator=g) / minv.sqrt()
        q1, p1, g1 = q.clone(), p + 0.5 * eps * gr, None
        L = int(n_leap * (0.5 + torch.rand(1, generator=g).item()))
        for l in range(L):
            q1 = q1 + eps * minv * p1
            lp1, g1 = grad(q1)
            if l < L - 1:
                p1 = p1 + eps * g1
        p1 = p1 + 0.5 * eps * g1
        H0 = lp - 0.5 * (minv * p ** 2).sum(1)
        H1 = lp1 - 0.5 * (minv * p1 ** 2).sum(1)
        a = torch.exp(torch.clamp(H1 - H0, max=0))
        a[torch.isnan(a)] = 0
        ok = torch.rand(chains, generator=g) < a
        q[ok], lp[ok], gr[ok] = q1[ok], lp1[ok], g1[ok]
        if it < warmup:
            k += 1
            hbar = (1 - 1 / (k + 10)) * hbar + (target - a.mean().item()) / (k + 10)
            leps = mu_da - math.sqrt(k) / 0.05 * hbar
            eps = math.exp(leps)
            leps_bar = k ** -0.75 * leps + (1 - k ** -0.75) * leps_bar
            if it >= warmup // 4:
                warm.append(q.clone())
            if it == warmup // 2:
                minv = torch.cat(warm).var(0).clamp(1e-4, 1e2)
                warm = []
                eps *= 0.5
                mu_da, hbar, k = math.log(10 * eps), 0.0, 0
            if it == warmup - 1:
                eps = math.exp(leps_bar)
        else:
            keep.append(q.clone())
            acc_all.append(a.mean().item())
    Q = torch.stack(keep, 1).numpy()
    return Q, {"eps": eps, "accept": float(np.mean(acc_all))}


def rhat(x):
    """Split R-hat (Gelman et al. 2013) for draws of shape (chains, samples)."""
    C, S = x.shape
    h = S // 2
    x = np.r_[x[:, :h], x[:, h:2 * h]]
    W = x.var(1, ddof=1).mean()
    B = h * x.mean(1).var(ddof=1)
    return float(np.sqrt(((h - 1) / h * W + B / h) / W))


def ess(x):
    """Bulk effective sample size (Geyer initial positive sequence on the chain-averaged autocorrelation)."""
    C, S = x.shape
    x = x - x.mean(1, keepdims=True)
    v = x.var(1).mean()
    ac = np.array([np.mean([np.dot(c[:S - t], c[t:]) / (S * v) for c in x]) for t in range(S // 2)])
    s = 0.0
    for t in range(1, len(ac) - 1, 2):
        pair = ac[t] + ac[t + 1]
        if pair < 0:
            break
        s += pair
    return float(C * S / (1 + 2 * s))


def predict(model, post, Phi_new, lab_new=None, rng=None, n=4000):
    """Posterior predictive draws of s/L. lab_new = index of a known lab, or None for a lab never seen
    (its factor is drawn from N(0, τ) — ONE factor shared by all its tests)."""
    rng = rng or np.random.default_rng(0)
    xi = post["xi"].reshape(-1, model.P)
    S = len(xi)
    pick = rng.integers(0, S, n)
    xi, tau, sig, nu = xi[pick], post["tau"].ravel()[pick], post["sig"].ravel()[pick], post["nu"].ravel()[pick]
    b = tau[:, None] * rng.standard_normal((n, 1)) if lab_new is None else post["b"].reshape(S, -1)[pick][:, [lab_new]]
    f = np.exp(b) * (xi @ Phi_new.T)
    yst = np.arcsinh(f) + sig[:, None] * rng.standard_t(nu[:, None], size=f.shape)
    return np.sinh(np.clip(yst, -30, 30)), f


def bayes_library(df, soil):
    """Physics library; every term vanishes when θ_cum = 0 (G6). a = Ac/A, d = D/L, c = centrifuge flag."""
    t, a, d, c = df["th_cum"].values, 1 / df["AAc"].values, df["DL"].fillna(0).values, df["centrifuge"].values
    st = np.sqrt(t)
    cols = {"√θ": st, "θ·a²": t * a ** 2, "√θ·a": st * a, "√θ·d": st * d, "θ·c": t * c}
    if soil:
        cols.update({"√θ·Dr": st * df["Dr"].values / 100, "θ·I_R": t * df["IR"].values})
    return pd.DataFrame(cols)


BAYES_DEP = ["th_cum", "AAc", "DL", "centrifuge", "Dr", "IR", "sL", "series"]


def bayes_fit(df, soil, seed=1, warmup=1000, draws=700):
    """Fit by HMC; re-run with a new seed if the chains disagree (split r̂ of τ ≥ 1.05)."""
    cats = pd.Categorical(df["series"])
    lib = bayes_library(df, soil)
    m = HierSettlement(lib.values, df["sL"].values, cats.codes, len(cats.categories))
    for attempt in range(3):
        Q, info = hmc(m, warmup=warmup, draws=draws, seed=seed + 100 * attempt)
        post = m.constrained(Q)
        if rhat(post["tau"]) < 1.05:
            break
    info.update(attempt=attempt, rhat_tau=rhat(post["tau"]))
    return dict(post=post, info=info, labs=list(cats.categories), cols=list(lib.columns), sc=m.sc), m


def model_of(df, soil, labs):
    """Rebuild the model object (for prediction) from the training rows of a stored fit."""
    return HierSettlement(bayes_library(df, soil).values, df["sL"].values,
                          pd.Categorical(df["series"], categories=labs).codes, len(labs))


LEVELS = np.arange(5, 100, 5)


def bayes_cv_fold(df, splits, scheme, soil, k):
    """Refit without fold k and return predictive quantiles for the held-out packets."""
    tr, te = splits[k]
    a, b = df.iloc[tr], df.iloc[te]
    res, m = bayes_fit(a, soil, seed=k, warmup=1000, draws=700)
    Pn = bayes_library(b, soil).values
    if scheme == "unseen":
        yd, _ = predict(m, res["post"], Pn, None)
    else:
        yd = np.zeros((4000, len(b)))
        lab = pd.Categorical(b["series"], categories=res["labs"]).codes
        for L in np.unique(lab):
            ii = np.where(lab == L)[0]
            yd[:, ii], _ = predict(m, res["post"], Pn[ii], L)
    return dict(idx=te, q=np.percentile(yd, LEVELS, axis=0), rhat=res["info"]["rhat_tau"])


def coverage(Qm, y, lo, hi):
    """Share of measurements inside the band between predictive quantiles lo and hi (in %)."""
    L = list(LEVELS)
    return float(np.mean((y >= Qm[L.index(lo)]) & (y <= Qm[L.index(hi)])))


# =========================================================================================== published laws
A_DS, B_DS, C_DS, D_DS = -0.468, 4.549, 1.7103, -8.517            # de Silva et al. (2023), sand


def desilva_K(theta_rad):
    """Normalised rocking stiffness K_yy/(N·B) [1/rad] from the amplitude θ (rad); ours: K = 2·K_yy/(N·B)."""
    return np.exp(A_DS * np.log(1000 * theta_rad) + B_DS)


def desilva_beta(theta_rad, AAc):
    """Damping ratio β from the amplitude θ (rad) and A/Ac (de Silva et al. 2023)."""
    one = 1 - 1 / AAc
    th_lim = (0.5 * one * np.exp(-B_DS) * 10 ** (-3 * A_DS)) ** (1 / (1 + A_DS))
    Ap_Ae = 4 * one * th_lim / (desilva_K(theta_rad) * theta_rad ** 2)
    return np.exp(C_DS * np.log(1000 * theta_rad) + D_DS) * Ap_Ae


def agree(meas, pred):
    r = np.log(meas / pred)
    return pd.Series({"cycles": len(r), "median measured/predicted": np.exp(np.median(r)),
                      "R² in log space": r2_score(np.log(meas), np.log(pred)),
                      "within factor 2 [%]": 100 * np.mean(np.abs(r) < np.log(2))})


def within2(meas, pred):
    return float(100 * np.mean(np.abs(np.log(meas / pred)) < np.log(2)))


PHI_CV = 33.0                                     # [deg] default critical-state friction angle of quartz sands


def phi_peak(Dr, p_kpa, phi_cv=PHI_CV):
    """Bolton (1986): φ'_peak = φ'_cv + 3 I_R (triaxial), with the low-stress rule."""
    return phi_cv + 3 * bolton_IR(Dr, p_kpa)


def qb(phi_deg, gamma, Bc, Lc, D):
    """Ultimate bearing pressure, Deng & Kutter (2012) Eq. 1 with Eqs. A-1 to A-7."""
    f = np.deg2rad(phi_deg)
    B, L = min(Bc, Lc), max(Bc, Lc)
    Nq = np.exp(np.pi * np.tan(f)) * (1 + np.sin(f)) / (1 - np.sin(f))
    Ng = 1.5 * (Nq - 1) * np.tan(f)
    sq = 1 + B / L * np.tan(f)
    sg = max(1 - 0.4 * B / L, 0.6)
    k = D / B if D <= B else np.arctan(D / B)
    dq = 1 + 2 * np.tan(f) * (1 - np.sin(f)) ** 2 * k
    return sq * dq * gamma * D * Nq + 0.5 * sg * gamma * B * Ng


def AAc_deng(L, B, D, q_kpa, gamma, phi_deg):
    """Contact length that carries the vertical load at FSv = 1 → A/Ac."""
    Q = q_kpa * B * L
    f = lambda Lc: qb(phi_deg, gamma, B, Lc, D) * B * Lc - Q
    if f(L) <= 0:
        return 1.0
    if f(1e-4 * L) >= 0:
        return 1e4
    return L / brentq(f, 1e-4 * L, L)


def aac_chain(fc_ok):
    """A/Ac computed from soil strength (Bolton + Deng & Kutter) vs the reported A/Ac, one value per footing test."""
    chk = fc_ok.copy()
    lit = chk["sand"].map(SOIL["phi_cv_lit"])
    chk["phi_cv_used"] = np.where(chk["phi_cv_reported"].between(30, 37), chk["phi_cv_reported"],
                                  np.where(lit.notna(), lit, PHI_CV))
    chk["gamma"] = chk["rho"] / (1 + chk["w"].fillna(0) / 100) * 9.81 / 1000
    chk["AAc_deng"] = [AAc_deng(r.L, r.B, r.D if pd.notna(r.D) else 0, r.q, r.gamma, phi_peak(r.Dr, r.q, r.phi_cv_used))
                       for r in chk.itertuples()]
    ev = chk.groupby("event")[["AAc", "AAc_deng", "series"]].first()
    ev["ratio"] = ev["AAc_deng"] / ev["AAc"]
    return ev


def uncertainty_budget(fc_ok, loops_valid, tau, aac_events):
    """Every error source in the same units (1 standard deviation, ln units where marked)."""
    rep = []
    for _, g in loops_valid.groupby("file"):                       # repeatability: next cycle at almost the same amplitude
        g = g.sort_values("cycle")
        same = np.abs(np.diff(np.log(g["theta_a"].values))) < 0.1
        rep += list(zip(np.diff(np.log(g["K"].values))[same], np.diff(np.log(g["beta"].clip(lower=1e-4).values))[same]))
    rep = np.array(rep)
    lv = loops_valid[loops_valid["AAc"] <= 10]
    lawK = np.log(lv["K"] / 2 / desilva_K(lv["theta_a"]))
    lawB = np.log(lv["beta"].clip(lower=1e-4) / desilva_beta(lv["theta_a"], lv["AAc"]))
    drc = (fc_ok["Dr_check"] - fc_ok["Dr"]).groupby(fc_ok["event"]).first().dropna()
    sd_rep = fc_ok.groupby("series")["Dr_sd_reported"].median()
    unc = {"measurement: K repeatability (ln)": rep[:, 0].std() / np.sqrt(2),
           "measurement: β repeatability (ln)": rep[:, 1].std() / np.sqrt(2),
           "preparation: reported vs back-calculated Dr [pp]": drc.std(),
           "preparation: σ(Dr) reported by the labs [pp]": sd_rep[sd_rep.between(1, 20)].median(),
           "simplified law: K around de Silva (ln)": lawK.std(),
           "simplified law: β around de Silva (ln)": lawB.std(),
           "simplified law: A/Ac from Deng & Kutter + Bolton (ln)": np.log(aac_events["ratio"]).std(),
           "laboratory: τ of the Bayesian model (ln)": tau}
    t = pd.Series(unc).to_frame("1 standard deviation")
    t["as a factor"] = np.where(t.index.str.contains(r"\(ln\)"), np.exp(t.iloc[:, 0]), np.nan)
    return t


# =========================================================================================== CANN macro-element
N_SEG, N_PT = 40, 16                     # at most 40 loading branches per test, each resampled to 16 points
SCALES = torch.tensor([0.25, 1.0, 4.0])  # fixed widths of the three tanh basis functions
CANN_IN = ["Dr", "IR", "lAAc", "DL", "centrifuge"]


def reversals(th, frac=0.05):
    """Indices where the rotation changes direction (a reversal must exceed frac of the range: ignores noise)."""
    h = frac * (np.percentile(th, 99) - np.percentile(th, 1))
    rev, d, e = [0], 0, 0
    for i in range(1, len(th)):
        if d == 0:
            if abs(th[i] - th[0]) > h:
                d, e = np.sign(th[i] - th[0]), i
        elif d > 0:
            if th[i] >= th[e]:
                e = i
            elif th[e] - th[i] > h:
                rev.append(e)
                d, e = -1, i
        else:
            if th[i] <= th[e]:
                e = i
            elif th[i] - th[e] > h:
                rev.append(e)
                d, e = 1, i
    return rev + [len(th) - 1]


def branches(th, m):
    """Split one test into loading branches (reversal to reversal), each resampled to N_PT points."""
    rev = reversals(th)[: N_SEG + 1]
    TH, MM = np.zeros((N_SEG, N_PT)), np.zeros((N_SEG, N_PT))
    ok = np.zeros(N_SEG, bool)
    for k, (a, b) in enumerate(zip(rev[:-1], rev[1:])):
        idx = np.linspace(a, b, N_PT).round().astype(int)
        TH[k], MM[k], ok[k] = th[idx], m[idx], True
    last = ok.sum() - 1
    TH[last + 1:], MM[last + 1:] = TH[last, -1], MM[last, -1]
    return TH, MM, ok


def loop_tensor(meta, files, loops):
    """All records whose loops passed G3/G4 as tensors of loading branches + one info row per test."""
    rows, TH, MM, OK = [], [], [], []
    good = loops[loops["valid"]]["file"].unique()
    for key, g in meta[meta["key"].isin(files)].groupby("key", sort=False):
        f = files[key]
        if f.name not in good:
            continue
        d = read_th(f)
        step = max(1, len(d) // 20000)
        th, m = d["th"].values[::step], d["m"].values[::step]
        t_, m_, ok = branches(th, m)
        if ok.sum() < 2:
            continue
        info = g.iloc[0]
        rows.append(dict(file=f.name, series=info["series"], sand=info["sand"], Dr=info["Dr"],
                         IR=float(bolton_IR(info["Dr"], info["q"])), AAc=info["AAc"],
                         DL=info["DL"] if pd.notna(info["DL"]) else 0.0, centrifuge=info["centrifuge"],
                         facility=info["facility"], n_branch=int(ok.sum())))
        TH.append(t_)
        MM.append(m_)
        OK.append(ok)
    return pd.DataFrame(rows), np.array(TH), np.array(MM), np.array(OK)


class MacroCANN(nn.Module):
    """Network x → 6 raw numbers → 6 physical parameters that can only take admissible values:
    cap = m_cap/m_lim in [0.7, 1.6]; θ_ref in [1e-4, 3e-2] rad; η in [0, 1] (share of hysteretic soil yielding;
    1 − η = non-linear elastic uplift); w_k ≥ 0, Σ w_k = 1 (weights of the bounded, monotone backbone).
    The law can never exceed m_cap, never create energy (G3) and keeps β ≤ 2/π (G4) — by construction."""

    def __init__(self, n_in, hidden=16, use_inputs=True, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.use_inputs = use_inputs
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 6))

    def params(self, X):
        o = self.net(X if self.use_inputs else torch.zeros_like(X))
        return dict(cap=0.7 + 0.9 * torch.sigmoid(o[:, 0]), th_ref=10 ** (-4 + 2.5 * torch.sigmoid(o[:, 1])),
                    eta=torch.sigmoid(o[:, 2]), w=torch.softmax(o[:, 3:], 1))


def g_basis(x, w):
    """Monotone bounded backbone: g(0) = 0, g(±∞) = ±1, g' > 0."""
    return (w[:, None, :] * torch.tanh(x[..., None] / SCALES)).sum(-1)


def simulate(p, m_lim, TH, m0):
    """Moment response to a rotation history: m = (1 − η)·m_cap·g(θ/θ_ref) + η·m_H, where m_H follows the
    Masing rule (after a reversal at (θ_r, m_r): m_H = m_r + 2·m_cap·g((θ − θ_r)/(2θ_ref)), capped at ±m_cap)."""
    mcap = (p["cap"] * m_lim)[:, None]
    thr, eta = p["th_ref"][:, None], p["eta"][:, None]
    out, m_r, th_r = [], m0, TH[:, 0, 0]
    for s in range(TH.shape[1]):
        th = TH[:, s, :]
        fac = 1.0 if s == 0 else 2.0
        th_r = th[:, 0] if s > 0 else th_r
        mH = m_r[:, None] + fac * mcap * g_basis((th - th_r[:, None]) / (fac * thr), p["w"])
        mH = torch.maximum(torch.minimum(mH, mcap), -mcap)
        mN = mcap * g_basis(th / thr, p["w"])
        out.append((1 - eta) * mN + eta * mH)
        m_r = mH[:, -1]
    return torch.stack(out, 1)


class LoopData:
    """Tensors of loading branches + one info row per test (LT)."""

    def __init__(self, LT, TH, MM, OK):
        self.LT, self.TH, self.MM, self.OK = LT, TH, MM, OK
        self.LT["m_lim"] = 1 - 1 / self.LT["AAc"]

    def to_torch(self, idx):
        d = self.LT.iloc[idx]
        X = np.c_[d["Dr"] / 100, d["IR"] / 4, np.log10(d["AAc"]), d["DL"], d["centrifuge"]]
        return (torch.tensor(X), torch.tensor(d["m_lim"].values), torch.tensor(self.TH[idx]),
                torch.tensor(self.MM[idx]), torch.tensor(self.OK[idx], dtype=torch.float64))

    def series_weights(self, idx):
        """Every campaign weighs the same in the loss (otherwise the law would be that of the largest campaign)."""
        s = self.LT["series"].iloc[idx]
        w = 1 / s.map(s.value_counts()).values
        return torch.tensor(w / w.sum())


def fit_cann(data, idx, use_inputs=True, epochs=700, seed=0, lr=0.02):
    """Train the macro-element CANN (Adam; moment error normalised by each test's capacity; campaigns weighted equally)."""
    X, ml, TH, MM, OK = data.to_torch(idx)
    w = data.series_weights(idx)
    model = MacroCANN(X.shape[1], use_inputs=use_inputs, seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        mp = simulate(model.params(X), ml, TH, MM[:, 0, 0])
        err = ((mp - MM) / ml[:, None, None]) ** 2 * OK[..., None]
        loss = ((err.sum((1, 2)) / (OK.sum(1) * N_PT)) * w).sum()
        loss.backward()
        opt.step()
    return model.state_dict(), float(loss)


def predict_cann(data, state, idx, use_inputs=True):
    X, ml, TH, MM, OK = data.to_torch(idx)
    model = MacroCANN(X.shape[1], use_inputs=use_inputs)
    model.load_state_dict(state)
    with torch.no_grad():
        p = model.params(X)
        mp = simulate(p, ml, TH, MM[:, 0, 0])
    return mp.numpy(), {k: v.numpy() for k, v in p.items()}


def nrmse(data, idx, mp):
    """Per test: RMS moment error / RMS measured moment (0 = perfect, 1 = as bad as predicting 0)."""
    MM, OK = data.MM[idx], data.OK[idx][..., None]
    return np.sqrt(((mp - MM) ** 2 * OK).sum((1, 2)) / ((MM ** 2) * OK).sum((1, 2)))


def cycles_of(data, idx, mp):
    """Same cycle detector on measured and predicted moments (same rotation path); pair the cycles."""
    rows = []
    for j, i in enumerate(idx):
        ok = data.OK[i]
        th, mo, pr = data.TH[i][ok].ravel(), data.MM[i][ok].ravel(), mp[j][ok].ravel()
        co, cp = split_cycles(pd.DataFrame({"th": th, "m": mo})), split_cycles(pd.DataFrame({"th": th, "m": pr}))
        n = min(len(co), len(cp))
        if n == 0:
            continue
        rows.append(pd.DataFrame({"test": i, "series": data.LT["series"].iloc[i], "sand": data.LT["sand"].iloc[i],
                                  "AAc": data.LT["AAc"].iloc[i], "theta_a": co["theta_a"].values[:n],
                                  "K_meas": co["K"].values[:n], "K_pred": cp["K"].values[:n],
                                  "beta_meas": co["beta"].values[:n], "beta_pred": cp["beta"].values[:n]}))
    return pd.concat(rows, ignore_index=True)
