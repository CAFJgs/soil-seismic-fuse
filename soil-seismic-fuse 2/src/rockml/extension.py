"""Extension of the original project (notebook 03).

One validation design shared by four models (linear baseline, XGBoost, a physics-guided Bayesian neural network and
the campaign model), robustness to the random seed and physical plausibility. Every Bayesian model is fitted once per
training set, and all fits of one model are sampled side by side, in one tensor, by a single Hamiltonian Monte Carlo
run (`hmc_batched`).

The campaign model has the same likelihood as `models.HierSettlement` (notebook 02): physics library times a
multiplicative campaign factor, Student-t noise on the asinh scale. It is re-implemented here so that its folds can be
sampled in the same batched run as the neural network; it uses a log-normal prior on the noise scale.
"""
import math

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

from . import SEED
from .data import bolton_IR
from .models import COLS, make_xgb, rhat

SEEDS = (42, 7, 123)                       # the first seed gives the main results; all three are compared
TESTS = ["known campaign", "unseen campaign", "earthquake (FoRDy)"]
LEVELS = np.arange(10, 100, 10)            # promised coverages for the calibration curves
TH_REF = 0.1                               # rad: typical cumulative rotation; only sets the unit of the network output
BNN_HMC = dict(chains=4, burn=300, keep=200, n_leap=40, target=0.65)
CAMPAIGN_HMC = dict(chains=4, burn=1000, keep=600, n_leap=40, target=0.8, adapt_mass=True)
LIBRARY = ["√θ", "θ·(Ac/A)²", "√θ·(Ac/A)", "√θ·(D/L)", "θ·centrifuge", "√θ·Dr", "θ·I_R"]
SOIL_TERMS = [5, 6]


# ============================================================================================ validation design
def grouped_folds(groups, k, seed):
    """k folds that never cut a group: the groups are shuffled once and dealt to the folds in turn."""
    order = np.random.default_rng(seed).permutation(np.unique(groups))
    fold = pd.Series(np.arange(len(order)) % k, index=order).loc[groups].to_numpy()
    return [(np.where(fold != i)[0], np.where(fold == i)[0]) for i in range(k)]


def leave_one_group_out(groups):
    """One fold per group: train on all other groups, test on this one."""
    return [(np.where(groups != g)[0], np.where(groups == g)[0]) for g in np.unique(groups)]


def random_folds(n, k, seed):
    """Ordinary K-fold that ignores tests and campaigns (used only to measure leakage)."""
    fold = np.random.default_rng(seed).permutation(n) % k
    return [(np.where(fold != i)[0], np.where(fold == i)[0]) for i in range(k)]


def make_splits(fc, seed):
    """Known campaign: whole footing tests dealt to 5 folds. Unseen campaign: one whole campaign per fold."""
    return {"known campaign": grouped_folds(fc["event"].to_numpy(), 5, seed),
            "unseen campaign": leave_one_group_out(fc["series"].to_numpy())}


def audit(splits, groups):
    """Every row tested exactly once; shares of the folds; groups that appear in training and test of one fold."""
    n = len(groups)
    tested = np.concatenate([te for _, te in splits])
    assert np.array_equal(np.sort(tested), np.arange(n)), "a row is tested twice or never"
    share = [100 * len(te) / n for _, te in splits]
    return {"folds": len(splits), "test share per fold [%]": f"{min(share):.0f}-{max(share):.0f}",
            "train share per fold [%]": f"{100 - max(share):.0f}-{100 - min(share):.0f}",
            "groups in train and test": max(len(set(groups[tr]) & set(groups[te])) for tr, te in splits)}


def features(df):
    """The derived inputs, row by row (no statistic of the data set is involved)."""
    return df.assign(lth=np.log10(df["th_cum"]), lAAc=np.log10(df["AAc"]), IR=bolton_IR(df["Dr"], df["q"]))


def training_sets(splits, n):
    """All FoRCy packets first, then one training set per fold of every test. Returns (fits, boolean mask F x n)."""
    fits = [("all FoRCy", np.arange(n), None)] + [(test, tr, te) for test, folds in splits.items() for tr, te in folds]
    train = np.zeros((len(fits), n), bool)
    for f, (_, tr, _) in enumerate(fits):
        train[f, tr] = True
    return fits, train


# ============================================================================================ point predictors
def scores(y_true, y_pred):
    return {"R²": r2_score(y_true, y_pred), "MAE [% of L]": mean_absolute_error(y_true, y_pred)}


def evaluate(make_model, X, y, X_eq, splits):
    """Out-of-fold predictions for the two cross-validations, and the fit on all FoRCy packets for the earthquake events."""
    pred = {}
    for test, folds in splits.items():
        pred[test] = np.full_like(y, np.nan)
        for tr, te in folds:
            pred[test][te] = make_model().fit(X[tr], y[tr]).predict(X[te])
    model_all = make_model().fit(X, y)
    pred["earthquake (FoRDy)"] = model_all.predict(X_eq)
    return pred, model_all


def skill(pred, truth):
    return pd.DataFrame({t: scores(truth[t], pred[t]) for t in TESTS}).T


def point_models(X, y, X_eq, splits, seed):
    """Linear baseline and monotone XGBoost under one validation design."""
    lin, lin_all = evaluate(LinearRegression, X, y, X_eq, splits)
    xg, xg_all = evaluate(lambda: make_xgb(seed), X, y, X_eq, splits)
    return {"Linear baseline": (lin, lin_all), "XGBoost": (xg, xg_all)}


# ============================================================================================ Hamiltonian Monte Carlo
def hmc_batched(model, chains=4, burn=300, keep=200, n_leap=40, target=0.65, seed=SEED, adapt_mass=False):
    """Hamiltonian Monte Carlo for all fits of `model` and all chains at once.

    model.log_post(w) takes parameters of shape (F, chains, D) and returns (F, chains).
    Burn-in adapts one step size per fit towards the target acceptance and, optionally, a diagonal mass matrix.
    Returns the kept draws W (F, chains, keep, D) and diagnostics.
    """
    gen = torch.Generator().manual_seed(seed)
    w = 0.5 * torch.randn(model.F, chains, model.D, generator=gen)
    w[..., -1] = np.log(0.3)

    def V_and_grad(w):
        w = w.detach().requires_grad_(True)
        lp = model.log_post(w)
        dlp = torch.autograd.grad(lp.sum(), w)[0]
        bad = ~torch.isfinite(lp)
        return (-lp).detach().masked_fill(bad, np.inf), (-dlp).masked_fill(bad[..., None], 0.0)

    V, dV = V_and_grad(w)
    log_delta = torch.full((model.F, 1, 1), np.log(0.01))
    m_inv = torch.ones(model.F, 1, model.D)
    kept, warm, trace_V, trace_acc = [], [], [], []
    for it in range(burn + keep):
        delta = log_delta.exp()
        r = torch.randn(w.shape, generator=gen) / m_inv.sqrt()                  # momentum r ~ N(0, M)
        z, p = w.clone(), r - 0.5 * delta * dV                                  # leapfrog: half step in momentum
        for step in range(n_leap):
            z = z + delta * m_inv * p                                           # full step in position
            Vz, dVz = V_and_grad(z)
            if step < n_leap - 1:
                p = p - delta * dVz                                             # full step in momentum
        p = p - 0.5 * delta * dVz                                               # final half step
        H_old = V + 0.5 * (m_inv * r ** 2).sum(-1)
        H_new = Vz + 0.5 * (m_inv * p ** 2).sum(-1)
        alpha = torch.exp(torch.clamp(H_old - H_new, max=0.0)).nan_to_num(0.0)  # Metropolis acceptance
        accept = torch.rand(alpha.shape, generator=gen) < alpha
        w[accept], V[accept], dV[accept] = z[accept], Vz[accept], dVz[accept]
        if it < burn:
            log_delta += 0.2 * (alpha.mean(1, keepdim=True)[..., None] - target) * (1 - it / burn)
            if adapt_mass and burn // 4 <= it < burn // 2:
                warm.append(w.clone())
            if adapt_mass and it == burn // 2:
                m_inv = torch.cat(warm, 1).var(1, keepdim=True).clamp(1e-4, 1e2)
        else:
            kept.append(w.clone())
        trace_V.append(V.clone())
        trace_acc.append(alpha.mean().item())
    return torch.stack(kept, 2).numpy(), dict(delta=log_delta.exp().flatten().numpy(), accept=float(np.mean(trace_acc[burn:])),
                                             trace_V=torch.stack(trace_V, -1).numpy(), trace_acc=np.array(trace_acc))


# ============================================================================================ physics-guided BNN
class PhysicsGuidedBNN:
    """asinh(s/L) ~ Normal( asinh( sqrt(θ_cum/θ_ref) · g_w(x) ), σ² ),  g_w = one hidden layer of H tanh units.

    Prior: every weight and bias ~ N(0, 1); log σ ~ N(log 0.3, 1). The factor sqrt(θ_cum/θ_ref) makes the predicted
    settlement exactly zero at zero rotation for every weight vector. F fits are stored side by side; each one scales
    its inputs with the mean and standard deviation of its own training rows.
    """

    def __init__(self, X, y, th_cum, train, H=16):
        self.F, self.P, self.H = train.shape[0], X.shape[1], H
        self.mu = np.stack([X[t].mean(0) for t in train])
        self.sd = np.stack([X[t].std(0) for t in train]) + 1e-12
        self.Xs = torch.tensor((X[None] - self.mu[:, None]) / self.sd[:, None])
        self.mask = torch.tensor(train, dtype=torch.float64)
        self.r = torch.tensor(np.sqrt(th_cum / TH_REF))
        self.y = torch.tensor(np.arcsinh(y))
        self.D = self.P * H + 2 * H + 2

    def g(self, w, Xs):
        """Network output for parameters w (F, C, D) and inputs Xs (F, m, P) -> (F, C, m)."""
        P, H = self.P, self.H
        W1 = w[..., :P * H].reshape(*w.shape[:2], P, H)
        b1 = w[..., P * H:P * H + H]
        w2 = w[..., P * H + H:P * H + 2 * H]
        b2 = w[..., P * H + 2 * H]
        h = torch.tanh(Xs[:, None] @ W1 / np.sqrt(P) + b1[:, :, None, :])
        return (h @ w2[..., None])[..., 0] / np.sqrt(H) + b2[..., None]

    def log_post(self, w):
        mean = torch.asinh(self.r * self.g(w, self.Xs))
        sig = w[..., -1].exp()[..., None]
        loglik = ((-torch.log(sig) - 0.5 * ((self.y - mean) / sig) ** 2) * self.mask[:, None, :]).sum(-1)
        logprior = -0.5 * (w[..., :-1] ** 2).sum(-1) - 0.5 * (w[..., -1] - np.log(0.3)) ** 2
        return loglik + logprior

    def predict(self, W, f, X_new, th_new, rng, noise=True):
        """Posterior predictive draws (S, m) of s/L from fit f, one per kept parameter vector in W (S, D)."""
        Xn = torch.tensor((X_new - self.mu[f]) / self.sd[f])[None]
        with torch.no_grad():
            s = (torch.tensor(np.sqrt(th_new / TH_REF)) * self.g(torch.tensor(W)[None], Xn))[0].numpy()
        if not noise:
            return s
        return np.sinh(np.arcsinh(s) + np.exp(W[:, -1])[:, None] * rng.standard_normal(s.shape))


def rhat_rows(model, W, f, X, th, rows):
    """R-hat of the network output at the given rows, from the chains of fit f (one value per row)."""
    out = np.stack([model.predict(W[f, c], f, X[rows], th[rows], None, noise=False) for c in range(W.shape[1])])
    return np.array([rhat(out[:, :, i]) for i in range(len(rows))])


def bnn_draws(model, W, fits, X, th, X_eq, th_eq, seed):
    """Predictive draws for the three tests: every packet is predicted by the fit that never saw it."""
    rng = np.random.default_rng(seed)
    flat = lambda f: W[f].reshape(-1, model.D)
    n = X.shape[0]
    draws = {t: np.zeros((W.shape[1] * W.shape[2], n)) for t in TESTS[:2]}
    for f, (test, tr, te) in enumerate(fits):
        if te is not None:
            draws[test][:, te] = model.predict(flat(f), f, X[te], th[te], rng)
    draws[TESTS[2]] = model.predict(flat(0), 0, X_eq, th_eq, rng)
    return draws


# ============================================================================================ campaign model
def library(df):
    """Physics library Φ(x); every term is zero at zero rotation."""
    t, a = df["th_cum"].to_numpy(float), 1.0 / df["AAc"].to_numpy(float)
    st = np.sqrt(t)
    return np.column_stack([st, t * a ** 2, st * a, st * df["DL"].to_numpy(float), t * df["centrifuge"].to_numpy(float),
                            st * df["Dr"].to_numpy(float) / 100, t * df["IR"].to_numpy(float)])


class CampaignModel:
    """asinh(s/L) ~ StudentT( ν, asinh( exp(b_c) · Φ(x)·ξ ), σ ),  b_c = τ (z_c − mean z),  z_c ~ N(0, 1).

    Priors: ξ ~ N(0, 5²) on the library scaled by its training standard deviation; τ ~ HalfNormal(1);
    ν ~ Gamma(2, 0.1); log σ ~ N(log 0.3, 1). Parameter vector: [ξ (P), z (J), log τ, log ν, log σ].
    """

    def __init__(self, Phi, y, campaign, train, without_soil=()):
        self.F, self.P = train.shape[0], Phi.shape[1]
        self.names, idx = np.unique(campaign, return_inverse=True)
        self.J = len(self.names)
        self.seen = np.stack([np.isin(np.arange(self.J), idx[t]) for t in train])
        self.use = np.ones((self.F, self.P))
        for f in without_soil:
            self.use[f, SOIL_TERMS] = 0.0
        self.sc = np.stack([Phi[t].std(0) for t in train])
        self.Xs = torch.tensor(Phi[None] / self.sc[:, None] * self.use[:, None])
        self.y, self.idx = torch.tensor(np.arcsinh(y)), torch.tensor(idx)
        self.mask, self.seen_t = torch.tensor(train, dtype=torch.float64), torch.tensor(self.seen, dtype=torch.float64)
        self.D = self.P + self.J + 3

    def log_post(self, w):
        xi, z = w[..., :self.P], w[..., self.P:self.P + self.J]
        tau, nu, sig = w[..., -3].exp(), w[..., -2].exp()[..., None], w[..., -1].exp()[..., None]
        s = self.seen_t[:, None, :]
        b = tau[..., None] * (z - (z * s).sum(-1, keepdim=True) / s.sum(-1, keepdim=True)) * s
        mean = torch.asinh(torch.exp(b[..., self.idx]) * (xi @ self.Xs.transpose(1, 2)))
        res = (self.y - mean) / sig
        loglik = ((torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi) - torch.log(sig)
                   - (nu + 1) / 2 * torch.log1p(res ** 2 / nu)) * self.mask[:, None, :]).sum(-1)
        logprior = (-0.5 * (xi / 5) ** 2).sum(-1) - 0.5 * (z ** 2).sum(-1) - 0.5 * tau ** 2 + w[..., -3] \
            + 2 * w[..., -2] - 0.1 * nu[..., 0] - 0.5 * (w[..., -1] - np.log(0.3)) ** 2
        return loglik + logprior

    def log_factors(self, W, f):
        """Posterior draws of b_c for fit f, shape (S, J); zero for campaigns outside its training set."""
        z, s = W[:, self.P:self.P + self.J], self.seen[f]
        return np.exp(W[:, -3])[:, None] * (z - z[:, s].mean(1, keepdims=True)) * s

    def predict(self, W, f, Phi_new, campaign_new, rng, noise=True):
        """Predictive draws (S, m). A campaign in the training set of fit f uses its own factor; any other campaign
        receives one new factor per draw, b_new ~ N(0, τ²), shared by all its rows."""
        b_known, b = self.log_factors(W, f), np.zeros((len(W), len(campaign_new)))
        for c in np.unique(campaign_new):
            k = np.where(self.names == c)[0]
            known = len(k) == 1 and self.seen[f, k[0]]
            b[:, campaign_new == c] = (b_known[:, k[0]] if known else np.exp(W[:, -3]) * rng.standard_normal(len(W)))[:, None]
        s = np.exp(b) * ((W[:, :self.P] * self.use[f] / self.sc[f]) @ Phi_new.T)
        if not noise:
            return s
        t_noise = rng.standard_t(np.exp(W[:, -2])[:, None], size=s.shape)
        return np.sinh(np.clip(np.arcsinh(s) + np.exp(W[:, -1])[:, None] * t_noise, -30, 30))


def campaign_rhat(model, W, f):
    """Largest R-hat over log τ, the campaign factors of the training campaigns and the active library coefficients."""
    b = np.stack([model.log_factors(W[f, c], f) for c in range(W.shape[1])])
    return {"log τ": rhat(W[f][:, :, -3]),
            "b_c (max)": max(rhat(b[:, :, j]) for j in np.where(model.seen[f])[0]),
            "ξ (max)": max(rhat(W[f][:, :, p]) for p in np.where(model.use[f] > 0)[0])}


def campaign_draws(model, W, fits, Phi, campaign, Phi_eq, campaign_eq, seed):
    rng = np.random.default_rng(seed)
    flat = lambda f: W[f].reshape(-1, model.D)
    draws = {t: np.zeros((W.shape[1] * W.shape[2], Phi.shape[0])) for t in TESTS[:2]}
    for f, (test, tr, te) in enumerate(fits):
        if te is not None:
            draws[test][:, te] = model.predict(flat(f), f, Phi[te], campaign[te], rng)
    draws[TESTS[2]] = model.predict(flat(0), 0, Phi_eq, campaign_eq, rng)
    return draws


# ============================================================================================ bands and coverage
def band_summary(draws, truth, point):
    """Point prediction (mean or median of the draws), central 90 % band, scores and calibration curve per test."""
    centre, band, table, curve = {}, {}, {}, {}
    for test, d in draws.items():
        yt = truth[test]
        centre[test] = d.mean(0) if point == "mean" else np.median(d, 0)
        lo, hi = np.quantile(d, [0.05, 0.95], axis=0)
        band[test] = (lo, hi)
        table[test] = {**scores(yt, centre[test]), "inside 90 % band": np.mean((yt >= lo) & (yt <= hi)),
                       "band width [% of L]": np.median(hi - lo)}
        curve[test] = np.array([100 * np.mean((yt >= np.quantile(d, 0.5 - l / 200, 0)) & (yt <= np.quantile(d, 0.5 + l / 200, 0)))
                                for l in LEVELS])
    return centre, band, pd.DataFrame(table).T.loc[TESTS], curve


def within_campaign_share(fc, cols=COLS):
    """Share of the variance of each input that lies within campaigns (0 = constant inside every campaign)."""
    return {c: float(fc.groupby("series")[c].transform(lambda v: v - v.mean()).var() / fc[c].var()) for c in cols}
