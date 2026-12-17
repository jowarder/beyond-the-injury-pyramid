import numpy as np, pandas as pd
from scipy.special import expit, gammaln, digamma, polygamma

def irls(X, y, family, offset=None, maxiter=100, tol=1e-10, alpha=None):
    X = np.asarray(X, float); y = np.asarray(y, float); off = 0 if offset is None else np.asarray(offset, float)
    n, k = X.shape
    if family == "binomial": mu = (y + 0.5) / 2
    else: mu = y + 0.5
    eta = (np.log(mu/(1-mu)) if family=="binomial" else np.log(mu)) - off
    b = np.linalg.lstsq(X, eta, rcond=None)[0]
    dev_old = np.inf
    for it in range(maxiter):
        eta = X @ b + off
        if family == "binomial":
            mu = expit(eta); w = mu*(1-mu); z = eta - off + (y-mu)/np.maximum(w,1e-12)
        elif family == "poisson":
            mu = np.exp(eta); w = mu; z = eta - off + (y-mu)/mu
        elif family == "nb":
            mu = np.exp(eta); w = mu/(1+alpha*mu); z = eta - off + (y-mu)/mu
        XtW = X.T * w
        b_new = np.linalg.solve(XtW @ X + 1e-10*np.eye(k), XtW @ z)
        if np.max(np.abs(b_new - b)) < 1e-9: b = b_new; break
        b = b_new
    return b

def cluster_se(X, y, b, groups):
    X = np.asarray(X, float); mu = expit(X @ b); w = mu*(1-mu)
    H = (X.T * w) @ X; Hi = np.linalg.pinv(H, hermitian=True)
    sc = X * (y - mu)[:, None]
    g = pd.factorize(groups)[0]; G = g.max()+1
    S = np.zeros((G, X.shape[1])); np.add.at(S, g, sc)
    n, k = X.shape
    corr = G/(G-1) * (n-1)/(n-k)
    V = Hi @ (S.T @ S) @ Hi * corr
    return np.sqrt(np.diag(V))

def nb_alpha_ml(y, mu, lo=1e-4, hi=50):
    """ML for NB2 dispersion given mean vector (profile), by bisection on the score."""
    y = np.asarray(y, float)
    def score(a):
        r = 1/a
        return np.sum(digamma(y + r) - digamma(r) - np.log1p(a*mu) + (mu - y)/(r + mu) * 1.0) * (-r*r)
    # score wrt alpha; find root
    a_lo, a_hi = lo, hi
    s_lo, s_hi = score(a_lo), score(a_hi)
    for _ in range(100):
        m = np.sqrt(a_lo*a_hi); s = score(m)
        if np.sign(s) == np.sign(s_lo): a_lo, s_lo = m, s
        else: a_hi = m
    return np.sqrt(a_lo*a_hi)

def nb_loglik(y, mu, a):
    r = 1/a
    return np.sum(gammaln(y+r) - gammaln(r) - gammaln(y+1) + r*np.log(r/(r+mu)) + y*np.log(mu/(r+mu)))
