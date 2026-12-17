"""Frozen text block T for the FRA replication, pooled over reports in quarters t-7..t of each origin.
T1: 20 SVD components of window-mean TF-IDF (vocabulary, IDF and SVD fit on training-period data only).
T2: normalization-lexicon rate (as in MSHA R6), gamma-Poisson EB shrinkage with priors fit on training origins,
    level (t-7..t) and drift ((t-3..t) - (t-7..t-4)).
T3: window mean narrative length (log tokens).
All T features are standardized within origin quarter, as in MSHA."""
import re, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

LEX = re.compile(r"\b(as usual|usual|usually|routine|routinely|normal|normally|typical|typically|always|as always)\b")
TOK = re.compile(r"\b[a-z]{2,}\b")
N_SVD = 20

def clean(s):
    return " ".join(TOK.findall(s.lower()))

def window_matrix(P, R):
    """Sparse origins x reports matrix: 1 if report is from the origin's unit and in quarters t-7..t."""
    rows, cols = [], []
    ridx = R.groupby("unit").indices
    rq = R["q"].to_numpy()
    for i, (u, t) in enumerate(zip(P["unit"].to_numpy(), P["q"].to_numpy())):
        j = ridx.get(u)
        if j is None: continue
        j = j[(rq[j] >= t-7) & (rq[j] <= t)]
        rows.append(np.full(len(j), i)); cols.append(j)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(P), len(R)))

def half_matrices(P, R):
    rq = R["q"].to_numpy(); W = window_matrix(P, R).tocoo()
    t = P["q"].to_numpy()[W.row]; late = rq[W.col] >= t-3
    mk = lambda m: sp.csr_matrix((W.data[m], (W.row[m], W.col[m])), shape=W.shape)
    return mk(~late), mk(late)

def fit_prior(k, n):
    ok = n > 0; k, n = k[ok], n[ok]
    mu = k.sum()/n.sum(); r = k/n; s2 = np.sum(n*(r-mu)**2)/n.sum(); tau2 = max(s2 - mu/n.mean(), 1e-12)
    return mu**2/tau2, mu/tau2

def zq(x, q):
    s = pd.Series(x); g = s.groupby(q)
    return ((s - g.transform("mean"))/g.transform("std").replace(0, np.nan)).fillna(0).to_numpy()

class TextPipeline:
    def fit(self, R, P, train_q_max):
        txt = R["narrative"].map(clean)
        trR = (R["q"] <= train_q_max).to_numpy()
        self.vec = TfidfVectorizer(min_df=20, max_features=5000, sublinear_tf=True, stop_words="english").fit(txt[trR])
        W = window_matrix(P, R); n = np.asarray(W.sum(1)).ravel()
        X = sp.diags(1/np.maximum(n, 1)) @ W @ self.vec.transform(txt)
        trP = (P["q"] <= train_q_max).to_numpy()
        self.svd = TruncatedSVD(N_SVD, random_state=0).fit(X[trP])
        k, ntok = self._lex(R); kk, nn = W @ k, W @ ntok
        self.prior = fit_prior(kk[trP], nn[trP]); self.train_q_max = train_q_max
        return self

    def _lex(self, R):
        low = R["narrative"].str.lower()
        return low.map(lambda s: len(LEX.findall(s))).to_numpy(float), low.map(lambda s: len(TOK.findall(s))).to_numpy(float)

    def transform(self, R, P):
        txt = R["narrative"].map(clean)
        W = window_matrix(P, R); n = np.asarray(W.sum(1)).ravel()
        X = sp.diags(1/np.maximum(n, 1)) @ W @ self.vec.transform(txt)
        S = self.svd.transform(X)
        k, ntok = self._lex(R); a, b = self.prior
        A, Bm = half_matrices(P, R)
        sh = lambda kk, nn: 100*(a+kk)/(b+nn)
        level = sh(W @ k, W @ ntok); drift = sh(Bm @ k, Bm @ ntok) - sh(A @ k, A @ ntok)
        q = P["q"].to_numpy()
        T = pd.DataFrame({f"T_svd{i:02d}": zq(S[:, i], q) for i in range(S.shape[1])})
        T["T_lex_level"] = zq(level, q); T["T_lex_drift"] = zq(drift, q)
        T["T_len"] = zq(np.log1p((W @ ntok)/np.maximum(n, 1)), q)
        return T
