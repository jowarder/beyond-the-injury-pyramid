"""Run Issue 4 evaluation: overlapping vs non-overlapping windows, unique events, mine-clustered CIs.

Usage: python issue4_run.py PRED_PARQUET ACCIDENTS_PARQUET OUT_DIR [--B 1000] [--prob-cols a,b]
PRED_PARQUET columns: MINE_ID, q, Y, population, <one score column per rung>.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from issue4_lib import (PHASES, HOLD_ORIGINS, qlabel, load_incidents, rank_metrics, calib_metrics,  # noqa: E402
                        unique_event_metrics, pct_ci)

KS = (0.01, 0.05)


class Fast:
    """Precomputed tie-groups for one (rows, score) so bootstrap reps only re-weight."""

    def __init__(self, y, s, mine_idx):
        o = np.argsort(-s, kind="mergesort")
        ss = s[o]
        self.brk = np.r_[0, np.flatnonzero(np.diff(ss) != 0) + 1, len(ss)]
        self.y = y[o].astype(float)
        self.mi = mine_idx[o]

    def metrics(self, wm):
        w = wm[self.mi].astype(float)
        st = self.brk[:-1]
        cp = np.add.reduceat(self.y * w, st)
        cw = np.add.reduceat(w, st)
        cn = cw - cp
        P, Wt = cp.sum(), cw.sum()
        N = Wt - P
        r = {}
        r["auroc"] = (cp * (N - np.cumsum(cn)) + 0.5 * cp * cn).sum() / (P * N) if P > 0 and N > 0 else np.nan
        tp, al = np.cumsum(cp), np.cumsum(cw)
        with np.errstate(invalid="ignore", divide="ignore"):
            r["auprc"] = (cp / P * np.where(al > 0, tp / al, 0)).sum() if P > 0 else np.nan
        prev = P / Wt
        before = np.r_[0, al[:-1]]
        for k in KS:
            K = k * Wt
            frac = np.clip(np.divide(K - before, cw, out=np.zeros_like(cw), where=cw > 0), 0, 1)
            TP = (frac * cp).sum()
            t = f"top{int(round(k * 100))}"
            r[f"{t}_lift"] = TP / K / prev if prev > 0 else np.nan
            r[f"{t}_recall"] = TP / P if P > 0 else np.nan
        return r


class FastUnique:
    """Unique-incident capture for top-k% flags, re-weightable by mine multiplicity."""

    def __init__(self, d, s, inc, mine_idx, seed=0):
        rng = np.random.default_rng(seed)
        jit = rng.random(len(d))
        o = np.lexsort((-jit, -s))  # by score desc, jitter desc
        self.mi = mine_idx[o]
        self.y = d["Y"].to_numpy()[o]
        pos_of = np.empty(len(o), int)
        pos_of[o] = np.arange(len(o))
        rows = pd.DataFrame({"MINE_ID": d["MINE_ID"].to_numpy(), "t": d["q"].to_numpy(), "pos": pos_of})
        ik = inc.drop_duplicates(["MINE_ID", "date"])[["MINE_ID", "q", "date"]]
        m = ik.merge(rows, on="MINE_ID")
        m = m[(m["q"] >= m["t"] + 2) & (m["q"] <= m["t"] + 4)]
        key = m["MINE_ID"].astype(str) + "|" + m["date"].astype(str)
        codes, uniq = pd.factorize(key)
        self.n_inc = len(uniq)
        self.inc_id = codes
        self.inc_pos = m["pos"].to_numpy()
        first = m.assign(c=codes).drop_duplicates("c").sort_values("c")
        self._inc_mine_ids = first["MINE_ID"].to_numpy()

    def bind(self, mine_index):
        self.inc_mi = mine_index.get_indexer(self._inc_mine_ids)

    def metrics(self, wm):
        w = wm[self.mi].astype(float)
        cw = np.cumsum(w)
        Wt = cw[-1]
        wi = wm[self.inc_mi].astype(float)
        n = wi.sum()
        r = {"unique_incidents": n}
        for k in KS:
            t = f"top{int(round(k * 100))}"
            flagged = (cw <= np.ceil(k * Wt - 1e-9) + 1e-9) & (w > 0)
            capd = np.zeros(self.n_inc, bool)
            sel = flagged[self.inc_pos]
            capd[self.inc_id[sel]] = True
            r[f"{t}_unique_incident_recall"] = (wi * capd).sum() / n if n > 0 else np.nan
            # distinct mines flagged
            fm = np.zeros(len(wm), bool)
            fm[self.mi[flagged]] = True
            r[f"{t}_distinct_mines_flagged"] = (wm * fm).sum()
        return r


def summarize(point, boots):
    out = {}
    for k, v in point.items():
        b = [bb.get(k, np.nan) for bb in boots]
        lo, hi = pct_ci(b)
        out[k] = {"est": float(v) if v is not None else None, "lo": lo, "hi": hi}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("acc")
    ap.add_argument("out")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--prob-cols", default="")
    ap.add_argument("--populations", default="FULL,NARR")
    ap.add_argument("--origins", default=",".join(map(str, HOLD_ORIGINS)))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(a.pred)
    pred["MINE_ID"] = pred["MINE_ID"].astype(str)
    inc = load_incidents([a.acc])
    inc["MINE_ID"] = inc["MINE_ID"].astype(str)
    origins = [int(x) for x in a.origins.split(",")]
    phases = {k: v for k, v in PHASES.items() if all(q in origins for q in v)}
    rungs = [c for c in pred.columns if c not in ("MINE_ID", "q", "Y", "population", "quarter", "period")]
    prob_cols = [c for c in a.prob_cols.split("|") if c]
    results, tables = {}, []
    for pop in a.populations.split(","):
        D = pred[(pred["population"] == pop) & pred["q"].isin(origins)].reset_index(drop=True)
        mines = pd.Index(D["MINE_ID"].unique())
        midx = mines.get_indexer(D["MINE_ID"])
        rng = np.random.default_rng(20261216)
        W = np.stack([np.bincount(rng.integers(0, len(mines), len(mines)), minlength=len(mines))
                      for _ in range(a.B)])
        designs = {"overlapping": np.ones(len(D), bool)}
        for ph, qs in phases.items():
            designs[ph] = D["q"].isin(qs).to_numpy()
        for q in origins:
            designs[f"single_{qlabel(q)}"] = (D["q"] == q).to_numpy()
        res_pop = {"n_rows": int(len(D)), "n_pos": int(D["Y"].sum()), "n_mines": int(len(mines)),
                   "designs": {k: {"n_rows": int(m.sum()), "n_pos": int(D.loc[m, "Y"].sum()),
                                   "n_mines": int(D.loc[m, "MINE_ID"].nunique())} for k, m in designs.items()},
                   "rungs": {}}
        for rung in rungs:
            if D[rung].isna().any():
                continue
            s_all = D[rung].to_numpy(float)
            rr = {}
            fasts, ufasts = {}, {}
            for dn, m in designs.items():
                sub = D[m].reset_index(drop=True)
                s = s_all[m]
                fasts[dn] = Fast(sub["Y"].to_numpy(), s, midx[m])
                if dn == "overlapping" or dn in phases:
                    uf = FastUnique(sub, s, inc, midx[m])
                    uf.bind(mines)
                    ufasts[dn] = uf
            ones = np.ones(len(mines), int)
            point = {dn: f.metrics(ones) for dn, f in fasts.items()}
            upoint = {dn: f.metrics(ones) for dn, f in ufasts.items()}
            boot = {dn: [] for dn in fasts}
            uboot = {dn: [] for dn in ufasts}
            for b in range(a.B):
                for dn, f in fasts.items():
                    boot[dn].append(f.metrics(W[b]))
                for dn, f in ufasts.items():
                    uboot[dn].append(f.metrics(W[b]))
            # non-overlapping primary = mean over phases (computed within each bootstrap rep)
            ph = list(phases)

            def avg(list_of_dicts):
                return {k: float(np.nanmean([d[k] for d in list_of_dicts])) for k in list_of_dicts[0]}
            point["nonoverlap_mean"] = avg([point[p] for p in ph])
            boot["nonoverlap_mean"] = [avg([boot[p][b] for p in ph]) for b in range(a.B)]
            upoint["nonoverlap_mean"] = avg([upoint[p] for p in ph])
            uboot["nonoverlap_mean"] = [avg([uboot[p][b] for p in ph]) for b in range(a.B)]
            rr["rank"] = {dn: summarize(point[dn], boot[dn]) for dn in point}
            rr["unique"] = {dn: summarize(upoint[dn], uboot[dn]) for dn in upoint}
            # exact (non-bootstrap) unique-event counts for the paper's sentences
            rr["unique_counts"] = {}
            for dn in ["overlapping"] + ph:
                m = designs[dn]
                rr["unique_counts"][dn] = unique_event_metrics(D[m].reset_index(drop=True), s_all[m], inc)
            if rung in prob_cols:
                cal = {}
                for dn in ["overlapping"] + ph:
                    m = designs[dn]
                    y, p = D.loc[m, "Y"].to_numpy(), s_all[m]
                    pt = calib_metrics(y, p)
                    bs = [calib_metrics(y, p, W[b][midx[m]]) for b in range(a.B)]
                    cal[dn] = summarize(pt, bs)
                cpt = {k: float(np.mean([cal[p][k]["est"] for p in ph])) for k in cal[ph[0]]}
                # CI for phase mean needs per-rep mean: recompute quickly
                bs_mean = []
                for b in range(a.B):
                    vals = []
                    for p in ph:
                        m = designs[p]
                        vals.append(calib_metrics(D.loc[m, "Y"].to_numpy(), s_all[m], W[b][midx[m]]))
                    bs_mean.append({k: float(np.mean([v[k] for v in vals])) for k in vals[0]})
                cal["nonoverlap_mean"] = summarize(cpt, bs_mean)
                rr["calibration"] = cal
            res_pop["rungs"][rung] = rr
            for dn in ["overlapping", "nonoverlap_mean"] + ph:
                row = {"population": pop, "rung": rung, "design": dn}
                for k, v in rr["rank"][dn].items():
                    row[k] = v["est"]
                    row[k + "_lo"], row[k + "_hi"] = v["lo"], v["hi"]
                for k, v in rr["unique"][dn].items():
                    row["u_" + k] = v["est"]
                    row["u_" + k + "_lo"], row["u_" + k + "_hi"] = v["lo"], v["hi"]
                if "calibration" in rr and dn in rr["calibration"]:
                    for k, v in rr["calibration"][dn].items():
                        row[k] = v["est"]
                        row[k + "_lo"], row[k + "_hi"] = v["lo"], v["hi"]
                tables.append(row)
            print(pop, rung, "done", flush=True)
        results[pop] = res_pop
    (out / "issue4_results.json").write_text(json.dumps(results, indent=1, default=float))
    pd.DataFrame(tables).to_csv(out / "issue4_table_long.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
