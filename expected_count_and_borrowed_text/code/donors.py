import numpy as np, pandas as pd

def match_keys(df):
    """Point-in-time donor matching variables, all defined at or before the origin quarter q."""
    k = pd.DataFrame(index=df.index)
    k["q"] = df["q"].to_numpy()                                   # era: same origin quarter
    k["state"] = df["MINE_ID"].astype(str).str.zfill(7).str[:2]   # MSHA district/state prefix of MINE_ID (assigned at registration)
    k["commodity"] = df["B_cat_COAL_METAL_IND"].astype(str)
    # size bucket: tercile of window hours within quarter x commodity (window t-7..t)
    k["size"] = df.groupby([df["q"], df["B_cat_COAL_METAL_IND"].astype(str)], observed=True)["B_log_hours_w8"] \
                  .transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)).astype(int)
    # operation type: any underground subunit (01) report in the window
    k["ug"] = (df["B_sub01_share"].fillna(0) > 0).astype(int)
    # contractor involvement in the window
    k["contr"] = (df["B_contractor_docs_w8"].fillna(0) > 0).astype(int)
    return k

def draw_donors(groups_list, rng, n):
    """groups_list: list of int group-id arrays from finest to coarsest. Each row gets a random OTHER row
    from its finest group with >=2 members; returns donor index array and the level used."""
    src = np.full(n, -1); level = np.full(n, -1)
    for L, g in enumerate(groups_list):
        todo = np.flatnonzero(src < 0)
        if len(todo) == 0: break
        order = np.lexsort((np.arange(n), g)); gs = g[order]
        starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]]); sizes = np.diff(np.r_[starts, n])
        gid_start = dict(zip(gs[starts], starts)); gid_size = dict(zip(gs[starts], sizes))
        pos = np.empty(n, dtype=np.int64); pos[order] = np.arange(n)
        st = np.array([gid_start[x] for x in g[todo]]); sz = np.array([gid_size[x] for x in g[todo]])
        ok = sz >= 2
        t = todo[ok]; st = st[ok]; sz = sz[ok]
        own = pos[t] - st
        r = rng.integers(0, sz - 1)               # pick among the other sz-1 members
        r = r + (r >= own)
        src[t] = order[st + r]; level[t] = L
    left = src < 0
    src[left] = np.arange(n)[left]              # no donor anywhere: keep own (counted and reported)
    return src, level
