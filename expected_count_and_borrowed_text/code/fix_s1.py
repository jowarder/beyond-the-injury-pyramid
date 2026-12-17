import json, numpy as np, s1
S = json.load(open("s1_results.json")); S = S.get("results", S)
todo = {"Pseudocount 0.25": ["later_year2022"], "Pseudocount 1.0": ["later_year2022"], "Negative binomial (NB2), pc 1.0": ["later_year2022"],
        "Exposure: log hours + log employees (linear)": ["later"], "Exposure: splines in log hours and log employees + interaction": ["later"],
        "Poisson, baseline exposure, pc 0.5 (paper)": ["later"]}  # last one = check that pinv SEs reproduce
P = s1.load(); train = P[P.period=="train"].reset_index(drop=True); later = P[P.period=="holdout"].reset_index(drop=True)
disc = train[~train.conf].reset_index(drop=True)
spec = {n: (f, fam, pc) for n, f, fam, pc in s1.SPECS}; models = {}
for n, keys in todo.items():
    f, fam, pc = spec[n]
    if (f, fam) not in models: models[(f, fam)] = s1.fit_expected(disc, f, fam)[0]
    m = models[(f, fam)]
    Ed = s1.predict(m, disc, f); rd = np.log((Ed+pc)/(disc["minor"]+pc)); mu, sd = float(rd.mean()), float(rd.std()); cuts = np.quantile(rd,[.2,.4,.6,.8])
    for k in keys:
        E = s1.predict(m, later, f, carry_year=2022 if k == "later_year2022" else None)
        new, _ = s1.evaluate(later, E, pc, mu, sd, cuts)
        print(n, k, "old", S[n][k]["H1"], "new", new["H1"], new["quintiles"], new["quintile_ci"], flush=True)
        S[n][k] = new
json.dump({"results": S}, open("s1_results.json","w"), indent=1)
