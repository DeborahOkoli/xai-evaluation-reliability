"""Revised analysis of the RQ5 experiment.

Changes from analyze_exp.py (v1):
1. Undefined faithfulness correlations (stored as exactly 0.0 when either
   vector had zero variance) are set to NaN and excluded, and counted.
2. Leave-one-run-out reference: when a run (seed) is evaluated, the
   reference winner is computed from the other nine runs only.
3. Bootstrap CIs avoid selection bias: the pair of methods compared is
   chosen from the other nine runs; the CI is computed on the held-out run.
4. "Seed" is described as a full run (split + model training + explainer
   randomness + instance draw), i.e. combined run-to-run variation.
"""
import glob, json, sys
import numpy as np, pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
METHODS = ["KernelSHAP", "LIME", "Occlusion", "Random"]
BASELINES = ["zero", "mean", "sample"]
METRICS = ["Deletion", "FaithCorr"]
NGRID = [10, 25, 50, 100, 150]
B = 300
NBOOT = 2000
rng = np.random.default_rng(2026)
RUNS = list(range(1, 11))

data, acc = {}, {}
n_undefined = {}
for f in sorted(glob.glob(f"{R}/scores_*.npz")):
    z = np.load(f)
    ds, mdl, s = f.split("/")[-1][7:-4].rsplit("_", 2)
    S = z["S"].astype(float).copy()
    und = S[:, :, :, 1] == 0.0                     # undefined Pearson correlations
    S[:, :, :, 1][und] = np.nan
    data[(ds, mdl, int(s))] = S
    acc[(ds, mdl, int(s))] = float(z["acc"])
    for b, bl in enumerate(BASELINES):
        n_undefined[(ds, mdl, bl)] = n_undefined.get((ds, mdl, bl), 0) + int(und[:, :, b].sum())

dsm = sorted({(k[0], k[1]) for k in data if all((k[0], k[1], r) in data for r in RUNS)})
out = {"version": 2, "acc": {f"{a}/{b}": round(float(np.mean([acc[(a, b, r)] for r in RUNS])), 3) for a, b in dsm}}
out["undefined_faithcorr"] = {f"{a}/{b}/{bl}": v for (a, b, bl), v in n_undefined.items() if v}

def run_means(ds, mdl, bi, mi):
    """runs x methods matrix of full-pool mean scores (NaN-aware)."""
    return np.array([[np.nanmean(data[(ds, mdl, r)][m, :, bi, mi]) if np.isfinite(data[(ds, mdl, r)][m, :, bi, mi]).any() else np.nan
                      for m in range(4)] for r in RUNS])

rows, stab, seedchg, boot = [], [], [], []
invalid_cells, uninformative_runs = [], {}
for ds, mdl in dsm:
    for mi, met in enumerate(METRICS):
        for bi, bl in enumerate(BASELINES):
            M = run_means(ds, mdl, bi, mi)
            for ri, r in enumerate(RUNS):
                for m in range(4):
                    rows.append(dict(ds=ds, mdl=mdl, metric=met, baseline=bl, run=r, method=METHODS[m], score=M[ri, m]))
            cell = f"{ds}/{mdl}/{met}/{bl}"
            # runs in which the metric cannot separate any method (incl. Random) or is undefined
            un = [r for ri, r in enumerate(RUNS) if (not np.isfinite(M[ri]).all()) or (np.nanmax(M[ri]) - np.nanmin(M[ri]) < 1e-6)]
            if un: uninformative_runs[cell] = len(un)
            if len(un) == len(RUNS):
                invalid_cells.append(cell); continue
            ok = [ri for ri, r in enumerate(RUNS) if r not in un]
            for ri in ok:
                others = [j for j in ok if j != ri]
                ref = np.nanmean(M[others, :3], axis=0)           # leave-one-run-out reference
                order = np.argsort(-ref); ref_top, ref_2nd = int(order[0]), int(order[1])
                seedchg.append(dict(cell=cell, run=RUNS[ri], differs=int(np.nanargmax(M[ri, :3]) != ref_top)))
                S = data[(ds, mdl, RUNS[ri])][:3, :, bi, mi]
                valid = np.isfinite(S).all(0); S = S[:, valid]; npool = S.shape[1]
                for n in NGRID:
                    if n > npool: continue
                    agree = []
                    for _ in range(B):
                        idx = rng.choice(npool, size=n, replace=False)
                        agree.append(int(np.argmax(S[:, idx].mean(1)) == ref_top))
                    stab.append(dict(cell=cell, ds=ds, mdl=mdl, metric=met, baseline=bl, run=RUNS[ri], n=n, top1=float(np.mean(agree))))
                    if n in (25, 50, 150):
                        idx = rng.choice(npool, size=n, replace=False)
                        d = S[ref_top, idx] - S[ref_2nd, idx]          # pair fixed by the other runs
                        bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(NBOOT)])
                        lo, hi = np.percentile(bs, [2.5, 97.5])
                        boot.append(dict(cell=cell, run=RUNS[ri], n=n, excludes_zero=int(lo > 0 or hi < 0), favours_ref=int(lo > 0)))

df = pd.DataFrame(rows); st = pd.DataFrame(stab); sc = pd.DataFrame(seedchg); bt = pd.DataFrame(boot)
df.to_csv(f"{OUT}/full_pool_scores_v2.csv", index=False)
cellstab = st.groupby(["cell", "metric", "ds", "n"]).top1.mean().reset_index()
cellstab.to_csv(f"{OUT}/stability_v2.csv", index=False)

out["n_cells_total"] = len(dsm) * 6
out["invalid_cells"] = invalid_cells
out["uninformative_runs"] = uninformative_runs
out["n_cells_valid"] = int(cellstab.cell.nunique())
out["mean_top1_by_n"] = {str(n): round(float(cellstab[cellstab.n == n].top1.mean()), 3) for n in NGRID}
out["curves"] = {met: [(n, round(float(cellstab[(cellstab.metric == met) & (cellstab.n == n)].top1.mean()), 3)) for n in NGRID] for met in METRICS}
mn = []
for cell, g in cellstab.groupby("cell"):
    g = g.sort_values("n"); okn = g[g.top1 >= 0.9]
    mn.append(dict(cell=cell, min_n=int(okn.n.min()) if len(okn) else None,
                   t25=float(g[g.n == 25].top1.iloc[0]), t150=float(g[g.n == 150].top1.iloc[0])))
mn = pd.DataFrame(mn); mn.to_csv(f"{OUT}/min_n_v2.csv", index=False)
out["min_n"] = {k: int((mn.min_n == int(k)).sum()) for k in ["10", "25", "50", "100", "150"]}
out["min_n"]["never"] = int(mn.min_n.isna().sum())
out["n_lt90_at_25"] = int((mn.t25 < 0.9).sum()); out["n_lt90_at_150"] = int((mn.t150 < 0.9).sum())
out["seed_winner_differs"] = [int(sc.differs.sum()), int(len(sc))]
out["cells_where_some_run_changes_winner"] = [int(sc.groupby("cell").differs.max().sum()), int(sc.cell.nunique())]
out["ci_excludes_zero_heldout"] = {str(n): [int(bt[bt.n == n].excludes_zero.sum()), int((bt.n == n).sum())] for n in (25, 50, 150)}
out["ci_favours_ref_heldout"] = {str(n): [int(bt[bt.n == n].favours_ref.sum()), int((bt.n == n).sum())] for n in (25, 50, 150)}

# reference winners (all runs; used only for baseline/metric comparisons, which do not test a single run)
valid_df = df[~df.apply(lambda r: f"{r.ds}/{r.mdl}/{r.metric}/{r.baseline}" in invalid_cells, axis=1)]
ref = valid_df[valid_df.method != "Random"].groupby(["ds", "mdl", "metric", "baseline", "method"]).score.mean().reset_index()
win = ref.loc[ref.groupby(["ds", "mdl", "metric", "baseline"]).score.idxmax()]
tab = win.pivot_table(index=["ds", "mdl", "metric"], columns="baseline", values="method", aggfunc="first")
out["winner_table"] = {"/".join(k): {b: (tab.loc[k, b] if b in tab.columns and pd.notna(tab.loc[k, b]) else "invalid") for b in BASELINES} for k in tab.index}
for k in [f"{a}/{b}/{m}" for a, b in dsm for m in METRICS]:
    out["winner_table"].setdefault(k, {b: "invalid" for b in BASELINES})
chg = [len({v for v in d.values() if v != "invalid"}) > 1 for d in out["winner_table"].values()]
out["winner_changes_with_baseline"] = [int(sum(chg)), len(chg)]
w2 = win.pivot_table(index=["ds", "mdl", "baseline"], columns="metric", values="method", aggfunc="first").dropna()
out["metric_disagree"] = [int((w2.Deletion != w2.FaithCorr).sum()), int(len(w2))]

# variance decomposition over runs x baselines x methods (real methods; valid cells only)
dec = []
for (ds, mdl, met), g in valid_df[valid_df.method != "Random"].groupby(["ds", "mdl", "metric"]):
    g = g.dropna(subset=["score"])
    if g.baseline.nunique() < 3: continue
    gm = g.score.mean(); sst = ((g.score - gm) ** 2).sum()
    ss = lambda cols: ((g.groupby(cols).score.transform("mean") - gm) ** 2).sum()
    s_m, s_b, s_r = ss(["method"]), ss(["baseline"]), ss(["run"])
    s_mb = ss(["method", "baseline"]) - s_m - s_b; s_mr = ss(["method", "run"]) - s_m - s_r
    dec.append(dict(ds=ds, mdl=mdl, metric=met, method=s_m / sst, baseline=s_b / sst, run=s_r / sst,
                    method_x_baseline=s_mb / sst, method_x_run=s_mr / sst, other=1 - (s_m + s_b + s_r + s_mb + s_mr) / sst))
dd = pd.DataFrame(dec); dd.to_csv(f"{OUT}/variance_decomposition_v2.csv", index=False)
out["n_decomposition_combos"] = len(dd)
out["variance_share_mean"] = {c: round(float(dd[c].mean()), 3) for c in ["method", "baseline", "run", "method_x_baseline", "method_x_run", "other"]}

json.dump(out, open(f"{OUT}/exp_results_v2.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != "winner_table"}, indent=1, default=str))
for k, v in out["winner_table"].items(): print(k, v)
