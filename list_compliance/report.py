"""Tables and a figure from the list-compliance runs:  python list_compliance/report.py [--runs runs/lists]

Writes <runs>/report.md and <runs>/lm_<grid>.png. Rows are families (sl, slt, slk: semantic-loss family; casperL, hinge, casper).
  slate_*  each family at the weight with the best mean validation clean NDCG; test users reported. "vs best SL" = paired by seed
           against the best of sl / slt / slk, also chosen on validation. p = exact two-sided sign-flip test over seeds.
  lm_*     (lm_*_k5 / _k20 borrow the sl and slt runs of the k40 grid with the same model and rule: SL's training does not
           depend on k, and every run records lists of every length) no single weight is "best", so methods are compared at matched strictness: on each seed (= ban set) the curve
           (list violation -> KL) of every family is interpolated (log-log) at 3%, 1% and 0.3% of top-k lists containing a banned token.
           KL ratio = family / casperL (geometric mean over the seeds where both reach the target); p over those seeds.
A weight at the edge of its grid is marked *: the optimum may lie outside, so add weights (METHODS=...) before reading that row.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

FAM = ("casperL", "hinge", "casper", "sl", "slt", "slk", "none")
SLF = ("sl", "slt", "slk")


def split(m):
    if m == "none":
        return "none", 0.0
    f = next(f for f in sorted(FAM, key=len, reverse=True) if m.startswith(f))
    return f, float(m[len(f):])


def signflip(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0 or np.all(d == 0):
        return float("nan")
    s = np.array(list(itertools.product((1, -1), repeat=n))) if n <= 16 else np.random.default_rng(0).choice((1, -1), (20000, n))
    return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def load(grid: Path):
    rows = []
    for d in sorted(grid.iterdir()):
        if not d.is_dir() or d.name == "launch":
            continue
        f, lam = split(d.name)
        for s in sorted(d.glob("seed*.json")):
            r = json.loads(s.read_text())
            seed = int(re.findall(r"\d+", s.stem)[0])
            if "test" in r:
                rows += [dict(fam=f, lam=lam, seed=seed, part=p, **r[p]) for p in ("val", "test")]
            else:
                rows.append(dict(fam=f, lam=lam, seed=seed, part="test", **r["after"]))
    return pd.DataFrame(rows)


def slate(R, k):
    V, T = R[R.part == "val"], R[R.part == "test"].set_index(["fam", "lam", "seed"])
    pick, out = {}, []
    for f, g in V.groupby("fam"):
        a = g.groupby("lam").clean_ndcg.mean()
        pick[f] = (a.idxmax(), len(a) > 1 and a.idxmax() in (a.index.min(), a.index.max()))
    sl = [f for f in SLF if f in pick]
    best = max(sl, key=lambda f: V[(V.fam == f) & (V.lam == pick[f][0])].clean_ndcg.mean()) if sl else None
    ref = T.loc[(best, pick[best][0])] if best else None
    for f in FAM:
        if f not in pick:
            continue
        x = T.loc[(f, pick[f][0])]
        d = (x.clean_ndcg - ref.clean_ndcg).dropna() if ref is not None else pd.Series(dtype=float)
        out.append(dict(family=f, weight=f"{pick[f][0]:g}" + ("*" if pick[f][1] else ""), seeds=len(x), clean_ndcg=f"{x.clean_ndcg.mean():.4f} ± {x.clean_ndcg.sem():.4f}",
                        dirty=f"{x.dirty.mean():.4f}", ndcg_filter=f"{x.ndcg_filter.mean():.4f}",
                        vs_best_SL="" if f == best or ref is None else f"{d.mean():+.4f} (p {signflip(d):.3f}, {int((d > 0).sum())}/{len(d)})"))
    return pd.DataFrame(out), best


def at(g, metric, y, target):
    """Interpolate y (log) at metric = target (log) along the weight curve of one seed; NaN when the target is never reached."""
    g = g.sort_values("lam")
    v, w, c = np.log(g[metric].values + 1e-5), np.log(np.maximum(g[y].values, 1e-12)), np.log(target)
    if v.min() > c:
        return np.nan
    i = int(np.argmax(v <= c))
    if i == 0:
        return float(np.exp(w[0]))
    t = (v[i - 1] - c) / (v[i - 1] - v[i])
    return float(np.exp(w[i - 1] + t * (w[i] - w[i - 1])))


def lm(R, k, png):
    metric = f"list{k}"
    R = R[R.fam != "none"]
    tabs = []
    for tg in (0.03, 0.01, 0.003):
        X = pd.DataFrame({f: {s: at(g, metric, "kl", tg) for s, g in h.groupby("seed")} for f, h in R.groupby("fam")})
        N = pd.DataFrame({f: {s: at(g, metric, "nll", tg) for s, g in h.groupby("seed")} for f, h in R.groupby("fam")})
        G = pd.DataFrame({f: {s: at(g, metric, "gen_dirty", tg) for s, g in h.groupby("seed")} for f, h in R.groupby("fam")}) if "gen_dirty" in R else None
        for f in [x for x in FAM if x in X]:
            d = np.log(X[f] / X["casperL"]).dropna() if "casperL" in X else pd.Series(dtype=float)
            tabs.append(dict(target=f"{tg:.1%}", family=f, reached=f"{X[f].notna().sum()}/{len(X)}", kl=f"{np.exp(np.log(X[f]).mean()):.4f}",
                             nll=f"{N[f].mean():.3f}", gen_dirty="" if G is None else f"{G[f].mean():.3f}",
                             kl_ratio_vs_casperL="" if f == "casperL" else f"{np.exp(d.mean()):.2f} (p {signflip(d):.3f}, {int((d > 0).sum())}/{len(d)})"))
    raw = R.groupby(["fam", "lam"])[[metric, "kl", "nll"] + (["gen_dirty"] if "gen_dirty" in R else [])].mean().round(4).reset_index()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
        sty = dict(casperL=("#0B62A4", "o", "-"), hinge=("#5AA0D8", "x", ":"), sl=("#B4530A", "s", "-"), slt=("#8C6BB1", "D", ":"), slk=("#6B6B6B", "^", "--"), casper=("#2CA02C", "v", ":"))
        for f, h in R.groupby("fam"):
            g = h.groupby("lam")[[metric, "kl"]].agg(lambda x: np.exp(np.log(x + 1e-6).mean()))
            c, m, ls = sty.get(f, ("k", ".", "-"))
            ax.plot(100 * g[metric], g.kl, color=c, marker=m, ls=ls, label=f)
        ax.set(xscale="log", yscale="log", xlabel=f"top-{k} lists containing a banned token (%)", ylabel="KL to the pretrained model (allowed tokens)")
        ax.invert_xaxis()
        ax.legend()
        fig.savefig(png, dpi=200)
    except Exception as e:  # noqa: BLE001
        print("figure skipped:", e)
    return pd.DataFrame(tabs), raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/lists")
    a = p.parse_args()
    root, md = Path(a.runs), ["# Top-k list compliance: results\n", __doc__.split("\n\n", 1)[1]]
    by_k = []
    for grid in sorted(x for x in root.iterdir() if x.is_dir() and x.name != "data" and x.name != "launch"):
        R = load(grid)
        if R.empty:
            continue
        cfg = json.loads(next(grid.glob("*/config.json")).read_text())
        k40 = root / re.sub(r"_k\d+$", "_k40", grid.name)
        if cfg["experiment"] == "lm" and k40 != grid and k40.exists():
            B = load(k40)
            B = B[B.fam.isin(["sl", "slt"]) & B.seed.isin(R.seed.unique()) & ~B.fam.isin(R.fam.unique())]
            R = pd.concat([R, B], ignore_index=True)
        md.append(f"\n## {grid.name}  (k = {cfg['k']}, {R.seed.nunique()} seeds, {R.fam.nunique()} families, {len(R.groupby(['fam', 'lam']))} runs)\n")
        if cfg["experiment"] == "slate":
            t, best = slate(R, cfg["k"])
            md += [f"best SL-family baseline on validation: **{best}**\n", t.to_markdown(index=False)]
        else:
            t, raw = lm(R, cfg["k"], root / f"{grid.name}.png")
            md += [f"figure: {grid.name}.png\n", t.to_markdown(index=False), "\nall runs (means over seeds):\n", raw.to_markdown(index=False)]
            if re.fullmatch(r"lm_groups_.*_k\d+", grid.name):
                x = t[(t.target == "1.0%") & (t.family == "sl")]
                if len(x):
                    by_k.append(dict(grid=grid.name, k=cfg["k"], sl_kl_over_casperL_at_1pct=x.kl_ratio_vs_casperL.iloc[0]))
    if by_k:
        md += ["\n## Does the gap grow with k? (same rule and model, SL runs shared)\n", pd.DataFrame(by_k).sort_values(["grid"]).to_markdown(index=False)]
    (root / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
