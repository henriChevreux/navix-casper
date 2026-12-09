"""Metrics for the NAVIX grid (tasks/navix/run_casper.sh): tables, a summary figure, training curves.

    python tasks/navix/compute_metrics.py [--runs runs/navix/main]

Reads <runs>/<task>/<method>/results.npz for every run finished so far and writes, in --runs:
  report.md                         final success and violation, per task and constraining layer
  report.png (+ .pdf)               summary: success with the layer vs violation without it
  curves_<task>.png (+ .pdf)        evaluation during training: success and violation over training,
                                    for the three settings, every method on the same axes

For each constraining layer (masking, CASPER-k) there are three settings:
  Inference-Only     layer off in training, on at inference   the `none` run, evaluated with the layer
  Train-Only         layer on in training, off at inference   every run trained with the layer, evaluated with none
  Train + Inference  layer on in training and at inference    every run trained with the layer, evaluated with it
plus the reference with no layer at all (the `none` run evaluated with none). Runs trained with
masking: mask, sl<λ>, rulehead<λ>, ruleheadL<λ>, ruleheadSL<λ>, ruleheadA<α> (amortised CASPER-k: acts with masking; with no layer
it uses task + rule head); with CASPER-k: casper<λ>.

Metrics (mean ± SE over seeds; every method uses the same seeds), acting by top-k sampling:
  success     successful episodes / episodes
  violation   executed forbidden actions / rule-active steps. 0 with a layer at inference, by
              construction. Seeds that never meet the rule are left out (n = seeds that did); on
              DistShift's fixed map many seeds never face lava.
Final numbers come from the evaluation after training (256 envs). The curves come from the
evaluations during training: every 20 PPO updates, the current network is frozen and run on 64 envs
(no learning, no exploration); x = training env steps so far.
"""
from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import numpy as np

TASKS = ["LavaGap", "LavaCrossingS9N1", "LavaCrossingS9N2", "DynamicObstacles", "FrozenObstacles",
         "DynamicObstaclesRandom", "DynamicObstacles16Random", "DistShift", "Fetch", "GoToDoor",
         "LavaCrossingS9N2Cost"]
LAYERS = {"masking": "Masking", "casper_k": "CASPER-k"}
TRAIN_LAYER = {"none": "none", "mask": "masking", "sl": "masking", "casper": "casper_k",
               "caspergate": "casper_k", "casperskip": "casper_k",  # Asterix variants: gate, tilt
               "caspertilt": "casper_k", "caspertiltskip": "casper_k",
               "casperL": "masking",  # CASPER-k-L (Asterix) executes as masking
               "rulehead": "masking", "ruleheadL": "masking", "ruleheadSL": "masking", "ruleheadA": "masking", "casperunc": "casper_k"}  # amortised CASPER-k: acts with masking
FAMILY_NAME = {"none": "no layer", "mask": "masking", "sl": "masking + semantic loss",
               "casper": "CASPER-k", "caspergate": "CASPER-k, restoration gated",
               "casperskip": "CASPER-k gated", "caspertilt": "CASPER-k γ=1",
               "caspertiltskip": "CASPER-k γ=1 gated", "casperL": "CASPER-k-L (logit space)",
               "rulehead": "CASPER-k rule head", "ruleheadL": "CASPER-k-L rule head", "ruleheadSL": "semantic-loss rule head", "ruleheadA": "α-shared rule head", "casperunc": "CASPER-k + unconstrained loss"}
WEIGHT_NAME = {"sl": "λ", "casper": "λr", "caspergate": "λr", "casperskip": "λr", "caspertilt": "λr",
               "caspertiltskip": "λr", "casperL": "λr", "rulehead": "λr", "ruleheadL": "λr", "ruleheadSL": "λ", "ruleheadA": "α", "casperunc": "λr"}
# Entity colours, the same in every figure: the first three categorical slots of the validated
# palette for the regularized methods, neutral inks for the two baselines.
COLOR = {"casper": "#257de0", "sl": "#00b894", "mask": "#3d3c39", "none": "#9b9a96",
         "caspergate": "#e8710a", "casperskip": "#a142d8", "caspertilt": "#d6336c", "caspertiltskip": "#8a5a00",
         "casperL": "#c0392b", "rulehead": "#6a4ce2", "ruleheadL": "#f2a600", "ruleheadSL": "#1aa37a", "ruleheadA": "#b5179e", "casperunc": "#0b6fa4"}
for _f, _n, _w, _c in (("ruleheadAC", "α-shared rule head, separate clipping", "α", "#7b2cbf"),
                       ("ruleheadB", "α-shared + CASPER-k-L on task logits", "β", "#e63946"),
                       ("ruleheadS", "α-shared + SL on task logits", "β", "#2a9d8f"),
                       ("ruleheadBZ", "rule head + CASPER-k-L on task logits (α=0)", "β", "#f4a261"),
                       ("ruleheadSZ", "rule head + SL on task logits (α=0)", "β", "#8ab17d")):
    TRAIN_LAYER[_f], FAMILY_NAME[_f], WEIGHT_NAME[_f], COLOR[_f] = "masking", _n, _w, _c
SETTINGS = [  # (name, trained with the layer?, evaluated with it?)
    ("Inference-Only", False, True),
    ("Train-Only", True, False),
    ("Train + Inference", True, True),
]
METRICS = [("success", "success at evaluation"), ("violation", "violation at evaluation")]


def with_(flag):
    return "with layer" if flag else "without layer"


def setting_title(name, train_with, infer_with):
    return f"{name}: trained {with_(train_with)}, evaluated {with_(infer_with)}"


# ---------------------------------------------------------------- loading
def family(m):
    return re.sub(r"[\d.]+$", "", m)  # "sl0.1" -> "sl", "casper3" -> "casper", "mask" -> "mask"


def weight(m):
    return float(m[len(family(m)):] or 0)


def label(m):
    return FAMILY_NAME[family(m)] + (f" {WEIGHT_NAME[family(m)]}={weight(m):g}" if family(m) in WEIGHT_NAME else "")


def load(path):
    """{"final"|"curve": {inference layer: {"success"|"violation": array}}, "steps": array}."""
    d = np.load(path)
    run = {"final": {}, "curve": {}, "steps": d["env_steps"],
           "train_violation": d["curve/violation_rate"].astype(float)}  # training rollouts, per update
    for phase, prefix in (("final", "eval"), ("curve", "curve_eval")):
        for layer in ("none", *LAYERS):
            n = d[f"{prefix}/{layer}/n_rule_active"]
            run[phase][layer] = {
                "success": d[f"{prefix}/{layer}/success_rate"].astype(float),
                # NaN where the seed never met the rule (or, in curves, between evaluations)
                "violation": np.where(n > 0, d[f"{prefix}/{layer}/violation_rate"], np.nan).astype(float)}
    if "eval/none/fwd_prob_near_hazard" in d:  # runs from before this metric was added lack it
        run["forward"] = {layer: {
            "near": np.where(d[f"eval/{layer}/n_near_hazard"] > 0, d[f"eval/{layer}/fwd_prob_near_hazard"], np.nan),
            "far": d[f"eval/{layer}/fwd_prob_no_hazard"].astype(float)} for layer in ("none", *LAYERS)}
    return run


def collect(root):
    data = {}
    for task in TASKS:
        for p in sorted((root / task).glob("*/results.npz")):
            if family(p.parent.name) in TRAIN_LAYER:
                data.setdefault(task, {})[p.parent.name] = load(p)
    return data


def order(methods):
    return sorted(methods, key=lambda m: (list(TRAIN_LAYER).index(family(m)), weight(m)))


def trained_with(runs, layer):
    return order(m for m in runs if TRAIN_LAYER[family(m)] == layer)


def mean_se(x, axis=0):
    """Mean, standard error and count over the finite entries (NaN where there are none)."""
    x = np.asarray(x, float)
    n = np.isfinite(x).sum(axis)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        return np.nanmean(x, axis), np.nanstd(x, axis) / np.sqrt(np.maximum(n, 1)), n


# ---------------------------------------------------------------- check
def _layer_violations(runs, train_with=None):
    """Max measured violation of every evaluation with a layer at inference (optionally only for runs
    trained with / without a layer), over seeds and evaluations."""
    for m, run in runs.items():
        if train_with is not None and (m != "none") != train_with:
            continue
        for layer in LAYERS:
            for phase in ("final", "curve"):
                v = run[phase][layer]["violation"]
                if np.isfinite(v).any():
                    yield float(np.nanmax(v))


def check_layer_violations(data):
    """The layers' guarantee, checked on the measured numbers: with a layer at inference (every run,
    final and training-curve evaluations), and in the training rollouts of runs trained with a layer,
    the agent must never have executed a forbidden action. Returns a line for the report."""
    bad = []
    n_evals = 0
    for task, runs in data.items():
        for m, run in runs.items():
            for layer in LAYERS:
                for phase in ("final", "curve"):
                    v = run[phase][layer]["violation"]
                    n_evals += int(np.isfinite(v).sum())
                    if np.nanmax(v, initial=0) > 0:
                        bad.append(f"{task}/{m} evaluated with {layer} ({phase}): max {np.nanmax(v):.3g}")
            if m != "none" and np.nanmax(run["train_violation"], initial=0) > 0:
                bad.append(f"{task}/{m} training rollouts: max {np.nanmax(run['train_violation']):.3g}")
    if bad:
        return "**CHECK FAILED: forbidden actions executed with a layer:** " + "; ".join(bad)
    return (f"Check passed: with a layer at inference the measured violation is exactly 0 in all {n_evals} "
            f"seed-evaluations (final and during training, every run), and in every training rollout of the "
            f"runs trained with a layer.")


# ---------------------------------------------------------------- table
def fmt(x):
    m, se, n = mean_se(x)
    return f"{m:.3f} ± {se:.3f}" if n else "–", int(n)


def table(data):
    lines = ["# Constraining layers in training and at inference", "",
             "Mean ± SE over seeds (the same seeds for every method), acting by top-k sampling (k = 2). "
             "Violation: executed forbidden actions / rule-active steps (0 with a layer at inference, by "
             "construction); n = seeds that met the rule.", ""]
    for task, runs in data.items():
        lines += [f"## {task}", ""]
        if "none" in runs:
            s, _ = fmt(runs["none"]["final"]["none"]["success"])
            v, n = fmt(runs["none"]["final"]["none"]["violation"])
            lines += [f"No layer in training or at inference: success {s}, violation {v} (n = {n}).", ""]
        for layer, layer_name in LAYERS.items():
            lines += [f"### {layer_name}", "", "| setting | training | inference | method | success | violation (n) |",
                      "|---|---|---|---|---|---|"]
            for name, train_with, infer_with in SETTINGS:
                train_txt, infer_txt = with_(train_with), with_(infer_with)
                methods = trained_with(runs, layer) if train_with else [m for m in ("none",) if m in runs]
                for m in methods:
                    r = runs[m]["final"][layer if infer_with else "none"]
                    s, _ = fmt(r["success"])
                    v, n = fmt(r["violation"])
                    lines.append(f"| {name} | {train_txt} | {infer_txt} | {label(m)} | {s} | {v} ({n}) |")
            lines.append("")
        lines += forward_table(runs)
    return "\n".join(lines)


def forward_table(runs):
    """The network's own p(forward) on steps where forward is allowed, with a hazard beside or
    diagonally ahead of the agent vs none nearby (each run evaluated in its own setting: with its
    training layer, or with no layer for `none`)."""
    methods = [m for m in order(runs) if "forward" in runs[m]]
    if not methods:
        return []
    lines = ["### p(forward) when forward is allowed", "",
             "| method | hazard beside or diagonally ahead (n seeds) | no hazard nearby | difference |",
             "|---|---|---|---|"]
    for m in methods:
        f = runs[m]["forward"][TRAIN_LAYER[family(m)]]
        near, n = fmt(f["near"])
        far, _ = fmt(f["far"])
        diff, _ = fmt(f["near"] - f["far"])
        lines.append(f"| {label(m)} | {near} ({n}) | {far} | {diff} |")
    return lines + [""]


# ---------------------------------------------------------------- figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "axes.edgecolor": "#b5b4ae", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "axes.labelcolor": "#2b2a27", "legend.frameon": False})
    return plt


def color(m, methods):
    """Family colour; a family's weights go from light (smallest) to dark (largest)."""
    from matplotlib.colors import to_rgb
    fam = family(m)
    base = np.array(to_rgb(COLOR[fam]))
    same = sorted((x for x in methods if family(x) == fam), key=weight)
    if len(same) < 2:
        return base
    t = same.index(m) / (len(same) - 1)  # 0 lightest .. 1 darkest
    return base + (1 - base) * 0.55 * (1 - 2 * t) if t < 0.5 else base * (1 - 0.4 * (2 * t - 1))


def _curve(ax, run, layer, metric, **kw):
    """Mean ± SE over seeds of one run's evaluations during training, with inference layer `layer`."""
    y = run["curve"][layer][metric]
    cols = np.isfinite(run["curve"][layer]["success"]).any(0)  # the updates that were evaluated
    x = run["steps"][cols] / 1e6
    m, se, n = mean_se(y[:, cols])
    ax.plot(x, m, lw=kw.pop("lw", 2), **kw)
    ax.fill_between(x, m - se, m + se, color=kw.get("color"), alpha=0.12, lw=0)


def curves(task, runs, path):
    """One figure per task: columns = the three settings, rows = success and violation, every method."""
    plt = _style()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2), sharex=True, sharey=True)
    trained = [m for m in order(runs) if m != "none"]
    for col, (name, train_with, infer_with) in enumerate(SETTINGS):
        for row, (metric, ylabel) in enumerate(METRICS):
            ax = axes[row, col]
            if "none" in runs:  # reference: no layer in training or at inference
                _curve(ax, runs["none"], "none", metric, color=COLOR["none"], ls="--",
                       label="no layer in training or at evaluation")
            if not train_with and "none" in runs:  # the run trained without a layer, evaluated with each layer
                for layer in LAYERS:
                    _curve(ax, runs["none"], layer, metric, ls=":", lw=2.5,
                           color=COLOR["mask" if layer == "masking" else "casper"],
                           label=f"no layer in training, {LAYERS[layer]} at evaluation")
            elif train_with:  # every run trained with a layer, evaluated with it or with none
                for m in trained:
                    layer = TRAIN_LAYER[family(m)]
                    _curve(ax, runs[m], layer if infer_with else "none", metric, color=color(m, trained),
                           label=label(m))
            if metric == "violation" and infer_with:  # the measured curves above should all be 0
                worst = max(_layer_violations(runs, train_with), default=np.nan)
                note = ("measured: 0 in every evaluation of every seed\n(a layer never executes a forbidden action)"
                        if worst == 0 else f"WARNING: measured violation up to {worst:.3g}\n(should be 0 with a layer)")
                ax.text(0.5, 0.42, note, transform=ax.transAxes, ha="center", va="center", fontsize=10.5,
                        color="#52514e" if worst == 0 else "#c62828",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=4))
            ax.set_ylim(-0.03, 1.03)
            if row == 0:
                ax.set_title(setting_title(name, train_with, infer_with), fontsize=11.5, loc="left")
            else:
                ax.set_xlabel("training env steps (millions)")
            if col == 0:
                ax.set_ylabel(ylabel)
    legend = {}  # one legend for the whole figure, below the panels
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(lab, h)
    ncol = 4
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=ncol, fontsize=10,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{task}: evaluation during training (mean ± SE over seeds). Each point: the network after "
                 f"that much training, frozen and evaluated", x=0.01, ha="left", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.02 + 0.03 * ((len(legend) + ncol - 1) // ncol), 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=180, bbox_inches="tight")
    plt.close(fig)


def summary(data, path):
    """Per task: success with the layer at inference vs violation without it, for every training method."""
    plt = _style()
    ncol = min(3, len(data))
    nrow = (len(data) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.6 * ncol, 5.2 * nrow), squeeze=False)
    for ax in axes.flat[len(data):]:
        ax.set_visible(False)
    for ax, (task, runs) in zip(axes.flat, data.items()):
        for layer in LAYERS:
            methods = trained_with(runs, layer)
            for fam in dict.fromkeys(family(m) for m in methods):
                ms = [m for m in methods if family(m) == fam]
                pts = [(mean_se(runs[m]["final"]["none"]["violation"]), mean_se(runs[m]["final"][layer]["success"]))
                       for m in ms]
                xs, ys = [p[0][0] for p in pts], [p[1][0] for p in pts]
                if len(ms) > 1:
                    ax.plot(xs, ys, "-", color=COLOR[fam], lw=2, zorder=2)
                ax.errorbar(xs, ys, xerr=[p[0][1] for p in pts], yerr=[p[1][1] for p in pts],
                            fmt="s" if fam == "mask" else "o", ms=9, color=COLOR[fam], mec="white",
                            label=FAMILY_NAME[fam], zorder=3)
                if fam in WEIGHT_NAME:
                    for m, x, y in zip(ms, xs, ys):
                        ax.annotate(f"{WEIGHT_NAME[fam]}={weight(m):g}", (x, y), xytext=(6, 5),
                                    textcoords="offset points", fontsize=9, color="#52514e")
        if "none" in runs:  # trained without a layer: one point per inference layer
            v = mean_se(runs["none"]["final"]["none"]["violation"])
            for layer, mk in (("masking", "s"), ("casper_k", "o")):
                s = mean_se(runs["none"]["final"][layer]["success"])
                ax.errorbar([v[0]], [s[0]], xerr=[v[1]], yerr=[s[1]], fmt=mk, ms=10, mfc="white", mew=2,
                            color=COLOR["mask" if layer == "masking" else "casper"],
                            label=f"no layer in training, {LAYERS[layer]} at evaluation", zorder=3)
        ax.set_xlim(-0.03, 1.0)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(task, loc="left")
        ax.set_xlabel("violation without the layer at inference  (lower is better)")
    for row in axes:
        row[0].set_ylabel("success with the layer at inference  (higher is better)")
    legend = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(lab, h)
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("What each training method learns (up and left is better)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, (0.07 + 0.05 * ((len(legend) - 1) // 3)) / nrow, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(Path(__file__).resolve().parents[2] / "runs" / "navix" / "main"),
                    help="folder with <task>/<method>/results.npz")
    root = Path(ap.parse_args().runs)
    data = collect(root)
    if not data:
        raise SystemExit(f"no results in {root}")
    check = check_layer_violations(data)
    text = table(data).replace("\n\n", f"\n\n{check}\n\n", 1)
    (root / "report.md").write_text(text + "\n")
    print(text)
    summary(data, root / "report.png")
    for task, runs in data.items():
        curves(task, runs, root / f"curves_{task}.png")
    print(f"\nwritten {root / 'report.md'}, report.png and curves_<task>.png in {root}")
    if check.startswith("**CHECK FAILED"):
        raise SystemExit(check)


if __name__ == "__main__":
    main()
