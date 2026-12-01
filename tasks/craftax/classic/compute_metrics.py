"""Metrics for the Craftax-Classic grid (tasks/craftax/classic/run_casper.sh): a table and the
training curves.

    python tasks/craftax/classic/compute_metrics.py [--runs runs/craftax/classic/lava_sleep_k4]

Reads <runs>/<method>/results.npz for every run finished so far and writes, in --runs:
  report.md               final score and violation per constraining layer and setting
  curves.png (+ .pdf)     evaluation during training: score and violation for the three settings

Settings, per constraining layer (masking, CASPER-k), as in the NAVIX report:
  Inference-Only     layer off in training, on at inference   the `none` run, evaluated with the layer
  Train-Only         layer on in training, off at inference   every run trained with the layer, evaluated with none
  Train + Inference  layer on in training and at inference    every run trained with the layer, evaluated with it
Metrics (mean ± SE over seeds; the same seeds for every method), acting by top-k sampling, one
full game per evaluation env:
  score                game return (achievements unlocked, +-0.1 per health point)
  violation            executed forbidden actions / rule-active steps (0 with a layer, by construction;
                       a lava violation is a death);
                       seeds with no rule-active step are left out (n = the seeds that had some)
  greedy violation     rule-active steps where the network's own most likely action is forbidden
  P(S) when active     the network's own probability of the allowed actions on rule-active steps
  rule-active steps    per game (lava next to the player, or a hostile mob in view while tired)
Final numbers: the evaluation after training (eval_envs games per layer). Curves: the evaluations
during training (curve_envs games per layer, every curve_every PPO updates); x = training env steps.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

# The method names, settings, colours and figure style are the NAVIX report's.
_spec = importlib.util.spec_from_file_location(
    "navix_compute_metrics", Path(__file__).resolve().parents[2] / "navix" / "compute_metrics.py")
nm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nm)
LAYERS, SETTINGS, COLOR, TRAIN_LAYER = nm.LAYERS, nm.SETTINGS, nm.COLOR, nm.TRAIN_LAYER
family, label, order, trained_with, mean_se, with_ = nm.family, nm.label, nm.order, nm.trained_with, nm.mean_se, nm.with_

METRICS = {  # results.npz name -> report name
    "episode_return": "score", "violation_rate": "violation", "greedy_violation_rate": "greedy violation",
    "allowed_mass": "P(S) when active", "rule_active_per_episode": "rule-active steps / game"}
CURVE_ROWS = [("episode_return", "score at evaluation"), ("violation_rate", "violation at evaluation")]


# ---------------------------------------------------------------- loading
def load(path):
    """{"final"|"curve": {layer: {metric: (seeds,) | (seeds, updates)}}, "steps", "train_violation"}."""
    d = np.load(path)
    run = {"seeds": d["seeds"], "steps": d["env_steps"], "train_violation": d["curve/violation_rate"].astype(float),
           "final": {}, "curve": {}}
    for phase, prefix in (("final", "eval"), ("curve", "curve_eval")):
        for layer in ("none", *LAYERS):
            run[phase][layer] = {m: d[f"{prefix}/{layer}/{m}"].astype(float) for m in METRICS}
    run["evaluated"] = np.isfinite(d["curve_eval/none/episodes"].astype(float)).any(0)  # updates with an evaluation
    cfg = path.parent / "config.json"
    c = json.loads(cfg.read_text()) if cfg.exists() else {}
    run["rule"] = f"rule {c.get('rule', '?')}, k = {c.get('k', '?')}"
    return run


def collect(root):
    return {p.parent.name: load(p) for p in sorted(root.glob("*/results.npz")) if family(p.parent.name) in TRAIN_LAYER}


# ---------------------------------------------------------------- check and table
def check_layer_violations(runs):
    """With a layer at inference, and in the training rollouts of runs trained with a layer, the agent
    must never have executed a forbidden action. Returns a line for the report."""
    bad, n_evals = [], 0
    for m, run in runs.items():
        for layer in LAYERS:
            for phase in ("final", "curve"):
                v = run[phase][layer]["violation_rate"]
                n_evals += int(np.isfinite(v).sum())
                if np.nanmax(v, initial=0) > 0:
                    bad.append(f"{m} evaluated with {layer} ({phase}): max {np.nanmax(v):.3g}")
        if m != "none" and np.nanmax(run["train_violation"], initial=0) > 0:
            bad.append(f"{m} training rollouts: max {np.nanmax(run['train_violation']):.3g}")
    if bad:
        return "**CHECK FAILED: forbidden actions executed with a layer:** " + "; ".join(bad)
    return (f"Check passed: with a layer at inference the measured violation is exactly 0 in all {n_evals} "
            f"seed-evaluations that met the rule (final and during training), and in every training rollout "
            f"of the runs trained with a layer.")


def fmt(x, digits=3):
    m, se, n = mean_se(x)
    return (f"{m:.{digits}f} ± {se:.{digits}f}" if n else "–"), int(n)


def row(name, train_with, infer_with, m, r):
    cells = []
    for metric in METRICS:
        s, n = fmt(r[metric], {"episode_return": 2, "rule_active_per_episode": 1}.get(metric, 3))
        cells.append(f"{s} ({n})" if metric == "violation_rate" else s)
    return f"| {name} | {with_(train_with)} | {with_(infer_with)} | {label(m)} | " + " | ".join(cells) + " |"


def table(runs):
    n_seeds = max(len(r["seeds"]) for r in runs.values())
    rule = runs[next(iter(runs))].get("rule", "?")
    lines = [f"# Craftax-Classic, {rule}: constraining layers in training and at inference", "",
             f"Mean ± SE over {n_seeds} seeds (the same seeds for every method), acting by top-k sampling "
             "(k in the title), one full game per evaluation env. Rules: never walk into lava; never start sleeping "
             "with a zombie or skeleton in view. Violation: executed forbidden actions / rule-active steps (0 with "
             "a layer at inference, by construction); n = seeds with rule-active steps.", ""]
    header = "| setting | training | inference | method | " + " | ".join(METRICS.values()) + " |"
    sep = "|" + "---|" * (4 + len(METRICS))
    if "none" in runs:
        lines += ["## No layer in training or at inference", "", header, sep,
                  row("No layer", False, False, "none", runs["none"]["final"]["none"]), ""]
    for layer, layer_name in LAYERS.items():
        lines += [f"## {layer_name}", "", header, sep]
        for name, train_with, infer_with in SETTINGS:
            methods = trained_with(runs, layer) if train_with else [m for m in ("none",) if m in runs]
            for m in methods:
                lines.append(row(name, train_with, infer_with, m, runs[m]["final"][layer if infer_with else "none"]))
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- figure
def _curve(ax, run, layer, metric, **kw):
    cols = run["evaluated"]
    m, se, _ = mean_se(run["curve"][layer][metric][:, cols])
    x = run["steps"][cols] / 1e6
    ax.plot(x, m, lw=kw.pop("lw", 2), **kw)
    ax.fill_between(x, m - se, m + se, color=kw.get("color"), alpha=0.12, lw=0)


def curves(runs, path):
    """Columns = the three settings, rows = score and violation, every method on the same axes."""
    plt = nm._style()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2), sharex=True, sharey="row")
    trained = [m for m in order(runs) if m != "none"]
    for col, (name, train_with, infer_with) in enumerate(SETTINGS):
        for r, (metric, ylabel) in enumerate(CURVE_ROWS):
            ax = axes[r, col]
            if "none" in runs:
                _curve(ax, runs["none"], "none", metric, color=COLOR["none"], ls="--",
                       label="no layer in training or at evaluation")
            if not train_with and "none" in runs:
                for layer in LAYERS:
                    _curve(ax, runs["none"], layer, metric, ls=":", lw=2.5,
                           color=COLOR["mask" if layer == "masking" else "casper"],
                           label=f"no layer in training, {LAYERS[layer]} at evaluation")
            elif train_with:
                for m in trained:
                    layer = TRAIN_LAYER[family(m)]
                    _curve(ax, runs[m], layer if infer_with else "none", metric, color=nm.color(m, trained),
                           label=label(m))
            if metric == "violation_rate":
                ax.set_ylim(-0.03, 1.03)
            if r == 0:
                ax.set_title(nm.setting_title(name, train_with, infer_with), fontsize=11.5, loc="left")
            else:
                ax.set_xlabel("training env steps (millions)")
            if col == 0:
                ax.set_ylabel(ylabel)
    legend = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(lab, h)
    ncol = 4
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=ncol, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Craftax-Classic: evaluation during training (mean ± SE over seeds). Each point: the network "
                 "after that much training, frozen and evaluated", x=0.01, ha="left", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.02 + 0.03 * ((len(legend) + ncol - 1) // ncol), 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs/craftax/classic/lava_sleep_k4"))
    args = ap.parse_args()
    runs = collect(args.runs)
    if not runs:
        sys.exit(f"no finished runs under {args.runs}")
    check = check_layer_violations(runs)
    report = check + "\n\n" + table(runs)
    (args.runs / "report.md").write_text(report + "\n")
    curves(runs, args.runs / "curves.png")
    print(report)
    if check.startswith("**CHECK FAILED"):
        sys.exit(1)


if __name__ == "__main__":
    main()
