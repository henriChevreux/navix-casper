"""Report of --grad-probe runs (models/rule_grads.py): does the rule gradient help or hurt the task, on the trunk?

  python3 tools/grad_probe_report.py runs/probe [runs/probe2 ...] [--out report.md]

Walks the directories for results.npz files that hold curve/grad_cos_trunk and prints, per run directory:
  cos          mean over seeds and updates of the per-update cosine between the task gradient and the rule gradient on the
               actor trunk, with its standard error over seeds; the mean for the first / middle / last third of training
  pooled       the same cosine with the dots and squared norms summed over updates (weights large gradients more)
  %pos         share of updates whose dot product is positive = the rule step also lowers the task loss (positive
               interference); share of seeds whose mean dot is positive
  |gR|/|gT|    rule-to-task gradient norm ratio over all parameters (the scale-mismatch hypothesis: >> 1 means the rule
               gradient dominates the update direction and, through joint clipping, the step size)
  clip         mean joint-clipping factor min(1, max_grad_norm/|g|) and the share of updates that are clipped (< 1): the
               clipping hypothesis (clip < 1 means the rule gradient shrinks PPO's step)
Probe with --rule-alpha 1 (the cosine is independent of alpha; with alpha < 1 the norms ratio scales with it).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _se(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")


def summarize(path):
    d = np.load(path)
    c = {k.split("/", 1)[1]: d[k].astype(float) for k in d.files if k.startswith("curve/")}
    cos, dot = c["grad_cos_trunk"], c["grad_dot_trunk"]  # (seeds, updates)
    n = cos.shape[1]
    thirds = [slice(0, n // 3), slice(n // 3, 2 * n // 3), slice(2 * n // 3, n)]
    pooled = dot.sum(1) / np.sqrt(c["grad_norm2_task_trunk"].sum(1) * c["grad_norm2_rule_trunk"].sum(1) + 1e-30)
    ratio = c["grad_norm_rule"] / (c["grad_norm_task"] + 1e-12)
    clip = c["joint_clip_scale"]
    return dict(n_seeds=cos.shape[0], n_updates=n, cos=cos.mean(1).mean(), cos_se=_se(cos.mean(1)),
                cos_thirds=[cos[:, s].mean() for s in thirds], pooled=pooled.mean(), pooled_se=_se(pooled),
                pos_updates=(dot > 0).mean(), pos_seeds=(dot.mean(1) > 0).mean(), ratio=np.median(ratio),
                ratio_late=np.median(ratio[:, thirds[2]]), clip=clip.mean(), clipped=(clip < 0.999).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for root in a.dirs:
        for f in sorted(Path(root).rglob("results.npz")):
            if "curve/grad_cos_trunk" not in np.load(f).files:
                continue
            rows.append((str(f.parent.relative_to(root)), summarize(f)))
    out = ["| run | seeds | cos (mean ± se) | first / mid / last third | pooled cos | % updates dot>0 | % seeds dot>0 | "
           "median ratio gR/gT (late) | clip factor (% clipped) |", "|" + "---|" * 9]
    for name, s in rows:
        t = " / ".join(f"{x:+.3f}" for x in s["cos_thirds"])
        out.append(f"| {name} | {s['n_seeds']} | {s['cos']:+.3f} ± {s['cos_se']:.3f} | {t} | {s['pooled']:+.3f} ± {s['pooled_se']:.3f} "
                   f"| {100 * s['pos_updates']:.0f} | {100 * s['pos_seeds']:.0f} | {s['ratio']:.2f} ({s['ratio_late']:.2f}) "
                   f"| {s['clip']:.2f} ({100 * s['clipped']:.0f}%) |")
    text = "\n".join(out)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
