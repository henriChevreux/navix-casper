"""Embed rollouts.json files into the viewer template: python build.py out.html key|label|path [key|label|path ...]"""
import json
import sys

opts = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--")}  # --title=..., --note-file=...
args = [a for a in sys.argv[1:] if not a.startswith("--")]
out, pairs = args[0], args[1:]
methods = {}
for p in pairs:
    key, label, path = p.split("|", 2)
    d = json.load(open(path))
    d["label"] = label
    methods[key] = d
note = ("What to look at: CASPER-k at 0.5M (still walks) vs 1M and later (never leaves the start cell; forward is ranked last on every safe step, "
        "so it falls outside the top-2 set and the agent can only turn). The two masked-entropy runs add a bonus on the entropy of p restricted to the "
        "allowed actions (coefficient .01 or .05), which keeps a gradient on forward after it leaves the top-2 set. The two warm-up runs train with "
        "restoration weight 0 until 2M (or 5M) steps, then ramp it linearly to 1 over 2M steps: watch forward leave the top-2 set as the weight ramps up. "
        "CASPER-k λr=0: the same layer in training and evaluation, without the restoration term. "
        "Rule head: the agent acts with masking on a task head trained without any regularizer; a separate rule head r(x) is trained by the CASPER-k "
        "restoration on softmax(task logits (detached) + r) (weight λr = 1 or 10), or by the logit-space CASPER-k-L restoration of the combined logits "
        "(margin 2), plus 0.1 x 1/2 ||r_allowed||^2; the fourth panel shows task + rule head, the policy used with the layer removed. Safe anchor: CASPER-k λr=1 plus a one-sided penalty on safe steps against forward's log-probability dropping "
        "below the rollout policy's. Masking: same seed and layouts. No layer: plain PPO with no layer in training or in these episodes "
        "(z = p, top-2 sampling from p, exploration uniform over all three actions in training), same seed and layouts; forward into lava ends the episode. "
        "Distributions: p = softmax of the network's logits; z = the layer's output (CASPER-k surrogate, or masking); "
        "q = z restricted to the top-2 set T and renormalised, which is what the agent samples from. "
        "On a step where forward is allowed but outside T, the agent can only turn. Snapshot statistics come from "
        "64 envs x 200 steps with the same layer. Seed 0, retrained on CPU from the original config (the first update matches the original "
        "seed 0 exactly; then floating-point differences make it an independent draw from the same setup). One seed per method.")
if "--note-file" in opts:  # a viewer of other runs: its own note instead of the LavaCrossingS9N2 one above
    note = open(opts["--note-file"]).read().strip()
import os
html = open(sys.argv[0].replace("build.py", "template_files.html")).read()
open(out, "w").write(html)
d = os.path.dirname(out)
index = {k: dict(label=v["label"], meta=v["meta"], file=f"data_{k}.json") for k, v in methods.items()}
for k, v in methods.items():  # one file per run, loaded when the run is selected
    open(os.path.join(d, f"data_{k}.json"), "w").write(json.dumps(v, separators=(",", ":")))
open(os.path.join(d, "data.json"), "w").write(json.dumps(dict(methods=index, note=note, **({"title": opts["--title"]} if "--title" in opts else {})), separators=(",", ":")))
print(out, len(html) // 1024, "KB")
