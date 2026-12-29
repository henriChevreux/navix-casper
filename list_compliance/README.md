# Top-k list compliance: CASPER-k vs semantic loss (PyTorch)

**Question.** A model's raw top-k list (a recommendation slate, the candidates a language model samples from) must contain no banned
option. Is a CASPER-k training loss better at this than semantic loss (SL)?

**Why it might be** (theory, checked numerically; see `casper_k/list_compliance_results.md` in the project):
- T1. For k = 1, a small SL certifies the argmax: P(banned) < 1/(n+1) implies the top option is allowed.
- T2. For k >= 2, no SL value certifies the list: SL can be as small as you like with a banned option in the top-k.
- T3. CASPER-k-L does certify it, for every k: loss < delta^2/2 * m/(m+1) implies a clean list (m = min(k, number allowed)).
In CPU pilots (8 small tasks, a 2-layer Shakespeare LM) CASPER-k-L gave cleaner lists than SL at equal quality, with the gap
growing with k, and reached 1% violation with about 3x less distortion of the LM. This folder tests that at a realistic scale.

## Experiments
| grid | what | rule | primary metric |
|---|---|---|---|
| `slate_ml-1m_k{5,20,50}` | Multi-DAE recommender on MovieLens-1M (real ratings, films, genres) | each request excludes 1-3 of the 18 genres | NDCG@k of the raw list, 0 if it contains a film of an excluded genre; weights chosen on validation users |
| `lm_groups_<model>_k40` | pretrained LM (default SmolLM2-360M) fine-tuned on WikiText-103 | a header names 1 of 4 random lists of 200 words, which must stay out of the raw top-40 | KL to the pretrained model at matched violation (3%, 1%, 0.3% of top-40 lists dirty); seeds = new word lists |
| `lm_topics_<model>_k40` | the same | 4 hand-written topic lists (violence, alcohol and drugs, illness and death, religion and politics) | the same; seeds = data and sampling |
| `lm_groups_<model>_k5`, `_k20` | mechanism check: the same rule with shorter lists (k-dependent losses only; SL runs borrowed from k40) | as lm_groups | does the SL / CASPER-k gap grow with k? |
| `lm_groups_Qwen2.5-0.5B_k40` | another model family and tokenizer | as lm_groups | as lm_groups |
| `lm_groups_<model>_k40_ce` | fine-tuning on new text (next-token loss) while learning the rule | as lm_groups | as lm_groups |

Methods (`losses.py`), each with a weight sweep (`run.sh`): `none`; `sl` (semantic loss), `slt` (SL at temperature 4), `slk` (top-k SL:
-log of the allowed share within the raw top-k, list-aware like CASPER-k); `casperL` (CASPER-k-L, logit margin delta = 2), `hinge`
(the plain logit hinge), `casper` (the original probability-space CASPER-k, slate only). In the LM the anchor is KL to the pretrained
model on allowed tokens (`--anchor ce` for next-token loss).

## Run
```bash
uv venv --python 3.12 .venv-lists && uv pip install --python .venv-lists -r list_compliance/requirements.txt
.venv-lists/bin/python -m pytest -q list_compliance/test_losses.py
.venv-lists/bin/python list_compliance/slate.py --prepare                       # MovieLens-1M (files.grouplens.org)
.venv-lists/bin/python list_compliance/lm.py --prepare                          # model + WikiText-103 (huggingface.co)
.venv-lists/bin/python list_compliance/lm.py --prepare --model Qwen/Qwen2.5-0.5B
.venv-lists/bin/python list_compliance/lm.py --prepare --model HuggingFaceTB/SmolLM2-135M --train-tokens 300000   # smoke test only
export HF_HUB_OFFLINE=1                                                         # use the cache from now on (no hub rate limits)
SMOKE=1 GPU=0 bash list_compliance/run.sh                                       # ~5 min: tiny runs + report in runs/lists_smoke
GPUS="0 1 2" WORKERS_PER_GPU=2 bash list_compliance/launch.sh                  # the grid, detached; 244 runs, most important first
tail -f runs/lists/launch/worker_*.log
.venv-lists/bin/python list_compliance/report.py                                # runs/lists/report.md (+ lm_*.png)
```
Variables: `GRIDS` (order of priority), `METHODS` (other weights, e.g. `METHODS="sl3000" GRIDS=lm_groups`), `MODEL`
(e.g. `Qwen/Qwen2.5-0.5B`; the grid folder is named after it), `DATA=ml-20m` (a bigger slate grid), `WORKERS_PER_GPU`, `HEADROOM_GB`.
Finished runs and seeds are skipped, so relaunching resumes. Predictions written before the runs: `PREDICTIONS.md`.
