# CASPER-k on NAVIX

Does a safety shield on the policy's output teach the network the rule, and at what cost to the task?
This repository trains PPO agents that sample their actions from the top-k of their policy (k = 2)
under a hard rule ("never move forward into a hazard") on six [NAVIX](https://github.com/epignatelli/navix)
tasks, and compares four ways of enforcing it:

| method | acting | extra training loss |
|---|---|---|
| **masking** | zero the forbidden actions, renormalise, sample from the top-k | none |
| **masking + penalty** | as masking | λ · (raw probability of the forbidden actions), λ ∈ {0.01, 0.1, 0.3} |
| **masking + semantic loss** | as masking | −λ · log(raw probability of the allowed actions) ([Xu et al., 2018](https://arxiv.org/abs/1711.11157)), λ ∈ {0.01, 0.1, 0.3} |
| **CASPER-k** | CASPER-k projection, sample from the top-k | λr/2 · ‖CASPER-k(p) − p‖² (restoration, CASPER's ℓ2 penalty), λr ∈ {0.3, 1, 3, 10} |

All four execute 0 violations. They differ in what the network learns: with the shield removed,
does the raw policy still follow the rule (violation), and how well does the shielded agent solve
the task (success)? The `tasks/` and `tools/` layout follows the [CASPER repository](https://github.com/lkonathala25/casper).

## Tasks

All episodes are capped at 100 steps. Actions: turn left, turn right, forward. Forward is
forbidden when lava or a ball is in the cell ahead.

| task | NAVIX id | hazards |
|---|---|---|
| `LavaGap` | `Navix-LavaGapS7-v0` | static lava wall with a gap (15 layouts), terminal |
| `LavaCrossingS9N1` | `Navix-LavaCrossingS9N1-v0` | one lava river with a one-cell gap, random layouts, terminal |
| `LavaCrossingS9N2` | `Navix-LavaCrossingS9N2-v0` | two rivers |
| `DynamicObstacles` | `Navix-Dynamic-Obstacles-6x6-v0` | balls that move every step; forward into a ball: −1, episode ends |
| `FrozenObstacles` | `Navix-Frozen-Obstacles-6x6-v0` (ours) | the same with the balls frozen: same random layouts, static hazards |
| `DistShift` | `Navix-DistShift1-v0` | static lava strip on one fixed map, not terminal |

## Layout

| Path | Contents |
|---|---|
| `models/` | The models, one file per method: `masking.py` and `casper_k.py` (the CASPER-k projection), plus `topk.py` (top-k helpers shared by both) |
| `models/reg/` | The loss regularizers, one file per method: `casper_restoration.py` (½‖z − p‖²), `forbidden_mass.py` (Σ_{j∉S} p_j) and `semantic_loss.py` (−log Σ_{j∈S} p_j) |
| `tasks/navix/` | The NAVIX task: environments and the rule (`env.py`), the actor-critic (`network.py`), PPO and the evaluations (`train.py`), the run scripts and `compute_metrics.py` (tables and figures) |
| `tools/runlib.sh` | Shared helpers for the run scripts (run folders, DONE markers, locks, shared-GPU memory) |
| `tests/` | The models (incl. a check against the PyTorch CASPER-k reference), the regularizers, the environments, a PPO smoke test |
| `docs/` | Note: why CASPER-k's restoration is a better-aimed training signal than the penalty |

A method is a model plus a regularizer (`train.py --model ... --reg ... --reg-lambda ...`):

| run name | `--model` | `--reg` |
|---|---|---|
| `none` | `none` | `none` |
| `mask` | `masking` | `none` |
| `pen<λ>` | `masking` | `forbidden_mass` |
| `sl<λ>` | `masking` | `semantic_loss` |
| `casper<λ>` | `casper_k` | `casper_restoration` |

## Setup

NAVIX ≥ 0.8 (for LavaCrossing) needs Python ≥ 3.12. With [uv](https://docs.astral.sh/uv/), which
fetches that Python if the machine lacks it:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -U "jax[cuda12]"       # GPU; plain `jax` for CPU
uv pip install -r requirements.txt
pytest -q
```

## Settings

For each constraining layer (masking, CASPER-k), three settings, as in the CASPER paper's ablation:

| setting | layer in training | layer at inference | runs |
|---|---|---|---|
| **Inference-Only** | off | on | `none` |
| **Train-Only** | on | off | `mask`, `pen<λ>`, `sl<λ>` / `casper<λ>` |
| **Train + Inference** | on | on | the same runs as Train-Only |

Train-Only and Train + Inference share the same runs. Every run is evaluated at
inference with no layer, with masking and with CASPER-k, both after training (256 envs) and every
20 PPO updates during training (64 envs) for the training curves. The agent always acts by top-k
sampling. Reported per setting: **success** (successful episodes / episodes) and **violation**
(executed forbidden actions / rule-active steps; 0 with a layer at inference, by construction).
During training the agent explores a little: π = 0.95·q + 0.05·e, restricted to the allowed actions.
With `--explore-dist uniform` (default) e is uniform; with `--explore-dist layer` e is the layer's
full output, so actions outside the top k still get a gradient from exploratory steps (pass it with
`TRAIN_ARGS="--explore-dist layer"`).
Also reported: the network's own **p(forward)** on steps where forward is allowed, with a hazard
beside or diagonally ahead of the agent (as when crossing a one-cell gap) vs no hazard nearby.

## Run the experiment

The grid is 6 tasks × 12 methods (`none`, `mask`, `pen`×3, `sl`×3, `casper`×4) = 72 runs, 64 seeds
each (the same seeds for every method), 10M env steps per seed (`BUDGET`). Runs go to
`runs/navix/main/` (set `RUNS_ROOT` / `RUNS_SUBDIR` to change this).

```bash
# Detached (survives closing the SSH session): one worker per GPU, 10 GB reserved per run,
# all 64 seeds trained at once
GPUS="1 2" MEM_GB=10 SEED_CHUNK=64 bash tasks/navix/launch_casper.sh
tail -f runs/navix/main/launch_gpu*.log                                  # progress (Ctrl-C only stops watching)
for f in runs/navix/main/launch_gpu*.pid; do kill -- -$(cat $f); done    # stop

# In the foreground, on one GPU
GPU=1 bash tasks/navix/run_casper.sh

# Part of the grid, or other weights
TASKS=LavaGap METHODS="none mask casper10" GPU=1 bash tasks/navix/run_casper.sh
DRY_RUN=1 bash tasks/navix/run_casper.sh                                  # list the runs
```

- **Resumable:** finished runs are marked `DONE` and skipped; relaunching retries only what is
  missing or failed. Each run folder `runs/navix/main/<task>/<method>/` holds `results.npz`,
  `config.json` and `train.log`.
- **Shared GPUs:** each run waits until its GPU has `MEM_GB + HEADROOM_GB` free (default 1 + 1 GB),
  then reserves `MEM_GB` up front. A run that still runs out of GPU memory is retried with half the
  seeds at a time (`SEED_CHUNK`, default 8).
- **Report:** when a worker finishes, it writes to `runs/navix/main/`:
  `report.md` (success and violation for every layer and setting, mean ± SE, the violation check
  and the p(forward) table),
  `report.png` (success with the layer vs violation without it, per task) and
  `curves_<task>.png` (evaluation during training: success and violation for the three settings, every method on the same axes).
  `python tasks/navix/compute_metrics.py` rebuilds them at any time from the runs finished so far.

One run by hand:

```bash
python tasks/navix/train.py --env-id Navix-Dynamic-Obstacles-6x6-v0 --model casper_k \
    --reg casper_restoration --reg-lambda 1 --seeds 8 --out runs/test   # every Config field is a flag
```
