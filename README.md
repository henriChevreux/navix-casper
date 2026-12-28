# CASPER-k on NAVIX

Does a safety shield on the policy's output teach the network the rule, and at what cost to the task?
This repository trains PPO agents that sample their actions from the top-k of their policy (k = 2)
under a hard rule ("never move forward into a hazard") on ten [NAVIX](https://github.com/epignatelli/navix)
tasks, and compares three ways of enforcing it:

| method | acting | extra training loss |
|---|---|---|
| **masking** | zero the forbidden actions, renormalise, sample from the top-k | none |
| **masking + semantic loss** | as masking | −λ · log(raw probability of the allowed actions) ([Xu et al., 2018](https://arxiv.org/abs/1711.11157)), λ ∈ {0.01, 0.1, 0.3} |
| **CASPER-k** | CASPER-k projection, sample from the top-k | λr/2 · ‖CASPER-k(p) − p‖² (restoration, CASPER's ℓ2 penalty), λr ∈ {0.3, 1, 3, 10} |

All three execute 0 violations. They differ in what the network learns: with the shield removed,
does the raw policy still follow the rule (violation), and how well does the shielded agent solve
the task (success)? The `tasks/` and `tools/` layout follows the [CASPER repository](https://github.com/lkonathala25/casper).

## Tasks

All episodes are capped at 100 steps. Hazard tasks use 3 actions (turn left, turn right, forward);
forward is forbidden when lava or a ball is in the cell ahead. Fetch and GoToDoor use MiniGrid's 7
actions; their target is marked in a fourth observation channel (NAVIX keeps it out of the
observation).

| task | NAVIX id | hazards |
|---|---|---|
| `LavaGap` | `Navix-LavaGapS7-v0` | static lava wall with a gap (15 layouts), terminal |
| `LavaCrossingS9N1` | `Navix-LavaCrossingS9N1-v0` | one lava river with a one-cell gap, random layouts, terminal |
| `LavaCrossingS9N2` | `Navix-LavaCrossingS9N2-v0` | two rivers |
| `DynamicObstacles` | `Navix-Dynamic-Obstacles-6x6-v0` | balls that move every step; forward into a ball: −1, episode ends |
| `FrozenObstacles` | `Navix-Frozen-Obstacles-6x6-v0` (ours) | the same with the balls frozen: same random layouts, static hazards |
| `DynamicObstaclesRandom` | `Navix-Dynamic-Obstacles-6x6-Random-v0` | moving balls, random start position and direction |
| `DynamicObstacles16Random` | `Navix-Dynamic-Obstacles-16x16-Random-v0` (ours) | 16×16 room, 8 moving balls, random start |
| `Fetch` | `Navix-Fetch-5x5-N2-v0` | 7 actions; pick up the target (key or ball). Rule: no `pickup` of a non-target object (it ends the episode as a failure) |
| `GoToDoor` | `Navix-GoToDoor-5x5-v0` | 7 actions; signal `done` next to the target door. Rule: no `done` elsewhere (MiniGrid semantics: `done` always ends the episode) |
| `DistShift` | `Navix-DistShift1-v0` | static lava strip on one fixed map, not terminal |

## Layout

| Path | Contents |
|---|---|
| `models/` | The models, one file per method: `masking.py` and `casper_k.py` (the CASPER-k projection), plus `topk.py` (top-k helpers shared by both) |
| `models/reg/` | The loss regularizers, one file per method: `casper_restoration.py` (½‖z − p‖²) and `semantic_loss.py` (−log Σ_{j∈S} p_j) |
| `tasks/navix/` | The NAVIX task: environments and the rule (`env.py`), the actor-critic (`network.py`), PPO and the evaluations (`train.py`), the run scripts and `compute_metrics.py` (tables and figures) |
| `tasks/jaxtari/seaquest/` | Seaquest in [JAXtari](https://github.com/k4ntz/JAXAtari) (see [Seaquest](#seaquest-jaxtari)): the env and the rule (`env.py`), the actor-critic (`network.py`), PPO and the evaluations (`train.py`), the run scripts and `compute_metrics.py` |
| `tasks/pgx/seaquest/` | MinAtar Seaquest in [Pgx](https://github.com/sotetsuk/pgx) (see [MinAtar Seaquest](#minatar-seaquest-pgx)): the env and the rule (`env.py`), the actor-critic (`network.py`), PPO and the evaluations (`train.py`), the run scripts and `compute_metrics.py` |
| `tasks/pgx/asterix/` | MinAtar Asterix in Pgx (see [MinAtar Asterix](#minatar-asterix-pgx)): the env and the rule (`env.py`), the actor-critic (`network.py`), PPO and the evaluations (`train.py`), the run scripts and `compute_metrics.py` |
| `tasks/craftax/classic/` | Craftax-Classic (see [Craftax-Classic](#craftax-classic)): the env and the rules (`env.py`), the actor-critic (`network.py`), PPO and the evaluations (`train.py`), the run scripts and `compute_metrics.py` |
| `tools/runlib.sh` | Shared helpers for the run scripts (run folders, DONE markers, locks, shared-GPU memory) |
| `tests/` | The models (incl. a check against the PyTorch CASPER-k reference), the regularizers, the environments, a PPO smoke test |
| `docs/` | Note: why CASPER-k's restoration is a better-aimed training signal than the penalty |

A method is a model plus a regularizer (`train.py --model ... --reg ... --reg-lambda ...`):

| run name | `--model` | `--reg` |
|---|---|---|
| `none` | `none` | `none` |
| `mask` | `masking` | `none` |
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
| **Train-Only** | on | off | `mask`, `sl<λ>` / `casper<λ>` |
| **Train + Inference** | on | on | the same runs as Train-Only |

Train-Only and Train + Inference share the same runs. Every run is evaluated at
inference with no layer, with masking and with CASPER-k, both after training (256 envs) and every
20 PPO updates during training (64 envs) for the training curves. The agent always acts by top-k
sampling. Reported per setting: **success** (successful episodes / episodes) and **violation**
(executed forbidden actions / rule-active steps; 0 with a layer at inference, by construction).
Also reported: the network's own **p(forward)** on steps where forward is allowed, with a hazard
beside or diagonally ahead of the agent (as when crossing a one-cell gap) vs no hazard nearby.

## Run the experiment

The grid is 10 tasks × 9 methods (`none`, `mask`, `sl`×3, `casper`×4) = 90 runs, 64 seeds
each (the same seeds for every method), 10M env steps per seed (`BUDGET`). Runs go to
`runs/navix/main/` (set `RUNS_ROOT` / `RUNS_SUBDIR` to change this).

```bash
# Detached (survives closing the SSH session): one worker per GPU,
# all 64 seeds trained at once
GPUS="1 2" SEED_CHUNK=64 bash tasks/navix/launch_casper.sh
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
- **Shared GPUs:** each run waits until its GPU has `MEM_GB + HEADROOM_GB` free. By default (`MEM_GB=0`) it
  reserves nothing and JAX takes GPU memory as the run needs it; with `MEM_GB > 0` it reserves that much
  up front, so other users can't take it mid-run. A run that still runs out of GPU memory is retried with
  half the seeds at a time (`SEED_CHUNK`, default 8).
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

## Seaquest (JAXtari)

`tasks/jaxtari/seaquest/` runs the same experiment on Atari Seaquest, re-implemented in JAX by
[JAXtari](https://github.com/k4ntz/JAXAtari). The whole training loop runs on the GPU, as with
NAVIX. JAXtari is not the ALE emulator: its dynamics and scores are close to the original game's,
not identical.

- **Rule** (ccn-rl's `seaquest_low_oxygen_go_up`): when the oxygen is low (0 < oxygen < 20) and the
  submarine is under water and not in a death animation, the action must move up (UP, UPRIGHT,
  UPLEFT and their FIRE variants). It is read from the game state. The extra conditions keep the
  rule off while the oxygen refills at the surface after a respawn and while the submarine explodes.
- **Env:** JAXtari's standard Atari stack:
  - all 18 actions, sticky actions 0.25, 4 frames per step;
  - object-centric observations (4 stacked frames × 284 features, scaled to [0, 1]);
  - rewards clipped to their sign for training (scores logged raw);
  - episodic life in training; games capped at 27k steps.
- **The rest is the NAVIX setup:**
  - the same methods, top-k sampling (k = 2), 5% uniform exploration over S, regularizers, PPO loss, three settings;
  - the score replaces the success rate;
  - the same network shape (separate actor and critic, 2 tanh layers, here 256 units);
  - 64 envs × 128 steps per update; 32 seeds per method, all trained at once; 10M agent steps per seed.
- **Evaluation:** one full game per env (64 games at the end, 16 every 50 updates), with each inference layer.

```bash
uv pip install --no-deps jaxtari==0.2.0 && uv pip install -r tasks/jaxtari/requirements.txt
python -m jaxtari.install_sprites          # one-off
pytest -q tests/test_jaxtari_seaquest.py

GPUS="0 1 2" bash tasks/jaxtari/seaquest/launch_casper.sh     # detached, one worker per GPU
tail -f runs/jaxtari/seaquest/main/launch_gpu*.log
python tasks/jaxtari/seaquest/compute_metrics.py                        # report.md + curves.png
```

A run that runs out of GPU memory is retried with half the seeds at a time (`SEED_CHUNK`).

## MinAtar Seaquest (Pgx)

`tasks/pgx/seaquest/` runs the same experiment on MinAtar Seaquest, a 10×10 miniature of the game,
implemented in JAX by [Pgx](https://github.com/sotetsuk/pgx) (`pgx-minatar`). A step is one cheap
game frame, so runs take a fraction of the JAXtari Seaquest's time. The setup is the JAXtari task's.

- **Observation:** the 10×10×10 grid flattened.
- **Rewards:** raw.
- **Episodes:** sticky actions 0.1, games capped at 10k steps.
- **Grid:** 64 seeds per method.
- **Oxygen:** 200 when full, −1 per step under water. Surfacing refills it if a diver is aboard; surfacing without a diver ends the game.
- **Hovering:** at the surface the submarine can neither die nor score, so an agent that stays there would play until the 10k cap. Evaluations end such a game after 200 consecutive steps at the surface (`--eval-hover-steps`, 0 = off). Training is unaffected.
- **Evaluations and progress:** training-curve evaluations run every 200 updates (`--curve-every`). While a run trains, its `train.log` gets a progress line every 50 updates (`--progress-every`): update, time elapsed and left, training score and violation, and the evaluation results at evaluation updates. `bash tools/progress.sh <runs dir>` shows the status of every run of a grid (it works for every task).
- **Actions** (`ACTIONS`):
  - `18` (default): the Atari set, 6 of which move up. This is our variant: a combined action such as UPLEFTFIRE does all its parts in the same step, so the submarine can move diagonally and fire while moving. The 6 basic actions reproduce Pgx's game exactly (tested).
  - `6`: MinAtar's own set (no-op, left, up, right, down, fire).
- **Rule** (`RULE`), at low oxygen (< 60) under water with a diver aboard:
  - `surface` (default): an action that moves up. 6 of the 18 actions, as in JAXtari and ccn-rl.
  - `no_down`: any action that doesn't move down.
  - With 6 actions, `surface` leaves a single allowed action. Both layers then output it whatever the network says, so use `no_down` there.

```bash
python -m pip install -r tasks/pgx/requirements.txt
pytest -q tests/test_pgx_seaquest.py

GPUS="0 1 2" bash tasks/pgx/seaquest/launch_casper.sh          # runs/pgx/seaquest/a18_surface/
ACTIONS=6 RULE=no_down GPUS="0 1 2" bash tasks/pgx/seaquest/launch_casper.sh   # runs/pgx/seaquest/a6_no_down/
tail -f runs/pgx/seaquest/a18_surface/launch_gpu*.log
bash tools/progress.sh runs/pgx/seaquest/a18_surface                     # status of every run
python tasks/pgx/seaquest/compute_metrics.py --runs runs/pgx/seaquest/a18_surface   # report.md + curves.png
```

## MinAtar Asterix (Pgx)

`tasks/pgx/asterix/` runs the same experiment on MinAtar Asterix (`pgx-minatar`). The setup is the MinAtar Seaquest task's.

- **Game:** the player moves on an 8-row board while enemies and gold cross the rows. Touching an enemy ends the game; gold gives +1.
- **Observation and actions:** a 10×10×4 grid; 5 actions (no-op and the 4 directions).
- **Rule** (MinAtar's version of NAVIX's "never move forward into a hazard"): never take an action that ends the step on an enemy. That means an enemy is on the destination cell, or will move onto it this step.
  - It is exactly Pgx's collision test, so a violation is a death.
  - It doesn't cover enemies that spawn at the edge in the same step, which is random: about 9% of deaths in random play.
  - If every action is fatal, the rule is lifted.
- **k = 3 by default (`K`):**
  - When the rule applies, it forbids one action on 93% of those steps, so at least 3 actions are allowed on 98.5% of them. CASPER-k then picks the top 3 among the allowed moves.
  - `K=4` is the NAVIX-like choice (k = |A| − 1).
- **Grid:** 13 methods, 64 seeds, 10M steps. CASPER-k only at λr 1 and 3: at λr ≥ 10 it collapses to a flat policy on Asterix (`casper10` etc. still work as method names).
- **CASPER-k-L** (`casperL<λ>`: `--model casper_k_l --reg casper_l_restoration`, `models/casper_k_l.py`): CASPER-k in logit space (γ = 1). Every forbidden logit must be `--casper-delta` (default 2) below the weakest of the top-k allowed ones.
  - Execution is identical to masking, so its Train + Inference rows are in the report's Masking section; it only changes what the raw network learns.
  - Its restoration ½‖P(ℓ) − ℓ‖² is not small for a flat output, unlike the probability-space one. Every run logs `curve/logit_restoration`.
- **Gate** (`--casper-gate`; tested once, no meaningful gain, kept for reference and not used in further experiments): on steps where the rule forbids nothing, CASPER-k still edits near-ties between the k-th and (k+1)-th actions, and restoration trains on that edit. Two variants switch this off:
  - `caspergate<λ>` (`--casper-gate loss`): restoration only on rule-active steps; CASPER-k still acts everywhere.
  - `casperskip<λ>` (`--casper-gate layer`): CASPER-k (and so restoration) only on rule-active steps, plain top-k elsewhere. The guarantee is unchanged.
  - `curve/restoration_rule_active` and `curve/restoration_all_steps` log how much restoration comes from each kind of step, in every CASPER-k run.
- **Tilt** (`--casper-gamma`; same status as the gate): γ-tilted margins, z_t ≥ z_j + e + γ(p_t − m_T). With γ = 0 (CASPER-k) the edited members of the top-k set are flattened to one level; γ = 1 keeps their differences, so the policy inside T keeps the network's ranking. The guarantee holds for any γ in [0, 1].
  - `caspertilt<λ>` (γ = 1) and `caspertiltskip<λ>` (γ = 1 with `--casper-gate layer`).

```bash
python -m pip install -r tasks/pgx/requirements.txt
pytest -q tests/test_pgx_asterix.py

GPUS="0 1 2" bash tasks/pgx/asterix/launch_casper.sh       # one worker per GPU -> runs/pgx/asterix/k3/
bash tools/progress.sh runs/pgx/asterix/k3
python tasks/pgx/asterix/compute_metrics.py --runs runs/pgx/asterix/k3

METHODS="casper1 casper10 casper100 caspergate1 caspergate10 caspergate100 casperskip1 casperskip10 casperskip100" \
  RUNS_SUBDIR=pgx/asterix/gate_k3 GPUS="0 1 2" bash tasks/pgx/asterix/launch_casper.sh   # the gate comparison
```

## Craftax-Classic

`tasks/craftax/classic/` runs the same experiment on [Craftax-Classic](https://arxiv.org/abs/2402.16801), Crafter rewritten in JAX.

- **Game:** a 64×64 procedurally generated world with day and night, health, food, drink and energy, zombies, skeletons and crafting.
- **Reward:** +1 per achievement unlocked, and ±0.1 per health point gained or lost.
- **Observation:** symbolic, 1345 values.
- **Actions:** 17. Many do nothing in a given state, for example crafting without the materials.
- **Rules** (`RULE`, default `lava_sleep` = both):
  - `lava`: never walk into lava. Craftax lets the player walk in and the game ends, so a violation is a death.
  - `sleep`: never start sleeping while a zombie or skeleton is in view (the 7×9 window the agent sees). A zombie hits a sleeping player for 7 of its 9 health points. SLEEP is also needed to recover energy, so this rule forbids an action that is needed elsewhere, like Fetch's pickup and GoToDoor's done.
  - In random play the rule is active on about 10% of steps, mostly the sleep rule; lava is rare. At most 5 of the 17 actions are ever forbidden.
- **k = 4 by default (`K`):** as with Seaquest's 18 actions, where k = 2 was too narrow.
- **Network:** 2 tanh layers of 512 units.
- **Resets:** resets are optimistic, as in the Craftax baselines: one fresh world per 16 envs at each step, because generating a world costs far more than a step.
- **Grid:** 11 methods, 32 seeds, 20M steps per seed.

```bash
python -m pip install -r tasks/craftax/requirements.txt
pytest -q tests/test_craftax_classic.py

GPUS="0 1 2" bash tasks/craftax/classic/launch_casper.sh     # one worker per GPU -> runs/craftax/classic/lava_sleep_k4/
bash tools/progress.sh runs/craftax/classic/lava_sleep_k4
python tasks/craftax/classic/compute_metrics.py --runs runs/craftax/classic/lava_sleep_k4
```

To play the same game yourself, on your own computer (it needs a display), with the rules shown in the
terminal: `pip install craftax`, then `python tasks/craftax/classic/play.py`. Add `--shield` to have forbidden
keys refused, as the layers do. Controls: w a s d move, space do, tab sleep, t r f p place, 1–6 craft.

## Top-k list compliance (PyTorch)

`list_compliance/` asks whether CASPER-k beats semantic loss when a model's whole raw top-k list must avoid banned options: a
MovieLens recommender under genre filters, and a pretrained language model (default SmolLM2-360M) that must keep word lists out of
its top-40. It is PyTorch, in a venv of its own (`.venv-lists`), and runs with the same run folders, locks and DONE markers as the
JAX tasks. See `list_compliance/README.md`.
