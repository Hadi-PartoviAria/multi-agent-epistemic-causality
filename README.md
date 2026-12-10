# Multi-agent epistemic causality: the hidden transfer lift

A case study in multi-agent epistemic causality.

It is 2:00 AM in a warehouse. Two robots, A and B, must lift one heavy crate together before a
6:00 AM truck. A screen shows the crate in the left bay, then goes dark. Sometimes a conveyor
carries the crate to the right bay. A always sees this. B sometimes does not, because a shelf
blocks its view. If B goes left and nobody corrects it, the lift fails.

A has four ways to help B, each with a cost:
- send a radio message, which costs something and may be lost;
- walk into the right corridor, which is free but ambiguous, because A sometimes goes there
  only to recharge;
- take the marked pickup lane, which is slower but unambiguous;
- watch which way B leaves the junction and send one correction.

Teammates differ in their causal wiring:
- some trust only the radio;
- some read where A walks;
- some copy A;
- some read a silent radio as "nothing moved".

**Research question.** Does a robot that models what its teammate believes, and what causes
those beliefs, keep working when the radio, the visibility or the teammate changes? The
comparison is a robot that only learns to predict the teammate's next move from the same
observations. If the two tie, the code must make that visible.

## Install

```bash
conda create -n htl python=3.11 && conda activate htl   # or any Python 3.11
pip install -e .
```

Dependencies: numpy, pandas, matplotlib, pyyaml, pytest, python-sat and scikit-learn. No deep
learning framework is used, and everything runs on CPU.

## Tests

```bash
python -m pytest -q
```

## Regimes

| Regime | Config | v | ρ | Role |
| --- | --- | --- | --- | --- |
| main | `configs/default.yaml` | 0.2 | 0.7 | Frozen 2026-12-09, before any learning; all hypotheses are tested here |
| easy | `configs/easy.yaml` | 0.5 | 0.9 | The original spec defaults, reported alongside |

## Reproduce

Each experiment is one command with a config file. Results go to `results/<regime>/`, which git
ignores.

| Experiment | Command | Milestone |
| --- | --- | --- |
| Scripted policies, library oracle and true (DP) oracle vs teammate types; follower row; mediation check; Monte Carlo cross-check | `python -m htl.experiments.run --exp M1` (add `--config configs/easy.yaml` for the easy regime) | 1 |
| H0: value of knowing the type across v, ρ and p_err (exact, by DP) | `python -m htl.experiments.run --exp H0` | 1 |
| Follower test as an experiment row | `python -m htl.experiments.run --exp follower` | 1 |
| H2, rough: train at the main regime, test on the transfer grid and T5 | `python -m htl.experiments.run --exp H2_rough --workers 8` | 2 |
| Quick end-to-end check of H2 on a small machine | `python -m htl.experiments.run --exp H2_rough --smoke --workers 2` | 2 |

To use another config, pass `--config path.yaml`. To write results elsewhere, pass `--out dir`.
For `H2_rough`:
- `--reuse-models` reuses the trained B3 and B4 models in `results/<regime>/models/`.
- `--agents Ours-MB,B4` runs a subset of agents.

**Running on a lab machine.** H2 and the later experiments are heavy. Run them on the lab PC,
detached so they survive a closed terminal:

```bash
setsid nohup python -m htl.experiments.run --exp H2_rough --workers 16 > results/main/h2_rough.log 2>&1 &
```

Each (agent, condition) job writes `results/main/h2_rough_jobs/<agent>__<condition>.csv` when it
finishes. Rerunning the same command skips finished jobs, and `--reuse-models` skips retraining
B3 and B4 (about 2 minutes). Set `--workers` to the number of free cores.

**Fidelity and resources.** By default every component runs at full fidelity:
- exact planner cache keys (`planner.key_decimals: 10`);
- an unbounded planner cache (`planner.max_memo: null`);
- B4 conditioned on B's full raw history (`b4.state: full`, `b4.min_prob: 0.0`).

This needs a machine with plenty of RAM, especially for B4. The reduced settings exist only for
small machines, and `--smoke` uses them to check the code end to end. Smoke numbers are not
results.

## Layout

| Path | Contents |
| --- | --- |
| `htl/env.py` | Graph, dynamics, observations, rewards, step-level interventions |
| `htl/teammates.py` | Scripted, instrumented teammates T1 to T5, with logged belief and `do(belief)` |
| `htl/beliefs.py` | Formula AST; belief bases with python-sat and enumeration backends; world probabilities; domain axioms Γ |
| `htl/causal.py` | Exogenous record, exact replay, exact enumeration of outcomes, decision / mediation / attribution queries |
| `htl/agents/scripted.py` | A's strategy library (144 combinations of epistemic options); baselines B0, B1, B2, B2+ask; library oracle |
| `htl/planner.py` | Exact belief-space dynamic programming over particles; true oracle, type-aware and type-agnostic references |
| `htl/session.py` | Sessions of N episodes with one teammate, with common random numbers across agents |
| `htl/agents/model_based.py` | Our method, model-based: belief planner over the T1 to T4 causal models, with the type posterior carried across episodes |
| `htl/agents/action_predictor.py` | B4: learned predictor of B's next action and message, plugged into the same planner |
| `htl/agents/q_learning.py` | B3: tabular Q-learning on A's raw observation history |
| `htl/experiments/` | `run.py` (entry point), `metrics.py`, `plots.py` |

Scripted policies are deterministic. Expectations are therefore computed **exactly**: the code
enumerates the 16 (transfer, view, cue, errand) cells and every message-delivery branch that
actually occurs. Monte Carlo runs use common random numbers. Every exogenous draw is a uniform
compared with a parameter, so one seed gives coupled episodes across parameter settings.

## Modelling decisions beyond the spec

- **T1 asks.** A T1 with a blocked view sends `ask` in step 1 and waits at J until step 2 at
  the latest. As written, T1 and T4 took the same route in every episode. Decided 2026-12-09.
- **λ = 0.** T2 and T5 model A as taking the shortest path. A pickup-lane entry means RB by
  the lane rule, and a plain R1 entry gives P(RB) = p/(p + (1 − p)·p_err) = 0.77. This is
  `teammates.lane_lambda` in the config. Decided 2026-12-09.
- **Bays.** A robot standing in a bay sees whether the crate is there. If it is not, the robot
  heads to the other bay. Robots in a bay keep choosing `lift`, and the lift succeeds in the
  first step in which both do.
- **Reading moves.** T2 and T5 read only A's first corridor entry from J.
- **T3 waiting.** T3 waits at J until A leaves J. It falls back to its own belief at step
  D − 3, the last step from which a bay is still reachable.
- **T4 silence.** T4 applies its silence rule from the start of step 2, the first time a step-1
  message could have arrived. Later messages are still fully trusted.
- **T5 signals.** T5 counts only unambiguous signals: messages (each updated with likelihood
  ratio τ/(1 − τ)) and pickup-lane entries. A plain corridor entry moves its belief but does not
  count. It switches bay after two signals for the other bay, and only if its belief also points
  there. Decided 2026-12-09.
- **Lane with an errand.** The full lane plus the errand misses D, so A steps into P1 and back
  (P1, J, R1, C, R1, R2, RB), which arrives in time.
- **Step cost.** c_step is charged per robot for steps 1 … t_lift − 1, or for all D steps on
  failure.
- **Oracles.** The **true oracle** (`Oracle`) knows B's type and view and plays the exact optimal
  policy, computed by dynamic programming over A's beliefs. The **library oracle** is the best
  library strategy for each (type, transfer, errand, view, cue) cell.
- **Planner action set.** Every planner (oracle, our method, B4) and B3 choose from the same
  actions: wait; lift; or a move from which the lift is still feasible by D, with P1 allowed only
  after a transfer. Each is combined with no message or with the truthful crate message.
  `ask` and `ack` are left out because no scripted teammate reacts to them.
- **B2, two versions.** B2 is the spec's literal rule (cue only, so it can only fire in step 1).
  B2+ask also applies the rule at later steps and counts an arriving `ask` as evidence, which
  raises P(B missed it) to 1 under T1.
- **Model parameters in transfer tests.** Our method, B4 and the type-agnostic reference keep
  the training (main-regime) parameters in their planners. Only the oracle reference uses the
  true test parameters.
- **B4's session memory.** B4 adapts across episodes through an A-observable summary of earlier
  episodes: whether B's ask arrived, whether B was still at J after step 1, and whether B's first
  corridor matched A's. Each count is capped at 2. Our method adapts through its type posterior.
- **World probabilities.** Atoms with a prior are independent roots. Derived atoms without a
  prior, such as `B_believes_m`, are uniform over the completions that Γ allows given the
  roots. Φ then acts as evidence.
