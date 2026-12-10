# The Hidden Transfer Lift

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

## Reproduce

Each experiment is one command with a config file. Raw CSVs and PNGs go to `results/`, which
git ignores.

| Experiment | Command | Milestone |
| --- | --- | --- |
| Scripted policies vs teammate types, strategy library, value of knowing the type, follower row, mediation check, Monte Carlo cross-check | `python -m htl.experiments.run --exp M1` | 1 |
| One-at-a-time parameter sweep of the value of type knowledge | `python -m htl.experiments.run --exp M1_sweep` | 1 |
| Follower test as an experiment row | `python -m htl.experiments.run --exp follower` | 1 |
| H1 to H5 | added in milestones 2 and 3 | |

To use another config, pass `--config path.yaml`. To write results elsewhere, pass `--out dir`.

## Layout

| Path | Contents |
| --- | --- |
| `htl/env.py` | Graph, dynamics, observations, rewards, step-level interventions |
| `htl/teammates.py` | Scripted, instrumented teammates T1 to T5, with logged belief and `do(belief)` |
| `htl/beliefs.py` | Formula AST; belief bases with python-sat and enumeration backends; world probabilities; domain axioms Γ |
| `htl/causal.py` | Exogenous record, exact replay, exact enumeration of outcomes, decision / mediation / attribution queries |
| `htl/agents/scripted.py` | A's strategy library (144 combinations of epistemic options); baselines B0, B1, B2; oracle |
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
- **T5 signals.** T5's signals are messages, each updated with likelihood ratio τ/(1 − τ), and
  A's corridor entry. It switches bay after two signals for the other bay, and only if its
  belief also points there.
- **Lane with an errand.** The full lane plus the errand misses D, so A steps into P1 and back
  (P1, J, R1, C, R1, R2, RB), which arrives in time.
- **Step cost.** c_step is charged per robot for steps 1 … t_lift − 1, or for all D steps on
  failure.
- **Oracle.** The oracle is the best library strategy for each (type, transfer, errand, B's
  view, cue) cell. This is an upper reference within A's action set, not a global optimum.
- **B2.** B2 applies its threshold rule at every step, sends at most once, and assumes T1.
  Because T1 asks exactly when its view was blocked, an arriving `ask` raises
  P(B missed it) to 1.
- **World probabilities.** Atoms with a prior are independent roots. Derived atoms without a
  prior, such as `B_believes_m`, are uniform over the completions that Γ allows given the
  roots. Φ then acts as evidence.
