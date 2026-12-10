"""Causal layer: exogenous noise, interventions, exact replay, and three queries.

* ``sample_exo`` records every exogenous draw of an episode; ``replay`` re-runs it exactly,
  optionally under interventions, giving exact counterfactuals.
* ``exo_cells`` + ``enumerate_deliveries`` enumerate all exogenous outcomes with their
  probabilities, so expectations of scripted policies are computed exactly (no sampling).
* Queries: ``decision_value`` (used by A online), ``mediation_lane`` (analysis) and
  ``attribute_failure`` (analysis).
"""

from __future__ import annotations

import itertools
from dataclasses import replace as dc_replace
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from .env import (
    D_MAX, DeliveryFn, DoAMove, DoBBelief, DoMessage, Exo, Params, StepIntervention, Trace,
    run_episode,
)
from .teammates import make_teammate

PolicyFactory = Callable[[], object]

__all__ = [
    "DoMessage", "DoAMove", "DoBBelief", "sample_exo", "exo_cells", "replay",
    "enumerate_deliveries", "exact_outcomes", "decision_value", "mediation_lane",
    "attribute_failure", "posterior_worlds",
]

# --------------------------------------------------------------------------- sampling


def sample_exo(rng: np.random.Generator, params: Params, btype: str) -> Exo:
    """Draw one episode's exogenous noise. Draw order is fixed and every draw is a uniform
    compared with a parameter, so the same seed under different parameters gives coupled
    (common-random-number) episodes."""
    u = rng.random(4)
    u_msg = rng.random((2, D_MAX))
    return Exo(
        moved=bool(u[0] < params.p_move),
        b_view=bool(u[1] < params.v),
        cue_correct=bool(u[2] < params.q),
        errand=bool(u[3] < params.p_err),
        btype=btype,
        u_msg=(tuple(float(x) for x in u_msg[0]), tuple(float(x) for x in u_msg[1])),
    )


def sample_exos(seed: int, params: Params, btype: str, n: int) -> list[Exo]:
    """``n`` episodes from one seed."""
    rng = np.random.default_rng(seed)
    return [sample_exo(rng, params, btype) for _ in range(n)]


def exo_cells(params: Params, btype: str) -> list[tuple[float, Exo]]:
    """All 16 (moved, b_view, cue_correct, errand) cells with their probabilities. Message
    deliveries are left to ``enumerate_deliveries``."""
    out = []
    for m, v, c, e in itertools.product((True, False), repeat=4):
        p = ((params.p_move if m else 1 - params.p_move) * (params.v if v else 1 - params.v)
             * (params.q if c else 1 - params.q) * (params.p_err if e else 1 - params.p_err))
        if p > 0:
            out.append((p, Exo(m, v, c, e, btype)))
    return out


# --------------------------------------------------------------------------- replay


def apply_exo_interventions(exo: Exo, **changes) -> Exo:
    """Simulator-only exogenous interventions, e.g. do(B's view = clear): ``b_view=True``."""
    return dc_replace(exo, **changes)


def replay(params: Params, exo: Exo, a_factory: PolicyFactory,
           interventions: Sequence[StepIntervention] = (),
           delivery: Optional[DeliveryFn] = None, **exo_changes) -> Trace:
    """Re-run an episode from its exogenous record, optionally under interventions."""
    if exo_changes:
        exo = apply_exo_interventions(exo, **exo_changes)
    return run_episode(params, exo, a_factory(), make_teammate(exo.btype, params),
                       interventions, delivery)


def enumerate_deliveries(run: Callable[[DeliveryFn], Trace], rho: float) -> list[tuple[float, Trace]]:
    """Exact distribution over message-delivery outcomes for a deterministic episode.

    ``run(delivery)`` simulates with a delivery function. Each delivery query branches; only
    queries that actually happen are enumerated (depth-first over the query sequence)."""
    out: list[tuple[float, Trace]] = []
    stack: list[tuple[bool, ...]] = [()]
    while stack:
        prefix = stack.pop()
        queried: list[bool] = []

        def fn(sender: str, t: int, _p=prefix, _q=queried) -> bool:
            val = _p[len(_q)] if len(_q) < len(_p) else True
            _q.append(val)
            return val

        tr = run(fn)
        if rho < 1.0:
            for i in range(len(prefix), len(queried)):
                stack.append(tuple(queried[:i]) + (False,))
        prob = 1.0
        for d in queried:
            prob *= rho if d else (1.0 - rho)
        if prob > 0:
            out.append((prob, tr))
    return out


def exact_outcomes(params: Params, exo: Exo, a_factory: PolicyFactory,
                   interventions: Sequence[StepIntervention] = ()) -> list[tuple[float, Trace]]:
    """All delivery outcomes of one exogenous cell, with probabilities summing to 1."""
    return enumerate_deliveries(
        lambda fn: replay(params, exo, a_factory, interventions, fn), params.rho)


def exact_cell_table(params: Params, btype: str, a_factory: PolicyFactory,
                     interventions: Sequence[StepIntervention] = ()) -> list[tuple[float, Exo, Trace]]:
    """Every (probability, cell, trace) for one teammate type."""
    rows = []
    for p, exo in exo_cells(params, btype):
        for q, tr in exact_outcomes(params, exo, a_factory, interventions):
            rows.append((p * q, exo, tr))
    return rows


# --------------------------------------------------------------------------- decision query


def posterior_worlds(params: Params, moved: bool, errand: bool, cue: bool,
                     type_posterior: dict[str, float]) -> list[tuple[float, Exo]]:
    """Worlds consistent with A's information (moved, errand, cue), weighted by A's posterior
    over B's view (from the cue) and over B's type."""
    lc = params.v * (params.q if cue else 1 - params.q)
    lb = (1 - params.v) * ((1 - params.q) if cue else params.q)
    p_clear = lc / (lc + lb) if lc + lb > 0 else 0.5
    worlds = []
    for btype, pt in type_posterior.items():
        for view, pv in ((True, p_clear), (False, 1 - p_clear)):
            if pt * pv > 0:
                worlds.append((pt * pv, Exo(moved, view, cue == view, errand, btype)))
    return worlds


def expected_lift(params: Params, worlds: Iterable[tuple[float, Exo]], a_factory: PolicyFactory,
                  interventions: Sequence[StepIntervention] = ()) -> float:
    """E[lift | do(interventions), worlds], exact over message deliveries."""
    tot = 0.0
    for w, exo in worlds:
        tot += w * sum(p * tr.success for p, tr in exact_outcomes(params, exo, a_factory, interventions))
    return tot


def decision_value(params: Params, worlds: Sequence[tuple[float, Exo]], a_factory: PolicyFactory,
                   actions: dict[str, Sequence[StepIntervention]],
                   costs: Optional[dict[str, float]] = None) -> dict[str, float]:
    """Value of each epistemic action a:
    E[lift | do(a), A's obs] - E[lift | do(nothing), A's obs] - cost(a)."""
    costs = costs or {}
    base = expected_lift(params, worlds, a_factory)
    return {name: expected_lift(params, worlds, a_factory, ivs) - base - costs.get(name, 0.0)
            for name, ivs in actions.items()}


# --------------------------------------------------------------------------- mediation query


def _b_goes_right(tr: Trace) -> float:
    return float(tr.b_first_corridor in ("R1", "P1"))


def mediation_lane(params: Params, btype: str, a_factory: PolicyFactory,
                   treatment: str = "P1", control: str = "L1") -> dict[str, float]:
    """Split the effect of A's first move (lane vs control) on B's route into the part through
    B's belief (natural indirect effect) and the direct part.

    Population: transfer happened, B's view blocked (both errand and cue values), A sends no
    messages unless ``a_factory`` does. Outcome Y: B's first corridor is on the right (R1/P1).
    Mediator M: B's belief at the step it leaves J under each arm (cross-world, by replay).
      TE  = E[Y(t, M(t))] - E[Y(c, M(c))]
      NDE = E[Y(t, M(c))] - E[Y(c, M(c))]
      NIE = E[Y(c, M(t))] - E[Y(c, M(c))]
    The control default is L1 because, with lane_lambda = 0, a plain R1 entry already sends
    T2 right, so lane-vs-R1 has zero total effect for both T2 and T3."""
    def run(exo: Exo, move: str, ivs: Sequence[StepIntervention] = ()) -> Trace:
        return replay(params, exo, a_factory, [DoAMove(1, move), *ivs], lambda s, t: True)

    def mediator(tr: Trace) -> float:
        k = next((i for i, a in enumerate(tr.act_b) if a != "wait"), len(tr.act_b) - 1)
        return tr.belief_b[k]

    te = nde = nie = 0.0
    tot = 0.0
    for p, exo in exo_cells(params, btype):
        if not exo.moved or exo.b_view:
            continue
        tr_t, tr_c = run(exo, treatment), run(exo, control)
        m_t, m_c = mediator(tr_t), mediator(tr_c)
        y_tt, y_cc = _b_goes_right(tr_t), _b_goes_right(tr_c)
        y_tc = _b_goes_right(run(exo, treatment, [DoBBelief(m_c)]))
        y_ct = _b_goes_right(run(exo, control, [DoBBelief(m_t)]))
        te += p * (y_tt - y_cc)
        nde += p * (y_tc - y_cc)
        nie += p * (y_ct - y_cc)
        tot += p
    return {"type": btype, "TE": te / tot, "NDE": nde / tot, "NIE": nie / tot}


# --------------------------------------------------------------------------- attribution query

CAUSES = ("lost_message", "errand_ambiguity", "misread_move", "stale_belief", "other")


def attribute_failure(params: Params, exo: Exo, a_factory: PolicyFactory,
                      trace: Optional[Trace] = None) -> str:
    """Label the cause of a failed episode by replay with the same exogenous draws.

    Checked in order, the first replay that turns the failure into a success names the cause:
      1. lost_message: forcing delivery of one lost A message;
      2. errand_ambiguity: do(errand = False);
      3. misread_move: B read A's move, its belief pointed to the wrong bay, and do(B's belief =
         truth) from that step on;
      4. stale_belief: do(B's view = clear);
    otherwise ``other``."""
    tr = trace or replay(params, exo, a_factory)
    if tr.success:
        raise ValueError("episode succeeded; nothing to attribute")
    base = lambda s, t: exo.delivered(s, t, params.rho)  # noqa: E731
    for t, sender, _msg, d in tr.sent:
        if sender == "A" and not d:
            forced = lambda s, tt, _t=t: True if (s == "A" and tt == _t) else base(s, tt)  # noqa: E731
            if replay(params, exo, a_factory, (), forced).success:
                return "lost_message"
    if exo.errand and replay(params, exo, a_factory, errand=False).success:
        return "errand_ambiguity"
    if tr.b_read_move is not None:
        t_read, _entry, b_after = tr.b_read_move
        truth = 1.0 if exo.moved else 0.0
        if (b_after > 0.5) != exo.moved:
            if replay(params, exo, a_factory, [DoBBelief(truth, from_step=t_read)]).success:
                return "misread_move"
    if not exo.b_view and replay(params, exo, a_factory, b_view=True).success:
        return "stale_belief"
    return "other"
