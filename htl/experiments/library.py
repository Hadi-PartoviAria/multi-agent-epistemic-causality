"""Strategy-library analysis: exact values of every library strategy in every cell."""

from __future__ import annotations

import pandas as pd

from ..agents.scripted import LibraryPolicy, Strategy, TablePolicy, strategy_library
from ..causal import exact_outcomes, exo_cells
from ..env import AInfo, Params
from ..teammates import TYPES

# --------------------------------------------------------------------------- library analysis


def library_values(params: Params, types=TYPES, lib: list[Strategy] | None = None) -> pd.DataFrame:
    """Exact E[return], P(lift), E[msgs] of every library strategy in every exogenous cell."""
    lib = lib or strategy_library()
    rows = []
    for btype in types:
        for p_cell, exo in exo_cells(params, btype):
            for s in lib:
                out = exact_outcomes(params, exo, lambda s=s: LibraryPolicy(s))
                rows.append({
                    "type": btype, "strategy": s.label, "moved": exo.moved, "errand": exo.errand,
                    "view": exo.b_view, "cue": exo.cue, "p_cell": p_cell,
                    "ret": sum(q * t.reward for q, t in out),
                    "lift": sum(q * t.success for q, t in out),
                    "msgs": sum(q * t.msgs for q, t in out),
                })
    return pd.DataFrame(rows)


def best_table(vals: pd.DataFrame, by: list[str], lib: list[Strategy]) -> dict[tuple, Strategy]:
    """For each group in ``by``, the strategy with the highest probability-weighted return
    (ties: fewer messages, then library order)."""
    order = {s.label: i for i, s in enumerate(lib)}
    lookup = {s.label: s for s in lib}
    v = vals.assign(wret=vals.p_cell * vals.ret, wmsg=vals.p_cell * vals.msgs)
    g = v.groupby(by + ["strategy"], sort=False)[["wret", "wmsg"]].sum().reset_index()
    g["order"] = g["strategy"].map(order)
    g = g.sort_values(by + ["wret", "wmsg", "order"], ascending=[True] * len(by) + [False, True, True])
    best = g.groupby(by, sort=False).head(1)
    return {tuple(r[c] for c in by): lookup[r["strategy"]] for _, r in best.iterrows()}


def type_aware_policy(table: dict) -> TablePolicy:
    """Knows B's type (not B's view); best library strategy per (type, moved, errand, cue)."""
    def key(info: AInfo):
        return (info.privileged[0], info.moved, info.errand, info.cue)
    return TablePolicy(table, key, True, "TypeAware")


def agnostic_policy(table: dict) -> TablePolicy:
    """No type knowledge; best library strategy per (moved, errand, cue) for the T1..T4 mix."""
    return TablePolicy(table, lambda i: (i.moved, i.errand, i.cue), False, "Agnostic")


def knowledge_values(vals: pd.DataFrame, train: list[str], lib: list[Strategy]) -> pd.DataFrame:
    """Per type: E[return] of the agnostic (A's info only, best for the train mix), type-aware
    (knows the type) and oracle (knows type and view) choices from the strategy library."""
    v = vals.assign(w=vals.p_cell * vals.ret)
    agn = best_table(vals[vals.type.isin(train)], ["moved", "errand", "cue"], lib)
    aware = best_table(vals, ["type", "moved", "errand", "cue"], lib)
    orc = best_table(vals, ["type", "moved", "errand", "view", "cue"], lib)
    rows = []
    for btype, g in v.groupby("type", sort=False):
        pick = lambda tab, keyf: g[g.apply(lambda r: tab[keyf(r)].label == r.strategy, axis=1)].w.sum()  # noqa: E731
        rows.append({
            "type": btype,
            "agnostic": pick(agn, lambda r: (r.moved, r.errand, r.cue)),
            "type_aware": pick(aware, lambda r: (btype, r.moved, r.errand, r.cue)),
            "oracle": pick(orc, lambda r: (btype, r.moved, r.errand, r["view"], r.cue)),
        })
    out = pd.DataFrame(rows)
    out["value_of_type"] = out.type_aware - out.agnostic
    return out
