"""Single entry point: ``python -m htl.experiments.run --exp M1 [--config configs/default.yaml]``.

Experiments available now (milestone 1):

* ``M1``: exact evaluation of scripted A policies (B0, B1, B2, Oracle) against T1..T5, the
  strategy-library analysis (is one scripted policy best for every type? what is knowing the
  type worth?), the follower row, the mediation check and a Monte Carlo cross-check.
* ``follower``: the follower test as an experiment row.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from ..agents.scripted import (
    B0_STRATEGY, B1_STRATEGY, LibraryPolicy, Strategy, TablePolicy, oracle_policy,
    scripted_factories, strategy_library,
)
from ..causal import exact_cell_table, exact_outcomes, exo_cells, mediation_lane, replay, sample_exos
from ..env import AInfo, Exo, Params
from ..teammates import TYPES
from . import plots
from .metrics import summarize

CellKey = tuple  # (moved, errand, view, cue)


def load_config(path: str) -> tuple[Params, dict]:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    return Params.from_dict(cfg), cfg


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


# --------------------------------------------------------------------------- M1


def follower_rows(params: Params) -> pd.DataFrame:
    """Crate stays at LB, B's view is clear, A walks toward the charger (errand)."""
    exo_base = dict(moved=False, b_view=True, cue_correct=True, errand=True)
    rows = []
    for btype in TYPES:
        tr = replay(params, Exo(btype=btype, **exo_base), lambda: LibraryPolicy(B1_STRATEGY),
                    delivery=lambda s, t: True)
        rows.append({"type": btype, "B_first_corridor": tr.b_first_corridor,
                     "B_belief_step1": tr.belief_b[0], "lift": tr.success, "t_lift": tr.t_lift})
    return pd.DataFrame(rows)


def mc_check(params: Params, factories: dict[str, Callable], n: int, seed: int = 0) -> pd.DataFrame:
    """Monte Carlo estimates with sampled exogenous noise, to cross-check the exact tables."""
    rows = []
    for btype in TYPES:
        exos = sample_exos(seed, params, btype, n)
        for name in ("B0", "B1", "B2"):
            trs = [(1.0, e, replay(params, e, factories[name])) for e in exos]
            rows.append({"policy": name, "type": btype, **summarize(trs)})
    return pd.DataFrame(rows)


def exp_m1(params: Params, cfg: dict, out: Path) -> None:
    lib = strategy_library()
    train = cfg["experiments"]["train_types"]

    # 1. library values and derived tables
    vals = library_values(params, TYPES, lib)
    vals.to_csv(out / "m1_library_cells.csv", index=False)
    oracle_tab = best_table(vals, ["type", "moved", "errand", "view", "cue"], lib)
    aware_tab = best_table(vals, ["type", "moved", "errand", "cue"], lib)
    agn_tab = best_table(vals[vals.type.isin(train)], ["moved", "errand", "cue"], lib)

    # 2. main table: scripted policies x teammate types (exact)
    factories = scripted_factories(params, oracle_tab)
    factories["TypeAware*"] = lambda: type_aware_policy(aware_tab)
    factories["Agnostic*"] = lambda: agnostic_policy(agn_tab)
    rows = []
    for name, f in factories.items():
        for btype in TYPES:
            rows.append({"policy": name, "type": btype, **summarize(exact_cell_table(params, btype, f))})
    main = pd.DataFrame(rows)
    main.to_csv(out / "m1_scripted.csv", index=False)

    # 3. fixed-strategy ranking per type
    fixed = (vals.assign(wret=vals.p_cell * vals.ret, wlift=vals.p_cell * vals.lift,
                         wmsg=vals.p_cell * vals.msgs)
             .groupby(["type", "strategy"], sort=False)[["wret", "wlift", "wmsg"]].sum()
             .reset_index().rename(columns={"wret": "return", "wlift": "on_time", "wmsg": "msgs"}))
    fixed.to_csv(out / "m1_fixed_strategies.csv", index=False)
    best_fixed = fixed.loc[fixed.groupby("type")["return"].idxmax()]
    mix = fixed[fixed.type.isin(train)].groupby("strategy", sort=False)["return"].mean()
    best_mix = mix.idxmax()
    regret = []
    for btype in TYPES:
        f_t = fixed[fixed.type == btype].set_index("strategy")["return"]
        regret.append({"type": btype, "best_fixed": f_t.idxmax(), "best_fixed_return": f_t.max(),
                       "mix_best": best_mix, "mix_best_return": f_t[best_mix],
                       "regret_of_mix_best": f_t.max() - f_t[best_mix]})
    regret = pd.DataFrame(regret)
    regret.to_csv(out / "m1_fixed_regret.csv", index=False)

    # 4. value of knowing the type
    piv = main.pivot(index="type", columns="policy", values="return").reset_index()
    hier = piv[["type", "Agnostic*", "TypeAware*", "Oracle"]].copy()
    hier["value_of_type"] = hier["TypeAware*"] - hier["Agnostic*"]
    hier["value_of_view"] = hier["Oracle"] - hier["TypeAware*"]
    hier.to_csv(out / "m1_value_of_type.csv", index=False)

    # 5. oracle / type-aware choices, follower row, mediation, MC cross-check
    choice_rows = [{"table": "oracle", "key": str(k), "strategy": s.label} for k, s in oracle_tab.items()]
    choice_rows += [{"table": "type_aware", "key": str(k), "strategy": s.label} for k, s in aware_tab.items()]
    choice_rows += [{"table": "agnostic", "key": str(k), "strategy": s.label} for k, s in agn_tab.items()]
    pd.DataFrame(choice_rows).to_csv(out / "m1_policy_tables.csv", index=False)
    fol = follower_rows(params)
    fol.to_csv(out / "m1_follower.csv", index=False)
    med = pd.DataFrame([mediation_lane(params, t, lambda: LibraryPolicy(B1_STRATEGY)) for t in TYPES])
    med.to_csv(out / "m1_mediation.csv", index=False)
    mc = mc_check(params, factories, cfg["experiments"]["m1"]["mc_check_episodes"])
    mc.to_csv(out / "m1_mc_check.csv", index=False)

    # 6. figures
    plots.heatmap(main, "on_time", out / "m1_on_time.png", "On-time lift rate (exact)")
    plots.heatmap(main, "return", out / "m1_return.png", "Expected return (exact)")
    plots.grouped_bars(hier, ["Agnostic*", "TypeAware*", "Oracle"], out / "m1_value_of_type.png",
                       "Return with increasing knowledge about B", "expected return")

    # 7. console report
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    fmt = {"on_time": "{:.3f}".format, "msgs_per_lift": "{:.3f}".format,
           "A_msgs_per_lift": "{:.3f}".format, "steps_to_lift": "{:.2f}".format,
           "return": "{:.4f}".format}
    print("\n== Scripted policies x teammate types (exact; * = analysis reference) ==")
    print(main.to_string(index=False, formatters=fmt))
    print("\n== Best fixed library strategy per type, and the best one for the T1-T4 mix ==")
    print(regret.to_string(index=False))
    print("\n== Value of knowing B's type / B's view (return) ==")
    print(hier.to_string(index=False))
    print("\n== Follower test ==")
    print(fol.to_string(index=False))
    print("\n== Mediation of lane-vs-L1 first move on B's first corridor ==")
    print(med.to_string(index=False))
    m = mc.merge(main[["policy", "type", "on_time", "return"]], on=["policy", "type"], suffixes=("_mc", "_exact"))
    print("\n== Monte Carlo vs exact ==")
    print(m[["policy", "type", "on_time_mc", "on_time_exact", "return_mc", "return_exact"]].to_string(index=False))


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


def exp_m1_sweep(params: Params, cfg: dict, out: Path) -> None:
    """One-at-a-time sweep: how much is knowing B's type worth, and does T5 differ from T4?"""
    lib = strategy_library()
    train = cfg["experiments"]["train_types"]
    grid = {"v": [0.2, 0.5, 0.8], "rho": [0.5, 0.7, 0.9, 1.0], "p_err": [0.0, 0.3, 0.6],
            "c_msg": [0.05, 0.15, 0.3], "D": [7, 8, 9], "p_move": [0.3, 0.5, 0.7]}
    rows = []
    for name, values in grid.items():
        for val in values:
            p = params.replace(**{name: val})
            kv = knowledge_values(library_values(p, TYPES, lib), train, lib).set_index("type")
            tr = kv.loc[train]
            rows.append({"param": name, "value": val,
                         "agnostic_mean": tr.agnostic.mean(), "type_aware_mean": tr.type_aware.mean(),
                         "oracle_mean": tr.oracle.mean(), "value_of_type_mean": tr.value_of_type.mean(),
                         "value_of_type_max": tr.value_of_type.max(),
                         "argmax_type": tr.value_of_type.idxmax(),
                         "T5_minus_T4_oracle": kv.loc["T5", "oracle"] - kv.loc["T4", "oracle"]})
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(out / "m1_sweep.csv", index=False)
    print(df.to_string(index=False, float_format="{:.4f}".format))


def exp_follower(params: Params, cfg: dict, out: Path) -> None:
    fol = follower_rows(params)
    fol.to_csv(out / "follower.csv", index=False)
    print(fol.to_string(index=False))


EXPERIMENTS = {"M1": exp_m1, "M1_sweep": exp_m1_sweep, "follower": exp_follower}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    params, cfg = load_config(args.config)
    out = Path(args.out or cfg["experiments"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS[args.exp](params, cfg, out)


if __name__ == "__main__":
    main()
