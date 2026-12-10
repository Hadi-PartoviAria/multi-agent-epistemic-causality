"""Single entry point: ``python -m htl.experiments.run --exp <name> [--config configs/default.yaml]``.

Results go to ``<out_dir>/<regime>/`` (``regime`` is set in the config).

* ``M1``: exact evaluation of scripted A policies (B0, B1, B2, B2+ask, library oracle, DP oracle)
  and DP references against T1..T5; library analysis; follower row; mediation; MC cross-check.
* ``H0``: value of knowing B's type across v, rho and p_err (exact, by DP).
* ``follower``: the follower test as an experiment row.
* ``H2_rough``: rough transfer test (milestone 2, few seeds).
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from ..agents.scripted import B1_STRATEGY, LibraryPolicy, scripted_factories, strategy_library
from ..causal import exact_cell_table, mediation_lane, replay, sample_exos
from ..env import AInfo, Exo, Params
from ..planner import PlannerPool, dp_agnostic, dp_oracle, dp_type_aware, root_node
from ..teammates import TYPES
from . import plots
from .library import best_table, library_values
from .metrics import summarize


def load_config(path: str) -> tuple[Params, dict]:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    return Params.from_dict(cfg), cfg


# --------------------------------------------------------------------------- DP knowledge values


def dp_knowledge_values(params: Params, types: list[str], all_types=TYPES) -> dict:
    """Exact optimal returns from DP root values:
    agnostic (uniform prior over ``types``, no type knowledge), type-aware (knows the type) and
    oracle (knows type and view). Agnostic is the mixture value over ``types``."""
    pool = PlannerPool(params)
    pm, pe = params.p_move, params.p_err
    agn = 0.0
    known = {t: 0.0 for t in all_types}
    orc = {t: 0.0 for t in all_types}
    uniform = {t: 1.0 / len(types) for t in types}
    for moved, errand in itertools.product((True, False), repeat=2):
        p_me = (pm if moved else 1 - pm) * (pe if errand else 1 - pe)
        if p_me == 0:
            continue
        planner = pool.get(moved, errand)
        for cue in (True, False):
            p_cue = params.v * (params.q if cue else 1 - params.q) + \
                (1 - params.v) * ((1 - params.q) if cue else params.q)
            info = AInfo(moved, errand, cue, params)
            w = p_me * p_cue
            agn += w * planner.value(root_node(params, info, uniform))[0]
            for t in all_types:
                known[t] += w * planner.value(root_node(params, info, {t: 1.0}))[0]
        for view in (True, False):
            p_v = params.v if view else 1 - params.v
            for cue in (True, False):
                p_c = params.q if cue == view else 1 - params.q
                info = AInfo(moved, errand, cue, params)
                for t in all_types:
                    orc[t] += p_me * p_v * p_c * planner.value(root_node(params, info, {t: 1.0}, view))[0]
    return {"agnostic_mix": agn, "known": known, "oracle": orc}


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
        for name in ("B0", "B2+ask"):
            trs = [(1.0, e, replay(params, e, factories[name])) for e in exos]
            rows.append({"policy": name, "type": btype, **summarize(trs)})
    return pd.DataFrame(rows)


def exp_m1(params: Params, cfg: dict, out: Path) -> None:
    lib = strategy_library()
    train = cfg["experiments"]["train_types"]

    vals = library_values(params, TYPES, lib)
    vals.to_csv(out / "m1_library_cells.csv", index=False)
    lib_oracle_tab = best_table(vals, ["type", "moved", "errand", "view", "cue"], lib)

    pool = PlannerPool(params)
    factories = scripted_factories(params, lib_oracle_tab)
    factories["Oracle"] = lambda: dp_oracle(pool)
    factories["TypeAwareDP*"] = lambda: dp_type_aware(pool)
    factories["AgnosticDP*"] = lambda: dp_agnostic(pool, train)
    rows = []
    for name, f in factories.items():
        for btype in TYPES:
            rows.append({"policy": name, "type": btype, **summarize(exact_cell_table(params, btype, f))})
    main = pd.DataFrame(rows)
    main.to_csv(out / "m1_scripted.csv", index=False)

    fixed = (vals.assign(wret=vals.p_cell * vals.ret, wlift=vals.p_cell * vals.lift,
                         wmsg=vals.p_cell * vals.msgs)
             .groupby(["type", "strategy"], sort=False)[["wret", "wlift", "wmsg"]].sum()
             .reset_index().rename(columns={"wret": "return", "wlift": "on_time", "wmsg": "msgs"}))
    fixed.to_csv(out / "m1_fixed_strategies.csv", index=False)
    best_fixed = fixed.loc[fixed.groupby("type", sort=False)["return"].idxmax(), ["type", "strategy", "return"]]
    best_fixed.to_csv(out / "m1_best_fixed.csv", index=False)

    piv = main.pivot(index="type", columns="policy", values="return").reset_index()
    hier = piv[["type", "AgnosticDP*", "TypeAwareDP*", "Oracle"]].copy()
    hier["value_of_type"] = hier["TypeAwareDP*"] - hier["AgnosticDP*"]
    hier["value_of_view"] = hier["Oracle"] - hier["TypeAwareDP*"]
    hier.to_csv(out / "m1_value_of_type.csv", index=False)

    fol = follower_rows(params)
    fol.to_csv(out / "m1_follower.csv", index=False)
    med = pd.DataFrame([mediation_lane(params, t, lambda: LibraryPolicy(B1_STRATEGY)) for t in TYPES])
    med.to_csv(out / "m1_mediation.csv", index=False)
    mc = mc_check(params, factories, cfg["experiments"]["m1"]["mc_check_episodes"])
    mc.to_csv(out / "m1_mc_check.csv", index=False)

    regime = cfg.get("regime", "")
    plots.heatmap(main, "on_time", out / "m1_on_time.png", f"On-time lift rate, exact ({regime} regime)")
    plots.heatmap(main, "return", out / "m1_return.png", f"Expected return, exact ({regime} regime)")
    plots.grouped_bars(hier, ["AgnosticDP*", "TypeAwareDP*", "Oracle"], out / "m1_value_of_type.png",
                       f"Optimal return with increasing knowledge about B ({regime} regime)", "expected return")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    fmt = {"on_time": "{:.3f}".format, "msgs_per_lift": "{:.3f}".format,
           "A_msgs_per_lift": "{:.3f}".format, "steps_to_lift": "{:.2f}".format,
           "return": "{:.4f}".format}
    print(f"\n== [{regime}] Scripted policies x teammate types (exact; * = analysis reference) ==")
    print(main.to_string(index=False, formatters=fmt))
    print("\n== Best fixed library strategy per type ==")
    print(best_fixed.to_string(index=False))
    print("\n== Value of knowing B's type / B's view (exact optimal return, DP) ==")
    print(hier.to_string(index=False))
    print("\n== Follower test ==")
    print(fol.to_string(index=False))
    print("\n== Mediation of lane-vs-L1 first move on B's first corridor ==")
    print(med.to_string(index=False))
    m = mc.merge(main[["policy", "type", "on_time", "return"]], on=["policy", "type"], suffixes=("_mc", "_exact"))
    print("\n== Monte Carlo vs exact ==")
    print(m[["policy", "type", "on_time_mc", "on_time_exact", "return_mc", "return_exact"]].to_string(index=False))


# --------------------------------------------------------------------------- H0


def exp_h0(params: Params, cfg: dict, out: Path) -> None:
    """Value of knowing the type (exact, DP) across the v x rho x p_err grid."""
    g = cfg["experiments"]["h0_grid"]
    train = cfg["experiments"]["train_types"]
    rows = []
    for v, rho, pe in itertools.product(g["v"], g["rho"], g["p_err"]):
        p = params.replace(v=v, rho=rho, p_err=pe)
        kv = dp_knowledge_values(p, train)
        known_mix = sum(kv["known"][t] for t in train) / len(train)
        oracle_mix = sum(kv["oracle"][t] for t in train) / len(train)
        row = {"v": v, "rho": rho, "p_err": pe, "agnostic": kv["agnostic_mix"],
               "type_aware": known_mix, "oracle": oracle_mix,
               "value_of_type": known_mix - kv["agnostic_mix"], "value_of_view": oracle_mix - known_mix}
        row.update({f"aware_{t}": kv["known"][t] for t in TYPES})
        rows.append(row)
        print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()
               if k in ("v", "rho", "p_err", "agnostic", "type_aware", "oracle", "value_of_type")}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "h0_value_of_type.csv", index=False)
    for pe in g["p_err"]:
        sub = df[df.p_err == pe].sort_values(["v", "rho"], ascending=[False, True])
        plots.heatmap(sub, "value_of_type", out / f"h0_value_of_type_perr{pe}.png",
                      f"H0: value of knowing B's type (return), p_err = {pe}",
                      index="v", columns="rho", xlabel="rho (radio delivery)", ylabel="v (B sees transfer)")
    print(df[["v", "rho", "p_err", "agnostic", "type_aware", "oracle", "value_of_type", "value_of_view"]]
          .to_string(index=False, float_format="{:.4f}".format))


def exp_follower(params: Params, cfg: dict, out: Path) -> None:
    fol = follower_rows(params)
    fol.to_csv(out / "follower.csv", index=False)
    print(fol.to_string(index=False))


EXPERIMENTS: dict[str, Callable] = {"M1": exp_m1, "H0": exp_h0, "follower": exp_follower}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None)
    args, _rest = ap.parse_known_args()   # experiment-specific flags are read by the experiment
    from .m2 import M2_EXPERIMENTS
    EXPERIMENTS.update(M2_EXPERIMENTS)
    if args.exp not in EXPERIMENTS:
        raise SystemExit(f"unknown experiment {args.exp}; choose from {sorted(EXPERIMENTS)}")
    params, cfg = load_config(args.config)
    out = Path(args.out or cfg["experiments"]["out_dir"]) / cfg.get("regime", "default")
    out.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS[args.exp](params, cfg, out)


if __name__ == "__main__":
    main()
