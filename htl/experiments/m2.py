"""Milestone-2 experiments. ``H2_rough``: train at the main regime on T1..T4, then test without
retraining on the transfer grid (one parameter changed at a time) and on T5.

    python -m htl.experiments.run --exp H2_rough [--workers 8] [--smoke] [--reuse-models]

Every agent plays identical sessions (common random numbers: the session seed depends only on
(seed, type, session index)). The planners of Ours-MB, B4 and AgnosticDP keep the *training*
parameters; the Oracle reference plans with the true test parameters and knows B's type and view.

Fidelity settings (config ``experiments.planner`` / ``experiments.b4``) default to the full,
exact versions; the reduced options exist only for small machines and the ``--smoke`` check.
"""

from __future__ import annotations

import multiprocessing as mp
import pickle
import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from ..agents.action_predictor import ActionPredictorAgent, train_predictor
from ..agents.model_based import ModelBasedAgent
from ..agents.q_learning import QPolicy, tune_and_train_q
from ..agents.scripted import b0_always_message, b2_threshold_ask
from ..env import Params
from ..planner import PlannerPool, dp_oracle
from ..session import StaticAgent, run_session, session_seed
from . import plots
from .metrics import mean_ci


_G: dict = {}   # models shared with worker processes (inherited through fork)

SMOKE = {"seeds": 1, "sessions_per_type": 1, "N": 5, "b4_episodes": 3000, "b3_episodes": 20000,
         "b4_state": "summary", "b4_min_prob": 0.02}


def conditions(params: Params, cfg: dict) -> dict[str, tuple[Params, list[str]]]:
    """Name -> (environment params, teammate types)."""
    train = cfg["experiments"]["train_types"]
    out = {"main": (params, train)}
    for name, values in cfg["experiments"]["transfer"].items():
        for val in values:
            out[f"{name}={val}"] = (params.replace(**{name: val}), train)
    for t in cfg["experiments"]["test_types"]:
        out[t] = (params, [t])
    return out


def make_agent(name: str, train_params: Params, env_params: Params, cfg: dict):
    ex = cfg["experiments"]
    train = ex["train_types"]
    pl = ex.get("planner", {})
    kd, mm = pl.get("key_decimals", 10), pl.get("max_memo")
    if name == "Ours-MB":
        return ModelBasedAgent(train_params, train, ex.get("posterior_eps", 0.02), key_decimals=kd, max_memo=mm)
    if name == "AgnosticDP":
        return ModelBasedAgent(train_params, train, name="AgnosticDP", learn=False, key_decimals=kd, max_memo=mm)
    if name == "B4":
        return ActionPredictorAgent(train_params, _G["b4_table"], key_decimals=kd, max_memo=mm)
    if name == "B3":
        q = _G["b3_q"]
        return StaticAgent("B3", lambda: QPolicy(q, train_params))
    if name == "Oracle":
        pool = PlannerPool(env_params)
        return StaticAgent("Oracle", lambda: dp_oracle(pool))
    if name == "B0":
        return StaticAgent("B0", b0_always_message)
    if name == "B2+ask":
        return StaticAgent("B2+ask", b2_threshold_ask)
    raise KeyError(name)


def _job(args: tuple) -> list[dict]:
    agent_name, cond, env_params, types, train_params, cfg, seeds, n_sess, N, ckpt_dir = args
    ckpt = Path(ckpt_dir) / f"{agent_name}__{cond}.csv"
    if ckpt.exists():                      # finished in an earlier (interrupted) run
        print(f"  skip {agent_name:10s} {cond:10s} (checkpoint)", flush=True)
        return pd.read_csv(ckpt).to_dict("records")
    agent = make_agent(agent_name, train_params, env_params, cfg)
    rows = []
    t0 = time.time()
    for seed in range(seeds):
        for btype in types:
            for k in range(n_sess):
                for r in run_session(env_params, btype, N, agent, session_seed(seed, btype, k)):
                    rows.append({"agent": agent_name, "condition": cond, "seed": seed, "type": btype,
                                 "session": k, "episode": r.episode, "success": r.success,
                                 "reward": r.reward, "msgs": r.msgs, "p_true_type": r.p_true_type})
    tmp = ckpt.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.rename(ckpt)                       # atomic: a checkpoint is either complete or absent
    print(f"  done {agent_name:10s} {cond:10s} {time.time() - t0:7.1f}s", flush=True)
    return rows


def train_models(train_params: Params, cfg: dict, out: Path, smoke: bool, reuse: bool) -> dict:
    ex = cfg["experiments"]
    tr = ex["training"]
    b4cfg = ex.get("b4", {})
    n_b4 = SMOKE["b4_episodes"] if smoke else tr["b4_episodes"]
    n_b3 = SMOKE["b3_episodes"] if smoke else tr["b3_episodes"]
    state = SMOKE["b4_state"] if smoke else b4cfg.get("state", "full")
    min_prob = SMOKE["b4_min_prob"] if smoke else b4cfg.get("min_prob", 0.0)
    mdir = out / ("models_smoke" if smoke else "models")
    mdir.mkdir(parents=True, exist_ok=True)
    path = mdir / "trained.pkl"
    if reuse and path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    t0 = time.time()
    table, k_scores = train_predictor(train_params, ex["train_types"], n_b4, seed=0, state=state,
                                      min_prob=min_prob)
    t1 = time.time()
    q, q_info = tune_and_train_q(train_params, ex["train_types"], n_b3, seed=0)
    t2 = time.time()
    models = {"b4_table": table, "b3_q": q,
              "info": {"b4_episodes": n_b4, "b4_state": state, "b4_min_prob": min_prob,
                       "b4_k_scores": k_scores, "b4_k_min": table.k_min, "b4_keys": len(table.counts),
                       "b4_train_s": t1 - t0, "b3_episodes": n_b3, **q_info, "b3_train_s": t2 - t1}}
    with open(path, "wb") as fh:
        pickle.dump(models, fh)
    return models


def summarize_h2(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (agent, condition): mean +- 95% CI over seeds of on-time rate and return, and the
    transfer drop (main minus condition), paired per seed."""
    per_seed = (df.groupby(["agent", "condition", "seed"])
                .agg(on_time=("success", "mean"), ret=("reward", "mean"), msgs=("msgs", "mean"))
                .reset_index())
    main = per_seed[per_seed.condition == "main"].set_index(["agent", "seed"])
    rows, drops = [], []
    for (agent, cond), g in per_seed.groupby(["agent", "condition"], sort=False):
        m_on, ci_on = mean_ci(g.on_time)
        m_r, ci_r = mean_ci(g.ret)
        rows.append({"agent": agent, "condition": cond, "on_time": m_on, "on_time_ci": ci_on,
                     "return": m_r, "return_ci": ci_r, "msgs_per_ep": g.msgs.mean(), "seeds": len(g)})
        if cond != "main":
            d_on = [main.loc[(agent, s), "on_time"] - x for s, x in zip(g.seed, g.on_time)]
            d_r = [main.loc[(agent, s), "ret"] - x for s, x in zip(g.seed, g.ret)]
            (a, b), (c, d) = mean_ci(d_on), mean_ci(d_r)
            drops.append({"agent": agent, "condition": cond, "drop_on_time": a, "drop_on_time_ci": b,
                          "drop_return": c, "drop_return_ci": d})
    return pd.DataFrame(rows), pd.DataFrame(drops)


def exp_h2_rough(params: Params, cfg: dict, out: Path, workers: int = 1, smoke: bool = False,
                 reuse: bool = False, agents: Optional[list[str]] = None) -> None:
    ex = cfg["experiments"]
    h2 = ex["h2_rough"]
    seeds = SMOKE["seeds"] if smoke else h2["seeds"]
    n_sess = SMOKE["sessions_per_type"] if smoke else h2["sessions_per_type"]
    N = SMOKE["N"] if smoke else h2["N"]
    agents = agents or ["Ours-MB", "B4", "B3", "AgnosticDP", "Oracle", "B0", "B2+ask"]
    tag = "h2_rough_smoke" if smoke else "h2_rough"

    print(f"training B4 and B3 at the main regime{' (smoke)' if smoke else ''} ...", flush=True)
    models = train_models(params, cfg, out, smoke, reuse)
    _G.update(models)
    print("  ", {k: v for k, v in models["info"].items()}, flush=True)

    conds = conditions(params, cfg)
    ckpt_dir = out / f"{tag}_jobs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(a, c, ep, types, params, cfg, seeds, n_sess, N, str(ckpt_dir))
            for a in agents for c, (ep, types) in conds.items()]
    print(f"{len(jobs)} jobs ({len(agents)} agents x {len(conds)} conditions), "
          f"{seeds} seeds x {n_sess} sessions x N={N}, workers={workers}", flush=True)
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.map(_job, jobs, chunksize=1)
    else:
        parts = [_job(j) for j in jobs]
    df = pd.DataFrame([r for p in parts for r in p])
    df.to_csv(out / f"{tag}_episodes.csv", index=False)
    summ, drops = summarize_h2(df)
    summ.to_csv(out / f"{tag}_summary.csv", index=False)
    drops.to_csv(out / f"{tag}_drops.csv", index=False)
    with open(out / f"{tag}_models_info.txt", "w") as fh:
        fh.write(repr(models["info"]))

    pd.set_option("display.width", 220)
    print("\n== H2 (rough): on-time rate and return per condition, mean +- 95% CI over seeds ==")
    print(summ.to_string(index=False, float_format="{:.3f}".format))
    print("\n== H2 (rough): transfer drop = main - condition (paired per seed) ==")
    print(drops.to_string(index=False, float_format="{:.3f}".format))
    focus = drops[drops.agent.isin(["Ours-MB", "B4", "B3", "AgnosticDP"])]
    if len(focus):
        plots.drop_bars(focus, out / f"{tag}_drop_on_time.png", "drop_on_time",
                        "H2 (rough): drop in on-time rate vs main regime (lower is better)")


def _h2_entry(params: Params, cfg: dict, out: Path) -> None:
    import sys
    argv = sys.argv
    workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 1
    agents = argv[argv.index("--agents") + 1].split(",") if "--agents" in argv else None
    exp_h2_rough(params, cfg, out, workers, "--smoke" in argv, "--reuse-models" in argv, agents)


M2_EXPERIMENTS = {"H2_rough": _h2_entry}
