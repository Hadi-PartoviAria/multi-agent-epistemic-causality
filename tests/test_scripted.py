"""Scripted A policies: plans, B2's threshold rule, and the oracle bound."""

import pytest

from htl.agents.scripted import (
    B1_STRATEGY, LibraryPolicy, a_plan, b2_threshold, b2_threshold_ask, library_oracle_policy,
    scripted_factories,
    strategy_library,
)
from htl.causal import exact_cell_table, replay
from htl.env import Exo, Params
from htl.experiments.metrics import summarize
from htl.experiments.library import best_table, library_values

P = Params()
ALWAYS = lambda s, t: True  # noqa: E731


def test_plans_meet_deadline():
    for moved in (True, False):
        for errand in (True, False):
            for route in ("short", "lane"):
                for wait in (0, 1):
                    assert len(a_plan(moved, errand, route, wait, P.D)) + 1 <= P.D
    assert a_plan(True, True, "lane", 0, P.D)[:2] == ["P1", "J"]
    assert len(strategy_library()) == 144


def test_b2_threshold():
    p = Params(v=0.5, rho=0.9)                                   # easy regime numbers

    def first_msg(btype, cue_correct, policy):
        exo = Exo(moved=True, b_view=False, cue_correct=cue_correct, errand=False, btype=btype)
        tr = replay(p, exo, policy, delivery=ALWAYS)
        return [(t, m) for t, s, m, _ in tr.sent if s == "A"]
    for pol in (b2_threshold, b2_threshold_ask):
        assert first_msg("T4", True, pol) == [(1, "crate_R")]     # cue says blocked: 0.9 > 0.15
        assert first_msg("T4", False, pol) == []                   # cue says clear: 0.1 < 0.15
    assert first_msg("T1", False, b2_threshold_ask) == [(2, "crate_R")]   # T1's ask reveals it
    assert first_msg("T1", False, b2_threshold) == []                     # literal rule: cue only


def test_oracle_dominates_baselines():
    lib = strategy_library()
    vals = library_values(P, ("T1", "T4"), lib)
    table = best_table(vals, ["type", "moved", "errand", "view", "cue"], lib)
    f = scripted_factories(P, table)
    for btype in ("T1", "T4"):
        r = {n: summarize(exact_cell_table(P, btype, fac))["return"] for n, fac in f.items()}
        assert r["LibraryOracle"] >= max(r["B0"], r["B1"], r["B2"], r["B2+ask"]) - 1e-12
        assert library_oracle_policy(table).uses_privileged
