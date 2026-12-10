"""Causal layer: exact enumeration, replay, decision, mediation and attribution queries."""

import pytest

from htl.agents.scripted import B0_STRATEGY, B1_STRATEGY, LibraryPolicy, Strategy
from htl.causal import (
    DoMessage, attribute_failure, decision_value, exact_cell_table, exact_outcomes, exo_cells,
    mediation_lane, posterior_worlds, replay, sample_exos,
)
from htl.env import Exo, Params
from htl.experiments.metrics import summarize

P = Params()
b0 = lambda: LibraryPolicy(B0_STRATEGY)  # noqa: E731
b1 = lambda: LibraryPolicy(B1_STRATEGY)  # noqa: E731
full = lambda: LibraryPolicy(Strategy(report_R="always", report_L="always", answer_ask=True, correct=True))  # noqa: E731


def test_cells_and_deliveries_sum_to_one():
    assert sum(p for p, _ in exo_cells(P, "T1")) == pytest.approx(1.0)
    for btype in ("T1", "T4"):
        rows = exact_cell_table(P, btype, full)
        assert sum(w for w, _, _ in rows) == pytest.approx(1.0)
    exo = Exo(True, False, True, False, "T1")
    assert len(exact_outcomes(P.replace(rho=1.0), exo, full)) == 1


def test_exact_matches_known_values():
    # T4 + B0 fails only when moved, view blocked and the single report is lost
    s = summarize(exact_cell_table(P, "T4", b0))
    assert s["on_time"] == pytest.approx(1 - P.p_move * (1 - P.v) * (1 - P.rho))
    # T2 + B1 fails only on errand ambiguity
    s2 = summarize(exact_cell_table(P, "T2", b1))
    assert s2["on_time"] == pytest.approx(1 - (1 - P.p_move) * (1 - P.v) * P.p_err)


def test_monte_carlo_agrees_with_exact():
    exos = sample_exos(11, P, "T1", 6000)
    mc = summarize([(1.0, e, replay(P, e, full)) for e in exos])
    ex = summarize(exact_cell_table(P, "T1", full))
    assert abs(mc["on_time"] - ex["on_time"]) < 0.01
    assert abs(mc["return"] - ex["return"]) < 0.02


def test_counterfactual_replay_of_lost_message():
    exos = [e for e in sample_exos(5, P, "T4", 4000)
            if e.moved and not e.b_view and not e.delivered("A", 1, P.rho)]
    assert exos
    exo = exos[0]
    tr = replay(P, exo, b0)
    assert not tr.success and tr.sent[0][3] is False
    assert attribute_failure(P, exo, b0, tr) == "lost_message"
    # same exogenous draws, report moved to step 2 instead: delivered iff u < rho at step 2
    cf = replay(P, exo, b1, [DoMessage(2, "crate_R")])
    assert cf.success == exo.delivered("A", 2, P.rho)


def test_attribution_labels():
    exo = Exo(moved=False, b_view=False, cue_correct=True, errand=True, btype="T2")
    assert attribute_failure(P, exo, b1) == "errand_ambiguity"
    exo3 = Exo(moved=False, b_view=True, cue_correct=True, errand=True, btype="T3")
    assert attribute_failure(P, exo3, b1) == "errand_ambiguity"
    stale = Exo(moved=True, b_view=False, cue_correct=True, errand=False, btype="T4")
    assert attribute_failure(P, stale, b1) == "stale_belief"
    # T2 misreads a plain R1 entry when it believes A always uses the lane (lambda = 1)
    p_l = P.replace(lane_lambda=1.0)
    mis = Exo(moved=True, b_view=False, cue_correct=True, errand=False, btype="T2")
    assert not replay(p_l, mis, b1).success
    assert attribute_failure(p_l, mis, b1) == "misread_move"


def test_decision_value():
    worlds = [(1.0, Exo(moved=True, b_view=False, cue_correct=True, errand=False, btype="T4"))]
    val = decision_value(P, worlds, b1, {"msg1": [DoMessage(1, "crate_R")],
                                          "msg3": [DoMessage(3, "crate_R")]},
                         {"msg1": P.c_msg, "msg3": P.c_msg})
    assert val["msg1"] == pytest.approx(P.rho - P.c_msg)
    assert val["msg3"] == pytest.approx(-P.c_msg)                  # too late (k = 3)
    w = posterior_worlds(P, True, False, cue=False, type_posterior={"T1": 0.5, "T4": 0.5})
    assert sum(p for p, _ in w) == pytest.approx(1.0)
    assert sum(p for p, x in w if not x.b_view) == pytest.approx(0.9)


def test_mediation_t2_indirect_t3_direct():
    m2 = mediation_lane(P, "T2", b1)
    assert (m2["TE"], m2["NDE"], m2["NIE"]) == (1.0, 0.0, 1.0)
    m3 = mediation_lane(P, "T3", b1)
    assert (m3["TE"], m3["NDE"], m3["NIE"]) == (1.0, 1.0, 0.0)
