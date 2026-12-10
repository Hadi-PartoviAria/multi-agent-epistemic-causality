"""Teammate types T1..T5, including the follower test."""

import pytest

from htl.agents.scripted import B0_STRATEGY, B1_STRATEGY, LibraryPolicy, Strategy
from htl.causal import replay
from htl.env import DoAMove, DoBBelief, DoMessage, Exo, Params, WAIT

P = Params()
ALWAYS = lambda s, t: True  # noqa: E731


def run(btype, moved, view, errand=False, strategy=B1_STRATEGY, ivs=(), cue_correct=True):
    exo = Exo(moved=moved, b_view=view, cue_correct=cue_correct, errand=errand, btype=btype)
    return replay(P, exo, lambda: LibraryPolicy(strategy), ivs, ALWAYS)


def test_follower():
    """Crate stays at LB, B's view is clear, A walks toward the charger: T2 left, T3 right."""
    assert run("T2", moved=False, view=True, errand=True).b_first_corridor == "L1"
    tr3 = run("T3", moved=False, view=True, errand=True)
    assert tr3.b_first_corridor == "R1"
    assert tr3.belief_b[0] == 0.0          # T3's own belief says LB, but it is not used for routing


@pytest.mark.parametrize("btype", ["T1", "T2", "T3", "T4", "T5"])
def test_clear_view_lift(btype):
    tr = run(btype, moved=True, view=True)
    assert tr.success


def test_blocked_prior_and_tie():
    tr = run("T4", moved=True, view=False)
    assert tr.belief_b[0] == P.p_move and tr.b_first_corridor == "L1"


def test_t1_asks_and_waits():
    tr = run("T1", moved=True, view=False)
    assert tr.act_b[:2] == [WAIT, WAIT] and (1, "B", "ask", True) in tr.sent
    assert tr.b_first_corridor == "L1" and not tr.success           # B1 never answers
    ans = run("T1", moved=True, view=False, strategy=Strategy(answer_ask=True))
    assert ans.b_first_corridor == "R1" and ans.success and ans.pos_b[3] == "R1"
    early = run("T1", moved=True, view=False, strategy=B0_STRATEGY)  # report read at step 2
    assert early.act_b[0] == WAIT and early.act_b[1] == "R1"
    clear = run("T1", moved=True, view=True)
    assert clear.msgs_b == 0 and clear.act_b[0] == "R1"


def test_t2_reads_corridor():
    tr = run("T2", moved=True, view=False)
    assert tr.act_b[0] == WAIT
    assert tr.belief_b[1] == pytest.approx(0.5 / (0.5 + 0.5 * P.p_err))
    assert tr.b_first_corridor == "R1" and tr.success
    lane = run("T2", moved=True, view=False, strategy=Strategy(route="lane"))
    assert lane.belief_b[1] == 1.0
    amb = run("T2", moved=False, view=False, errand=True)           # errand ambiguity
    assert amb.b_first_corridor == "R1" and not amb.success


def test_t3_ignores_messages():
    tr = run("T3", moved=False, view=True, errand=True, ivs=[DoMessage(1, "crate_L")])
    assert tr.belief_b[1] == 0.0 and tr.b_first_corridor == "R1"


def test_t4_silence():
    tr = run("T4", moved=True, view=False)
    assert tr.belief_b[0] == 0.5 and tr.belief_b[1] == 0.0
    rep = run("T4", moved=True, view=False, strategy=B0_STRATEGY)
    assert rep.belief_b[1] == 1.0 and rep.success


def test_t5_two_unambiguous_signals():
    # message + plain R1 entry: the corridor entry is ambiguous and does not count -> no switch
    tr = run("T5", moved=True, view=False, strategy=B0_STRATEGY)
    assert 0.5 < tr.belief_b[1] < 1.0                               # belief moves (partial trust)
    assert tr.pos_b[2] == "L2" and not tr.success
    # message + lane entry: two unambiguous signals, switch at step 2
    tr2 = run("T5", moved=True, view=False, strategy=Strategy(route="lane", report_R="always"))
    assert tr2.pos_b[2] == "J" and tr2.success
    # two messages (steps 1 and 2) also switch
    tr3 = run("T5", moved=True, view=False, strategy=B0_STRATEGY, ivs=[DoMessage(2, "crate_R")])
    assert tr3.pos_b[3] == "L1" and tr3.success


def test_do_belief():
    tr = run("T2", moved=True, view=False, ivs=[DoBBelief(0.0)])
    assert tr.b_first_corridor == "L1"
    tr3 = run("T3", moved=True, view=False, ivs=[DoBBelief(0.0)])
    assert tr3.b_first_corridor == "R1"                              # belief never drives T3
