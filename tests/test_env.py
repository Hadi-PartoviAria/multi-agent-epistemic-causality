"""Environment tests required by the spec (section 2) plus basic dynamics."""

from htl.agents.scripted import B1_STRATEGY, LibraryPolicy
from htl.causal import replay, sample_exos
from htl.env import (
    DoAMove, DoMessage, Exo, Obs, Params, RING, run_episode, shortest_path,
)
from htl.teammates import make_teammate

P = Params()
ALWAYS = lambda s, t: True  # noqa: E731


def test_graph_distances():
    assert shortest_path("J", "LB") == ["L1", "L2", "LB"]
    assert shortest_path("J", "RB") == ["R1", "R2", "RB"]
    assert len(["P1", "P2", "P3", "RB"]) == 4 and shortest_path("P1", "RB") == ["P2", "P3", "RB"]
    assert shortest_path("R1", "C") == ["C"]


def test_feasibility_errand_crate_left():
    """Crate at LB with an errand: J,R1,C,R1,J,L1,L2,LB arrives at step 7 and lifts at step 8."""
    exo = Exo(moved=False, b_view=True, cue_correct=True, errand=True, btype="T4")
    tr = replay(P, exo, lambda: LibraryPolicy(B1_STRATEGY), delivery=ALWAYS)
    assert tr.pos_a[:8] == ["J", "R1", "C", "R1", "J", "L1", "L2", "LB"]
    assert tr.success and tr.t_lift == 8


def _correction(step: int):
    exo = Exo(moved=True, b_view=False, cue_correct=True, errand=False, btype="T4")
    return replay(P, exo, lambda: LibraryPolicy(B1_STRATEGY), [DoMessage(step, "crate_R")], ALWAYS)


def test_correction_window():
    """B enters L1 in step 1; a correction sent in step 2 is read at the start of step 3, after
    B's second wrong step, and B lifts at step 8. A resend in step 3 arrives too late."""
    tr = _correction(2)
    assert tr.pos_b[1] == "L1" and tr.pos_b[2] == "L2"          # two wrong steps
    assert tr.belief_b[1] == 0.0 and tr.belief_b[2] == 1.0       # read at the start of step 3
    assert tr.pos_b[3] == "L1" and tr.pos_b[7] == "RB"
    assert tr.success and tr.t_lift == 8
    late = _correction(3)
    assert late.pos_b[3] == "LB" and not late.success
    # the arithmetic behind it: k wrong steps need k back, 3 forward and 1 lift
    assert [k for k in range(5) if 2 * k + 4 <= P.D] == [0, 1, 2]


class _Recorder(LibraryPolicy):
    def reset(self, info):
        super().reset(info)
        self.seen: list[Obs] = []

    def act(self, obs):
        self.seen.append(obs)
        return super().act(obs)


def test_visibility():
    """A sees B's first move; neither robot sees the other once both have left the ring."""
    exo = Exo(moved=True, b_view=False, cue_correct=True, errand=False, btype="T4")
    a = _Recorder(B1_STRATEGY)
    tr = run_episode(P, exo, a, make_teammate("T4", P), delivery=ALWAYS)
    assert a.seen[0].other_pos == "J"
    assert a.seen[1].other_pos == "L1"                            # B's first move seen
    assert tr.pos_a[2] == "R2" and tr.pos_b[2] == "L2"
    assert a.seen[2].other_pos is None                            # both outside the ring
    assert all(o.other_pos is None for o in a.seen[2:])
    for o in a.seen:
        both_in_ring = o.pos in RING and tr.pos_b[o.t - 1] in RING
        assert (o.other_pos is not None) == both_in_ring


def test_pickup_lane_entry_visible():
    exo = Exo(moved=True, b_view=False, cue_correct=True, errand=False, btype="T2")
    tr = replay(P, exo, lambda: LibraryPolicy(B1_STRATEGY), [DoAMove(1, "P1")], ALWAYS)
    assert tr.a_first_corridor == "P1" and tr.b_read_move[:2] == (2, "P1")
    assert tr.success


def test_lift_needs_errand_and_reward():
    exo = Exo(moved=True, b_view=True, cue_correct=True, errand=True, btype="T4")
    tr = replay(P, exo, lambda: LibraryPolicy(B1_STRATEGY), delivery=ALWAYS)
    assert tr.pos_a[2] == "C" and tr.t_lift == 6                  # B waits at RB from step 3
    assert abs(tr.reward - (1 - P.c_step * 2 * 5)) < 1e-12


def test_deterministic_replay():
    for exo in sample_exos(3, P, "T1", 50):
        a = replay(P, exo, lambda: LibraryPolicy(B1_STRATEGY))
        b = replay(P, exo, lambda: LibraryPolicy(B1_STRATEGY))
        assert (a.pos_a, a.pos_b, a.sent, a.reward) == (b.pos_a, b.pos_b, b.sent, b.reward)
