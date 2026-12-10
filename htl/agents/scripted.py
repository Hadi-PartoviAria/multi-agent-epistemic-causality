"""Scripted A policies: a parameterized strategy library, baselines B0/B1/B2 and the oracle.

A ``Strategy`` combines A's epistemic actions (spec section 7):

* ``route``: ``short`` (plain right corridor when the crate is at RB) or ``lane`` (pickup lane;
  with an errand A only steps into P1 and back, since the full lane plus the errand misses D);
* ``wait``: steps A lingers at J before leaving, to watch B leave the junction;
* ``report_R``: send ``crate_R`` in step 1 after a transfer: never / cue (only if the cue says
  B's view was blocked) / always;
* ``report_L``: send ``crate_L`` in step 1 when nothing moved but A has an errand (A's walk to
  the charger would otherwise look like a transfer): never / cue / always;
* ``answer_ask``: answer B's ``ask`` with the truth (once);
* ``correct``: if A sees B enter the corridor of the wrong bay, send one correction.

A sends at most one message per step; priority is report, then answer, then correction.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Optional

from ..env import LIFT, WAIT, AInfo, Obs, Params, shortest_path

GATES = ("never", "cue", "always")


@dataclass(frozen=True)
class Strategy:
    route: str = "short"
    wait: int = 0
    report_R: str = "never"
    report_L: str = "never"
    answer_ask: bool = False
    correct: bool = False

    @property
    def label(self) -> str:
        parts = [self.route]
        if self.wait:
            parts.append(f"wait{self.wait}")
        if self.report_R != "never":
            parts.append(f"R:{self.report_R}")
        if self.report_L != "never":
            parts.append(f"L:{self.report_L}")
        if self.answer_ask:
            parts.append("ans")
        if self.correct:
            parts.append("corr")
        return "+".join(parts)


def strategy_library() -> list[Strategy]:
    """All 144 combinations of A's epistemic options."""
    return [
        Strategy(r, w, rr, rl, a, c)
        for r, w, rr, rl, a, c in itertools.product(
            ("short", "lane"), (0, 1), GATES, GATES, (False, True), (False, True))
    ]


def a_plan(moved: bool, errand: bool, route: str, wait: int, D: int) -> list[str]:
    """A's action sequence from J (nodes to move to, or WAIT). The lift follows the plan."""
    if moved:
        if route == "lane":
            plan = ["P1", "P2", "P3", "RB"] if not errand else ["P1", "J", "R1", "C", "R1", "R2", "RB"]
        else:
            plan = ["R1", "R2", "RB"] if not errand else ["R1", "C", "R1", "R2", "RB"]
    else:
        plan = ["L1", "L2", "LB"] if not errand else ["R1", "C", "R1", "J", "L1", "L2", "LB"]
    if wait and len(plan) + wait + 1 <= D:
        plan = [WAIT] * wait + plan
    return plan


class LibraryPolicy:
    """Executes one ``Strategy``. Re-plans by shortest path if an intervention moved A."""

    uses_privileged = False

    def __init__(self, strategy: Strategy = Strategy()) -> None:
        self.strategy = strategy

    def reset(self, info: AInfo) -> None:
        s = self.strategy
        self.info = info
        self.plan = a_plan(info.moved, info.errand, s.route, s.wait, info.params.D)
        self.expected = "J"
        self.visited_c = False
        self.answered = False
        self.corrected = False
        self.crate_bay = "RB" if info.moved else "LB"
        self.content = "crate_R" if info.moved else "crate_L"

    # -- messages ------------------------------------------------------------------------
    def _gate(self, mode: str) -> bool:
        return mode == "always" or (mode == "cue" and not self.info.cue)

    def b_on_wrong_side(self, obs: Obs) -> bool:
        if obs.other_pos is None:
            return False
        return obs.other_pos == "L1" if self.info.moved else obs.other_pos in ("R1", "P1")

    def message(self, obs: Obs) -> Optional[str]:
        s, info = self.strategy, self.info
        if obs.t == 1:
            if info.moved and self._gate(s.report_R):
                return self.content
            if not info.moved and info.errand and self._gate(s.report_L):
                return self.content
        if s.answer_ask and not self.answered and "ask" in obs.inbox:
            self.answered = True
            return self.content
        if s.correct and not self.corrected and self.b_on_wrong_side(obs):
            self.corrected = True
            return self.content
        return None

    # -- movement ------------------------------------------------------------------------
    def move(self, obs: Obs) -> str:
        if obs.pos == "C":
            self.visited_c = True
        if obs.pos != self.expected:          # an intervention moved A: re-plan
            goals = ([] if (self.visited_c or not self.info.errand) else ["C"]) + [self.crate_bay]
            plan, here = [], obs.pos
            for g in goals:
                plan += shortest_path(here, g)
                here = g
            self.plan = plan
        if self.plan:
            a = self.plan.pop(0)
            self.expected = obs.pos if a == WAIT else a
            return a
        self.expected = obs.pos
        return LIFT if obs.pos == self.crate_bay else WAIT

    def act(self, obs: Obs) -> tuple[str, Optional[str]]:
        msg = self.message(obs)
        return self.move(obs), msg


# --------------------------------------------------------------------------- baselines

B0_STRATEGY = Strategy(report_R="always")
B1_STRATEGY = Strategy()


def b0_always_message() -> LibraryPolicy:
    """B0: shortest path, sends crate_R in step 1 after every transfer."""
    return LibraryPolicy(B0_STRATEGY)


def b1_never_message() -> LibraryPolicy:
    """B1: shortest path, no messages."""
    return LibraryPolicy(B1_STRATEGY)


class ThresholdPolicy(LibraryPolicy):
    """B2: shortest path; sends crate_R (once) as soon as
    P(B missed the transfer | evidence) * P(failure without a message) > c_msg,
    with the true parameters and T1 assumed. Under T1 a blocked B fails without a message
    whenever the crate moved, so P(failure without a message) is 1 then.

    ``use_ask=False`` (B2, the spec's literal rule): the evidence is the cue only, so the rule
    can only fire in step 1. ``use_ask=True`` (B2+ask): from step 2 on the evidence also
    includes whether T1's ``ask`` (sent in step 1 iff its view was blocked) arrived."""

    def __init__(self, use_ask: bool = False) -> None:
        super().__init__(Strategy())
        self.use_ask = use_ask

    def reset(self, info: AInfo) -> None:
        super().reset(info)
        self.sent = False
        self.asked = False

    def p_missed(self, obs: Obs) -> float:
        p = self.info.params
        lb, lc = 1.0 - p.v, p.v                       # prior: blocked / clear
        cue_clear = self.info.cue
        lb *= (1.0 - p.q) if cue_clear else p.q
        lc *= p.q if cue_clear else (1.0 - p.q)
        if not self.use_ask:
            return lb / (lb + lc)
        if self.asked:
            return 1.0
        if obs.t >= 2:                                # no ask arrived (T1 asks iff blocked)
            lb *= 1.0 - p.rho
        return lb / (lb + lc)

    def message(self, obs: Obs) -> Optional[str]:
        if "ask" in obs.inbox:
            self.asked = True
        if self.sent or not self.info.moved:
            return None
        if self.p_missed(obs) * 1.0 > self.info.params.c_msg:
            self.sent = True
            return "crate_R"
        return None


def b2_threshold() -> ThresholdPolicy:
    """B2 as specified: cue only."""
    return ThresholdPolicy(use_ask=False)


def b2_threshold_ask() -> ThresholdPolicy:
    """B2+ask: cue plus T1's ask as evidence."""
    return ThresholdPolicy(use_ask=True)


# --------------------------------------------------------------------------- table policies

CellKey = tuple


class TablePolicy(LibraryPolicy):
    """Picks a library strategy at reset from a lookup table keyed on information A has.

    ``key_fn(info)`` builds the key; with ``uses_privileged`` the env passes (btype, b_view)."""

    def __init__(self, table: dict[CellKey, Strategy], key_fn: Callable[[AInfo], CellKey],
                 uses_privileged: bool, name: str) -> None:
        super().__init__(Strategy())
        self.table, self.key_fn, self.uses_privileged, self.name = table, key_fn, uses_privileged, name

    def reset(self, info: AInfo) -> None:
        self.strategy = self.table[self.key_fn(info)]
        super().reset(info)


def oracle_key(info: AInfo) -> CellKey:
    assert info.privileged is not None
    btype, view = info.privileged
    return (btype, info.moved, info.errand, view, info.cue)


def library_oracle_policy(table: dict[CellKey, Strategy]) -> TablePolicy:
    """Library oracle: knows B's type and B's view; plays the best library strategy for each
    cell. An upper reference within the strategy library only (the true oracle is
    ``htl.planner.dp_oracle``)."""
    return TablePolicy(table, oracle_key, True, "LibraryOracle")


def scripted_factories(params: Params, oracle_table: Optional[dict] = None) -> dict[str, Callable]:
    """Name -> zero-argument factory for the milestone-1 A policies."""
    f: dict[str, Callable] = {
        "B0": b0_always_message,
        "B1": b1_never_message,
        "B2": b2_threshold,
        "B2+ask": b2_threshold_ask,
    }
    if oracle_table is not None:
        f["LibraryOracle"] = lambda: library_oracle_policy(oracle_table)
    return f
