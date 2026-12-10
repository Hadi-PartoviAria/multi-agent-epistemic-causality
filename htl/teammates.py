"""Scripted, instrumented teammate types T1 to T5 (spec section 4).

Every type keeps an explicit belief ``P(crate at RB)`` that is logged each step and can be
overwritten (``do(belief = b)``) by the simulator between ``update`` and ``decide``.

Shared rules (all types):

* blocked view and no other evidence: belief = ``p_move``; ties (belief == 0.5) go to LB;
* a robot in a bay sees whether the crate is there; if it is not, the robot knows it is in the
  other bay and heads there (this physical observation overrides belief and routing rules);
* a robot at the crate's bay chooses ``lift`` every step until the lift succeeds;
* movement follows shortest paths and never enters C.

Departures from the spec table, decided with the user on 2026-12-09:

* T1 sends ``ask`` in step 1 when its view was blocked and waits at J for an answer until step 2
  at the latest (without this, T1 and T4 take identical routes in every episode).
* T2/T5 model A's corridor choice with ``lane_lambda`` = P(A takes the lane | crate at RB) = 0.
"""

from __future__ import annotations

from typing import Optional

from .env import (
    CORRIDOR_ENTRIES, LIFT, WAIT, BInfo, Obs, Params, other_bay, shortest_path,
)

B_FORBIDDEN = frozenset({"C"})
CORRIDOR_PATH = {
    "L1": ["L1", "L2", "LB"],
    "R1": ["R1", "R2", "RB"],
    "P1": ["P1", "P2", "P3", "RB"],
}
TYPES = ("T1", "T2", "T3", "T4", "T5")


def bay_of(belief: float) -> str:
    """Bay a belief points to; ties go to LB (the bay last seen on the screen)."""
    return "RB" if belief > 0.5 else "LB"


def move_likelihoods(entry: str, params: Params) -> tuple[float, float]:
    """P(A's first corridor entry | crate at RB), P(entry | crate at LB) under the model a
    move-reading teammate holds about A: shortest path, the errand sends A into R1, and A enters
    the lane with probability ``lane_lambda`` and only when the crate is at RB."""
    lam, pe = params.lane_lambda, params.p_err
    if entry == "R1":
        return 1.0 - lam, pe
    if entry == "L1":
        return 0.0, 1.0 - pe
    if entry == "P1":
        return lam, 0.0
    return 1.0, 1.0


class Teammate:
    """Base class: belief bookkeeping, observation of A's first corridor entry, routing."""

    name = "base"
    reads_moves = False

    def __init__(self, params: Params) -> None:
        self.params = params

    # -- lifecycle -----------------------------------------------------------------------
    def reset(self, info: BInfo) -> None:
        self.info = info
        self.t = 0
        if info.view_clear:
            self.belief = 1.0 if info.saw_moved else 0.0
        else:
            self.belief = self.params.p_move
        self.got_msg = False
        self.bay_fact: Optional[str] = None     # crate bay learned by standing in a bay
        self.last_a: Optional[str] = "J"
        self.a_entry: Optional[str] = None
        self.a_entry_step: Optional[int] = None

    def update(self, obs: Obs) -> None:
        """Process the observation at the start of a step (before the decision)."""
        self.t = obs.t
        if obs.crate_here is not None:
            self.bay_fact = obs.pos if obs.crate_here else other_bay(obs.pos)
            self.belief = 1.0 if self.bay_fact == "RB" else 0.0
        for msg in obs.inbox:
            if msg in ("crate_R", "crate_L"):
                self.got_msg = True
                if self.bay_fact is None:
                    self.on_message(msg)
        if obs.other_pos is not None:
            if (self.a_entry is None and self.last_a == "J"
                    and obs.other_pos in CORRIDOR_ENTRIES):
                self.a_entry, self.a_entry_step = obs.other_pos, obs.t
                if self.bay_fact is None:
                    self.on_a_entry(obs.other_pos)
            self.last_a = obs.other_pos
        else:
            self.last_a = None
        if self.bay_fact is None:
            self.on_tick(obs)

    def set_belief(self, b: float) -> None:
        self.belief = b

    # -- planner support -----------------------------------------------------------------
    def clone(self) -> "Teammate":
        """Copy of the internal state (shares the immutable params/info)."""
        c = object.__new__(type(self))
        c.__dict__.update(self.__dict__)
        return c

    def state_key(self) -> tuple:
        """Everything that determines future behaviour (for memoization in the planner)."""
        return (self.name, self.info.view_clear, self.info.saw_moved, self.t, round(self.belief, 9),
                self.got_msg, self.bay_fact, self.last_a, self.a_entry)

    def decide(self, obs: Obs) -> tuple[str, Optional[str]]:
        if obs.crate_here:
            return LIFT, None
        if self.bay_fact is not None:
            return self.step_to(obs.pos, self.bay_fact), None
        return self.route(obs)

    # -- hooks ---------------------------------------------------------------------------
    def on_message(self, msg: str) -> None:
        """Full trust by default."""
        self.belief = 1.0 if msg == "crate_R" else 0.0

    def on_a_entry(self, entry: str) -> None:
        """Default: A's moves are ignored."""

    def on_tick(self, obs: Obs) -> None:
        """Per-step belief rule after messages and moves are processed."""

    def route(self, obs: Obs) -> tuple[str, Optional[str]]:
        return self.step_to(obs.pos, bay_of(self.belief)), None

    # -- helpers -------------------------------------------------------------------------
    @staticmethod
    def step_to(pos: str, target: str) -> str:
        path = shortest_path(pos, target, B_FORBIDDEN)
        return path[0] if path else WAIT

    def bayes_move(self, entry: str) -> None:
        if self.belief in (0.0, 1.0):
            return
        if entry == "P1":                      # pickup-lane rule: A enters P1 only if crate at RB
            self.belief = 1.0
            return
        l_m, l_n = move_likelihoods(entry, self.params)
        z = self.belief * l_m + (1.0 - self.belief) * l_n
        if z > 0:
            self.belief = self.belief * l_m / z


class T1RadioOnly(Teammate):
    """Belief from own view and messages only. A blocked T1 asks in step 1 and waits at J for
    an answer until step 2 at the latest, then goes to the bay it believes."""

    name = "T1"

    def route(self, obs: Obs) -> tuple[str, Optional[str]]:
        if not self.info.view_clear and not self.got_msg and obs.pos == "J":
            if obs.t == 1:
                return WAIT, "ask"
            if obs.t == 2:
                return WAIT, None
        return super().route(obs)


class T2CueReader(Teammate):
    """Reads A's first corridor entry by Bayes' rule. With a blocked view waits one step at J."""

    name = "T2"
    reads_moves = True

    def on_a_entry(self, entry: str) -> None:
        self.bayes_move(entry)

    def route(self, obs: Obs) -> tuple[str, Optional[str]]:
        if not self.info.view_clear and obs.t == 1:
            return WAIT, None
        return super().route(obs)


class T3Follower(Teammate):
    """Waits at J and enters the corridor A entered, whatever its own belief says. Its belief
    (view + messages) is logged but never drives its route. If A has not left J by the last
    step from which a bay is still reachable in time, it falls back to its belief."""

    name = "T3"

    def reset(self, info: BInfo) -> None:
        super().reset(info)
        self.path: list[str] = []
        self.committed = False

    def route(self, obs: Obs) -> tuple[str, Optional[str]]:
        if not self.committed and obs.pos == "J" and obs.t >= 2:
            if self.a_entry is not None:
                self.path, self.committed = list(CORRIDOR_PATH[self.a_entry]), True
            elif obs.t >= self.params.D - 3:
                self.path = shortest_path("J", bay_of(self.belief), B_FORBIDDEN)
                self.committed = True
        if self.committed and self.path:
            nxt, self.path = self.path[0], self.path[1:]
            return nxt, None
        return WAIT, None

    def state_key(self) -> tuple:
        return super().state_key() + (tuple(self.path), self.committed)


class T4SilenceReader(Teammate):
    """Believes A reports every transfer: with a blocked view, no crate message read by the start
    of step 2 (i.e. none sent and delivered in step 1) means no transfer. Later messages are
    still fully trusted."""

    name = "T4"

    def on_tick(self, obs: Obs) -> None:
        if not self.info.view_clear and not self.got_msg and obs.t >= 2:
            self.belief = 0.0


class T5Skeptic(Teammate):
    """Held-out type. Partial trust ``tau`` in messages, reads A's move like T2 (Bayes), and
    changes bay only after two agreeing *unambiguous* signals for the other bay. Unambiguous
    signals are messages and pickup-lane entries; a plain corridor entry moves the belief but
    is not counted as a signal (decided 2026-12-09)."""

    name = "T5"
    reads_moves = True

    def reset(self, info: BInfo) -> None:
        super().reset(info)
        self.target = bay_of(self.belief)
        self.signals = {"LB": 0, "RB": 0}

    def on_message(self, msg: str) -> None:
        tau = self.params.tau
        lr = tau / (1.0 - tau) if msg == "crate_R" else (1.0 - tau) / tau
        self.signals = {**self.signals}
        self.signals["RB" if msg == "crate_R" else "LB"] += 1
        if self.belief not in (0.0, 1.0):
            o = self.belief / (1.0 - self.belief) * lr
            self.belief = o / (1.0 + o)

    def on_a_entry(self, entry: str) -> None:
        self.bayes_move(entry)
        if entry == "P1":
            self.signals = {**self.signals, "RB": self.signals["RB"] + 1}

    def route(self, obs: Obs) -> tuple[str, Optional[str]]:
        if self.info.view_clear:
            self.target = bay_of(self.belief)
        else:
            other = other_bay(self.target)
            if self.signals[other] >= 2 and bay_of(self.belief) == other:
                self.target = other
        return self.step_to(obs.pos, self.target), None

    def state_key(self) -> tuple:
        return super().state_key() + (self.target, self.signals["LB"], self.signals["RB"])


TEAMMATE_CLASSES: dict[str, type[Teammate]] = {
    "T1": T1RadioOnly,
    "T2": T2CueReader,
    "T3": T3Follower,
    "T4": T4SilenceReader,
    "T5": T5Skeptic,
}


def make_teammate(btype: str, params: Params) -> Teammate:
    """Instantiate a teammate of type ``btype``."""
    return TEAMMATE_CLASSES[btype](params)
