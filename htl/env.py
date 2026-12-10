"""Warehouse graph, episode dynamics, observations and rewards.

Timeline of one episode (spec section 2):

* step -2: screen shows the crate at LB (common knowledge);
* step -1: with probability ``p_move`` the crate moves to RB; A sees it, B sees it with
  probability ``v``; A gets a cue about B's view that is correct with probability ``q``;
* with probability ``p_err`` A has an errand (visit C before the lift);
* steps 1..D: each robot observes, then moves one edge / waits / lifts and may send one
  message. A message sent in step t is read at the start of step t + 1 with probability
  ``rho``. The lift succeeds in step t if both robots are at the crate's bay at the start of
  step t and both choose ``lift`` (A must have visited C if it has an errand).

All randomness lives in :class:`Exo` so every episode can be replayed exactly.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence

import yaml

# --------------------------------------------------------------------------- graph

NODES: tuple[str, ...] = ("J", "L1", "L2", "LB", "R1", "R2", "RB", "C", "P1", "P2", "P3")
EDGES: tuple[tuple[str, str], ...] = (
    ("J", "L1"), ("L1", "L2"), ("L2", "LB"),
    ("J", "R1"), ("R1", "R2"), ("R2", "RB"),
    ("R1", "C"),
    ("J", "P1"), ("P1", "P2"), ("P2", "P3"), ("P3", "RB"),
)
ADJ: dict[str, tuple[str, ...]] = {
    n: tuple(b for a, b in EDGES if a == n) + tuple(a for a, b in EDGES if b == n) for n in NODES
}
RING: frozenset[str] = frozenset({"J", "L1", "R1", "P1"})
BAYS: tuple[str, str] = ("LB", "RB")
CORRIDOR_ENTRIES: tuple[str, ...] = ("L1", "R1", "P1")
MESSAGES: tuple[str, ...] = ("crate_R", "crate_L", "ack", "ask")
WAIT = "wait"
LIFT = "lift"
D_MAX = 16  # number of per-step delivery draws stored in an Exo (covers the D sweep)


def other_bay(bay: str) -> str:
    """The bay that is not ``bay``."""
    return "RB" if bay == "LB" else "LB"


def shortest_path(src: str, dst: str, forbidden: frozenset[str] = frozenset()) -> list[str]:
    """Nodes visited after ``src`` up to and including ``dst`` (BFS, deterministic order)."""
    if src == dst:
        return []
    prev: dict[str, str] = {src: src}
    queue = deque([src])
    while queue:
        n = queue.popleft()
        for nb in ADJ[n]:
            if nb in prev or nb in forbidden:
                continue
            prev[nb] = n
            if nb == dst:
                path = [nb]
                while prev[path[-1]] != src:
                    path.append(prev[path[-1]])
                return path[::-1]
            queue.append(nb)
    raise ValueError(f"no path {src} -> {dst}")


# --------------------------------------------------------------------------- parameters


@dataclass(frozen=True)
class Params:
    """Environment and teammate parameters (configs/default.yaml)."""

    p_move: float = 0.5
    v: float = 0.5
    q: float = 0.9
    rho: float = 0.9
    p_err: float = 0.3
    D: int = 8
    c_msg: float = 0.15
    c_step: float = 0.01
    N: int = 20
    tau: float = 0.6
    lane_lambda: float = 0.0

    @classmethod
    def from_dict(cls, d: dict) -> "Params":
        names = {f.name for f in fields(cls)}
        flat: dict = {}
        for k, val in d.items():
            if isinstance(val, dict) and k in ("env", "teammates"):
                flat.update(val)
            elif k in names:
                flat[k] = val
        return cls(**{k: v for k, v in flat.items() if k in names})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Params":
        with open(path) as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def replace(self, **kw) -> "Params":
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d.update(kw)
        return Params(**d)


# --------------------------------------------------------------------------- exogenous noise


@dataclass(frozen=True)
class Exo:
    """Every exogenous draw of one episode. Replaying the same Exo reproduces the episode."""

    moved: bool          # conveyor moved the crate to RB
    b_view: bool         # B's view of the conveyor was clear
    cue_correct: bool    # A's cue about B's view is correct
    errand: bool         # A must visit C before lifting
    btype: str           # teammate type T1..T5
    u_msg: tuple[tuple[float, ...], tuple[float, ...]] = ((0.0,) * D_MAX, (0.0,) * D_MAX)

    @property
    def cue(self) -> bool:
        """A's cue: True means 'B's view was clear'."""
        return self.b_view if self.cue_correct else not self.b_view

    def delivered(self, sender: str, t: int, rho: float) -> bool:
        """Whether a message sent by ``sender`` in step ``t`` is delivered."""
        return self.u_msg[0 if sender == "A" else 1][t - 1] < rho


DeliveryFn = Callable[[str, int], bool]

# --------------------------------------------------------------------------- observations


@dataclass(frozen=True)
class Obs:
    """What a robot observes at the start of step ``t``."""

    t: int
    pos: str
    other_pos: Optional[str]          # the other robot's position, only while both are in the ring
    inbox: tuple[str, ...]            # messages delivered this step (sent in step t - 1)
    crate_here: Optional[bool]        # only when the robot is in a bay


@dataclass(frozen=True)
class AInfo:
    """A's private information before step 1."""

    moved: bool
    errand: bool
    cue: bool                          # cue says B's view was clear
    params: Params
    privileged: Optional[tuple[str, bool]] = None  # (btype, b_view), oracle only


@dataclass(frozen=True)
class BInfo:
    """B's private information before step 1."""

    view_clear: bool
    saw_moved: Optional[bool]          # None when the view was blocked
    params: Params


class APolicy(Protocol):
    """Robot A's controller."""

    uses_privileged: bool

    def reset(self, info: AInfo) -> None: ...

    def act(self, obs: Obs) -> tuple[str, Optional[str]]: ...


class TeammatePolicy(Protocol):
    """Robot B's controller (see htl.teammates). Belief update and decision are split so the
    simulator can intervene on the belief in between."""

    belief: float
    a_entry: Optional[str]
    a_entry_step: Optional[int]

    def reset(self, info: BInfo) -> None: ...

    def update(self, obs: Obs) -> None: ...

    def set_belief(self, b: float) -> None: ...

    def decide(self, obs: Obs) -> tuple[str, Optional[str]]: ...


# --------------------------------------------------------------------------- step interventions


@dataclass(frozen=True)
class DoMessage:
    """do(A's message at step t = content); content None suppresses A's message."""

    t: int
    content: Optional[str]


@dataclass(frozen=True)
class DoAMove:
    """do(A's action at step t = action); A's policy re-plans from wherever it ends up."""

    t: int
    action: str


@dataclass(frozen=True)
class DoBBelief:
    """Simulator only: overwrite B's belief P(crate at RB) = b at steps from_step..to_step."""

    b: float
    from_step: int = 1
    to_step: int = 10**6


StepIntervention = DoMessage | DoAMove | DoBBelief

# --------------------------------------------------------------------------- trace


@dataclass
class Trace:
    """Everything that happened in one episode."""

    success: bool = False
    t_lift: Optional[int] = None
    msgs_a: int = 0
    msgs_b: int = 0
    reward: float = 0.0
    pos_a: list[str] = field(default_factory=lambda: ["J"])   # index t = position after step t
    pos_b: list[str] = field(default_factory=lambda: ["J"])
    act_a: list[str] = field(default_factory=list)            # index t-1 = action in step t
    act_b: list[str] = field(default_factory=list)
    belief_b: list[float] = field(default_factory=list)       # B's belief used in step t
    sent: list[tuple[int, str, str, bool]] = field(default_factory=list)  # (t, sender, msg, delivered)
    a_first_corridor: Optional[str] = None
    b_first_corridor: Optional[str] = None
    b_read_move: Optional[tuple[int, str, float]] = None      # (step, A's entry, belief after)
    errand_done: bool = False

    @property
    def msgs(self) -> int:
        return self.msgs_a + self.msgs_b


def _check_action(pos: str, action: str) -> None:
    if action in (WAIT, LIFT) or action in ADJ[pos]:
        return
    raise ValueError(f"illegal action {action!r} at {pos}")


def run_episode(
    params: Params,
    exo: Exo,
    policy_a: APolicy,
    teammate: TeammatePolicy,
    interventions: Sequence[StepIntervention] = (),
    delivery: Optional[DeliveryFn] = None,
) -> Trace:
    """Simulate one episode. Deterministic given ``exo`` (and ``delivery`` if given)."""
    D = params.D
    deliver: DeliveryFn = delivery or (lambda s, t: exo.delivered(s, t, params.rho))
    do_msg = {iv.t: iv.content for iv in interventions if isinstance(iv, DoMessage)}
    do_move = {iv.t: iv.action for iv in interventions if isinstance(iv, DoAMove)}
    do_bel = [iv for iv in interventions if isinstance(iv, DoBBelief)]

    crate = "RB" if exo.moved else "LB"
    priv = (exo.btype, exo.b_view) if getattr(policy_a, "uses_privileged", False) else None
    policy_a.reset(AInfo(exo.moved, exo.errand, exo.cue, params, priv))
    teammate.reset(BInfo(exo.b_view, exo.moved if exo.b_view else None, params))

    tr = Trace()
    pa, pb = "J", "J"
    inbox_a: tuple[str, ...] = ()
    inbox_b: tuple[str, ...] = ()
    visited_c = False
    for t in range(1, D + 1):
        vis = pa in RING and pb in RING
        oa = Obs(t, pa, pb if vis else None, inbox_a, (crate == pa) if pa in BAYS else None)
        ob = Obs(t, pb, pa if vis else None, inbox_b, (crate == pb) if pb in BAYS else None)

        act_a, msg_a = policy_a.act(oa)
        if t in do_msg:
            msg_a = do_msg[t]
        if t in do_move:
            act_a = do_move[t]
        teammate.update(ob)
        for iv in do_bel:
            if iv.from_step <= t <= iv.to_step:
                teammate.set_belief(iv.b)
        if (tr.b_read_move is None and teammate.a_entry_step == t
                and getattr(teammate, "reads_moves", False)):
            tr.b_read_move = (t, teammate.a_entry or "", teammate.belief)
        tr.belief_b.append(teammate.belief)
        act_b, msg_b = teammate.decide(ob)
        _check_action(pa, act_a)
        _check_action(pb, act_b)
        tr.act_a.append(act_a)
        tr.act_b.append(act_b)

        new_a: list[str] = []
        new_b: list[str] = []
        if msg_a is not None:
            if msg_a not in MESSAGES:
                raise ValueError(f"unknown message {msg_a!r}")
            tr.msgs_a += 1
            d = deliver("A", t)
            tr.sent.append((t, "A", msg_a, d))
            if d:
                new_b.append(msg_a)
        if msg_b is not None:
            if msg_b not in MESSAGES:
                raise ValueError(f"unknown message {msg_b!r}")
            tr.msgs_b += 1
            d = deliver("B", t)
            tr.sent.append((t, "B", msg_b, d))
            if d:
                new_a.append(msg_b)

        if (act_a == LIFT and act_b == LIFT and pa == crate and pb == crate
                and (visited_c or not exo.errand)):
            tr.success, tr.t_lift = True, t
            tr.pos_a.append(pa)
            tr.pos_b.append(pb)
            break

        if act_a not in (WAIT, LIFT):
            if pa == "J" and tr.a_first_corridor is None:
                tr.a_first_corridor = act_a
            pa = act_a
        if act_b not in (WAIT, LIFT):
            if pb == "J" and tr.b_first_corridor is None:
                tr.b_first_corridor = act_b
            pb = act_b
        if pa == "C":
            visited_c = True
        tr.pos_a.append(pa)
        tr.pos_b.append(pb)
        inbox_a, inbox_b = tuple(new_a), tuple(new_b)

    tr.errand_done = visited_c or not exo.errand
    steps = (tr.t_lift - 1) if tr.success else D
    tr.reward = float(tr.success) - params.c_msg * tr.msgs - params.c_step * 2 * steps
    return tr
