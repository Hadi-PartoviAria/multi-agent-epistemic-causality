"""Exact belief-space dynamic programming for robot A, and the policies built on it.

A's belief is a finite set of weighted *particles*. A particle is one hypothesis about everything
A cannot see: B's position, B's unread messages, B's internal state (a teammate model) and a
tag such as (type, view) used for the type posterior. A knows its own position, the step, whether
it has visited C, whether the crate moved and whether it has an errand, so those live in the node.

``Planner.value(node)`` is the exact expectimax over A's actions and A's observations:

    V(b, t) = max_a  E[r_t | b, a] + sum_o P(o | b, a) V(b'_{a,o}, t + 1)

with message deliveries (rho) and B's (possibly stochastic) actions as chance nodes. Observations
are A's: B's position while both are in the ring, delivered messages, and whether the lift
happened. Memoization on (step, A's position, visited C, particle set) makes it fast: the particle
set collapses quickly because B's first move or ask is very informative.

A's action set (the same for every planner): wait, lift (at the crate's bay, errand done), or a
move to a neighbour from which the lift is still feasible by D; P1 only if the crate moved (the
pickup-lane rule); combined with either no message or the truthful crate message. ``ask`` and
``ack`` are left out because no scripted teammate reacts to them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Hashable, Optional, Protocol, Sequence

from .env import (
    ADJ, BAYS, LIFT, NODES, RING, WAIT, AInfo, BInfo, Obs, Params, shortest_path,
)
from .teammates import Teammate, make_teammate

Action = tuple[str, Optional[str]]


class BModel(Protocol):
    """A model of B usable inside the planner. ``step`` must not mutate ``self``."""

    def key(self) -> Hashable: ...

    def step(self, obs: Obs) -> list[tuple[float, "BModel", str, Optional[str]]]: ...


class ScriptedModel:
    """Exact model of a scripted teammate (deterministic)."""

    __slots__ = ("tm",)

    def __init__(self, tm: Teammate) -> None:
        self.tm = tm

    def key(self) -> Hashable:
        return self.tm.state_key()

    def step(self, obs: Obs) -> list[tuple[float, "ScriptedModel", str, Optional[str]]]:
        c = self.tm.clone()
        c.update(obs)
        act, msg = c.decide(obs)
        return [(1.0, ScriptedModel(c), act, msg)]


def scripted_model(btype: str, view: bool, moved: bool, params: Params) -> ScriptedModel:
    tm = make_teammate(btype, params)
    tm.reset(BInfo(view, moved if view else None, params))
    return ScriptedModel(tm)


@dataclass(frozen=True)
class Particle:
    pb: str
    inbox_b: tuple[str, ...]
    model: BModel
    tag: Hashable

    def key(self) -> tuple:
        return (self.pb, self.inbox_b, self.model.key(), self.tag)


Node = tuple[int, str, bool, tuple[tuple[float, Particle], ...]]  # (t, pa, visited_c, particles)


def _merge(parts: list[tuple[float, Particle]]) -> tuple[tuple[float, Particle], ...]:
    acc: dict[tuple, list] = {}
    for w, p in parts:
        k = p.key()
        if k in acc:
            acc[k][0] += w
        else:
            acc[k] = [w, p]
    return tuple((w, p) for w, p in acc.values())


def _dist_table() -> dict[tuple[str, str], int]:
    return {(a, b): len(shortest_path(a, b)) for a in NODES for b in NODES}


_DIST = _dist_table()


@dataclass
class Transition:
    """Result of taking ``action`` in a node."""

    reward: float                                   # expected immediate reward (incl. lift +1)
    lift_mass: dict[Hashable, float]                # tag -> probability the lift happens now
    end_mass: dict[Hashable, float]                 # tag -> probability the episode ends unlifted
    children: dict[tuple, tuple[float, Node]]       # A's next observation -> (prob, next node)


class Planner:
    """Exact expectimax for one (params, moved, errand) context. Reuse it across episodes."""

    def __init__(self, params: Params, moved: bool, errand: bool, key_decimals: int = 10,
                 max_memo: Optional[int] = None) -> None:
        self.p = params
        self.key_decimals = key_decimals
        self.moved, self.errand = moved, errand
        self.crate = "RB" if moved else "LB"
        self.truth = "crate_R" if moved else "crate_L"
        self.memo: dict = {}
        self.max_memo = max_memo         # None: unbounded (default); else cleared when exceeded

    # -- helpers -------------------------------------------------------------------------
    def goal_dist(self, n: str, visited: bool) -> int:
        if self.errand and not visited and n != "C":
            return _DIST[(n, "C")] + _DIST[("C", self.crate)]
        return _DIST[(n, self.crate)]

    def actions(self, t: int, pa: str, visited: bool) -> list[Action]:
        moves: list[str] = []
        if pa == self.crate and (visited or not self.errand):
            moves.append(LIFT)
        nbrs = [n for n in ADJ[pa] if (n != "P1" or self.moved)
                and t + self.goal_dist(n, visited or n == "C") + 1 <= self.p.D]
        nbrs.sort(key=lambda n: (self.goal_dist(n, visited or n == "C"), n))
        moves += nbrs + [WAIT]
        return [(m, msg) for m in moves for msg in (None, self.truth)]

    def node_key(self, node: Node) -> tuple:
        """Memo key. With ``key_decimals`` < 10 nearly identical beliefs share a cache entry
        (an approximation used by the learning agents for speed; exact runs keep 10)."""
        t, pa, vis, parts = node
        d = self.key_decimals
        return (t, pa, vis, frozenset((round(w, d), p.key()) for w, p in parts if round(w, d) > 0))

    def _outcomes(self, node: Node):
        """B's step under every particle (independent of A's action in the same step)."""
        t, pa, _vis, parts = node
        res = []
        for w, part in parts:
            vis = pa in RING and part.pb in RING
            ob = Obs(t, part.pb, pa if vis else None, part.inbox_b,
                     (self.crate == part.pb) if part.pb in BAYS else None)
            res.append((w, part, part.model.step(ob)))
        return res

    # -- transition ----------------------------------------------------------------------
    def transition(self, node: Node, action: Action, outs: Optional[list] = None) -> Transition:
        t, pa, visited, _parts = node
        p = self.p
        ma, msg_a = action
        pa2 = pa if ma in (WAIT, LIFT) else ma
        vis2 = visited or pa2 == "C"
        last = t >= p.D
        reward = 0.0
        lift_mass: dict = {}
        end_mass: dict = {}
        groups: dict[tuple, list] = {}
        da_opts = [(p.rho, True), (1.0 - p.rho, False)] if msg_a else [(1.0, False)]
        for w, part, b_outs in (outs if outs is not None else self._outcomes(node)):
            for q, model2, ab, mb in b_outs:
                pq = w * q
                if pq == 0.0:
                    continue
                r = -p.c_msg * ((msg_a is not None) + (mb is not None))
                if (ma == LIFT and ab == LIFT and pa == self.crate and part.pb == self.crate
                        and (visited or not self.errand)):
                    reward += pq * (r + 1.0)
                    lift_mass[part.tag] = lift_mass.get(part.tag, 0.0) + pq
                    continue
                reward += pq * (r - 2.0 * p.c_step)
                if last:
                    end_mass[part.tag] = end_mass.get(part.tag, 0.0) + pq
                    continue
                pb2 = part.pb if ab in (WAIT, LIFT) else ab
                db_opts = [(p.rho, True), (1.0 - p.rho, False)] if mb else [(1.0, False)]
                other = pb2 if (pa2 in RING and pb2 in RING) else None
                for pda, da in da_opts:
                    if pda == 0.0:
                        continue
                    inbox_b2 = (msg_a,) if da else ()
                    for pdb, db in db_opts:
                        if pdb == 0.0:
                            continue
                        inbox_a2 = (mb,) if db else ()
                        groups.setdefault((other, inbox_a2), []).append(
                            (pq * pda * pdb, Particle(pb2, inbox_b2, model2, part.tag)))
        children = {}
        for k, lst in groups.items():
            z = sum(x for x, _ in lst)
            children[k] = (z, (t + 1, pa2, vis2, _merge([(x / z, pp) for x, pp in lst])))
        return Transition(reward, lift_mass, end_mass, children)

    # -- value ---------------------------------------------------------------------------
    def value(self, node: Node) -> tuple[float, Optional[Action]]:
        """Optimal expected return-to-go and the optimal action."""
        t, pa, visited, _ = node
        if t > self.p.D:
            return 0.0, None
        k = self.node_key(node)
        nk = (k[0], k[1], k[2], hash(k))   # 64-bit digest of the belief: P(any collision) ~ n^2 / 2^65
        hit = self.memo.get(nk)
        if hit is not None:
            return hit
        best_v, best_a = -math.inf, None
        outs = self._outcomes(node)
        for a in self.actions(t, pa, visited):
            tr = self.transition(node, a, outs)
            v = tr.reward + sum(z * self.value(child)[0] for z, child in tr.children.values())
            if v > best_v + 1e-12:
                best_v, best_a = v, a
        if self.max_memo is not None and len(self.memo) >= self.max_memo:
            self.memo.clear()
        self.memo[nk] = (best_v, best_a)
        return best_v, best_a


# --------------------------------------------------------------------------- root beliefs


def view_posterior(params: Params, cue: bool) -> float:
    """P(B's view clear | cue)."""
    lc = params.v * (params.q if cue else 1 - params.q)
    lb = (1 - params.v) * ((1 - params.q) if cue else params.q)
    return lc / (lc + lb) if lc + lb > 0 else 0.5


def root_node(params: Params, info: AInfo, type_prior: dict[str, float],
              view: Optional[bool] = None) -> Node:
    """Particles over (type, view) for the start of an episode. ``view`` given = known view."""
    pc = view_posterior(params, info.cue)
    parts = []
    for btype, pt in type_prior.items():
        views = [(view, 1.0)] if view is not None else [(True, pc), (False, 1.0 - pc)]
        for vw, pv in views:
            if pt * pv > 0:
                parts.append((pt * pv, Particle("J", (), scripted_model(btype, vw, info.moved, params),
                                                (btype, vw))))
    z = sum(w for w, _ in parts)
    return (1, "J", False, tuple((w / z, p) for w, p in parts))


# --------------------------------------------------------------------------- policies


class PlannerPool:
    """One planner per (moved, errand), shared by every policy using the same model params."""

    def __init__(self, params: Params, key_decimals: int = 10, max_memo: Optional[int] = None) -> None:
        self.params = params
        self.key_decimals = key_decimals
        self.max_memo = max_memo
        self.planners: dict[tuple[bool, bool], Planner] = {}

    def get(self, moved: bool, errand: bool) -> Planner:
        k = (moved, errand)
        if k not in self.planners:
            self.planners[k] = Planner(self.params, moved, errand, self.key_decimals, self.max_memo)
        return self.planners[k]

    def memo_size(self) -> int:
        return sum(len(p.memo) for p in self.planners.values())


class BeliefPlannerPolicy:
    """A acts optimally for its belief over particles; the belief is filtered with every
    observation. ``root_fn(info)`` builds the episode's root node, i.e. the prior over particles
    (scripted (type, view) hypotheses for our method and the DP references, a learned predictor
    for B4). The planner's model params may differ from the environment's (transfer tests: the
    model keeps the training params)."""

    def __init__(self, pool: PlannerPool, root_fn: Callable[[AInfo], Node], name: str,
                 uses_privileged: bool = False) -> None:
        self.pool, self.root_fn, self.name = pool, root_fn, name
        self.uses_privileged = uses_privileged
        self.mismatches = 0
        self.final_tags: dict[Hashable, float] = {}
        self.obs_log: list[Obs] = []
        self.actions_log: list[Action] = []

    def reset(self, info: AInfo) -> None:
        self.info = info
        self.planner = self.pool.get(info.moved, info.errand)
        self.node = self.root_fn(info)
        self.last: Optional[tuple[Node, Action]] = None
        self.final_tags = {}
        self.obs_log, self.actions_log = [], []

    def _filter(self, obs: Obs) -> None:
        node, a = self.last
        tr = self.planner.transition(node, a)
        key = (obs.other_pos, obs.inbox)
        if key in tr.children:
            self.node = tr.children[key][1]
            return
        # the observation is impossible under every particle (model misspecification):
        # ignore its content and keep the predicted particles
        self.mismatches += 1
        allp = [(z * w, p) for z, (_t, _pa, _v, parts) in tr.children.values() for w, p in parts]
        t, pa, vis, _ = next(iter(tr.children.values()))[1]
        z = sum(w for w, _ in allp)
        self.node = (t, pa, vis, _merge([(w / z, p) for w, p in allp]))

    def act(self, obs: Obs) -> Action:
        if self.last is not None:
            self._filter(obs)
        if self.node[1] != obs.pos:
            raise RuntimeError("planner lost track of A's position")
        _v, a = self.planner.value(self.node)
        self.last = (self.node, a)
        self.obs_log.append(obs)
        self.actions_log.append(a)
        return a

    def tag_posterior(self) -> dict[Hashable, float]:
        """Posterior over particle tags given everything A saw this episode (call at the end)."""
        return self.final_tags

    def end_episode(self, success: bool) -> dict[Hashable, float]:
        """Final filtering step on whether the lift happened; returns the tag posterior."""
        node, a = self.last
        tr = self.planner.transition(node, a)
        if success:
            mass = dict(tr.lift_mass)
        else:
            mass = dict(tr.end_mass)
            for z, (_t, _pa, _v, parts) in tr.children.values():
                for w, p in parts:
                    mass[p.tag] = mass.get(p.tag, 0.0) + z * w
        z = sum(mass.values())
        if z <= 0:          # impossible under the model: fall back to the current belief
            self.mismatches += 1
            mass = {}
            for w, p in node[3]:
                mass[p.tag] = mass.get(p.tag, 0.0) + w
            z = sum(mass.values())
        self.final_tags = {k: v / z for k, v in mass.items()}
        return self.final_tags


def typed_policy(pool: PlannerPool, prior: dict[str, float], name: str) -> BeliefPlannerPolicy:
    """Belief planner over scripted (type, view) particles with the given type prior."""
    return BeliefPlannerPolicy(pool, lambda info: root_node(pool.params, info, prior), name)


def dp_oracle(pool: PlannerPool) -> BeliefPlannerPolicy:
    """True oracle: knows B's type and B's view and plays the exact optimal policy (DP)."""
    def root(info: AInfo) -> Node:
        btype, view = info.privileged
        return root_node(pool.params, info, {btype: 1.0}, view)
    return BeliefPlannerPolicy(pool, root, "Oracle", uses_privileged=True)


def dp_type_aware(pool: PlannerPool) -> BeliefPlannerPolicy:
    """Knows B's type (not its view): exact optimal policy for that type."""
    return BeliefPlannerPolicy(pool, lambda info: root_node(pool.params, info, {info.privileged[0]: 1.0}),
                               "TypeAwareDP", uses_privileged=True)


def dp_agnostic(pool: PlannerPool, types: Sequence[str]) -> BeliefPlannerPolicy:
    """No type knowledge and no learning across episodes: exact optimal policy for a uniform
    prior over ``types`` (Bayes-optimal within one episode)."""
    return typed_policy(pool, {t: 1.0 / len(types) for t in types}, "AgnosticDP")
