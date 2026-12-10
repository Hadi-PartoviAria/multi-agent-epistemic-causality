"""Baseline B4: learn to predict B's next action, then plan with our planner.

B4 has no notion of B's type, view or belief. It learns P(B's action, B's message | features)
from training episodes (T1..T4 at the main regime) and plugs that predictor into the same exact
belief-space planner our method uses (``htl.planner``), as a stochastic model of B.

Features (the same raw inputs our method filters on, without a causal model):
  ctx  = (crate moved, A has an errand, A's cue)                 known to A
  hist = B's observation/action history this episode            simulated by the planner
         ((A's position if visible, messages read, crate seen), action, message) per step
  cur  = B's current observation
  sess = A-observable summary of earlier episodes in the session: how often B's ask arrived,
         B was still at J / had left J after step 1, B's first corridor matched / opposed A's
         (each count capped at 2), and the number of earlier episodes (capped at 2).

The predictor is a count table with back-off (full key -> without session -> coarse history ->
(t, position, current obs) -> position). With unlimited simulated data a count table is the
most flexible predictor for discrete inputs; the only tuning parameter is the minimum count
before backing off, chosen on held-out log-likelihood.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Hashable, Optional, Sequence

from ..agents.scripted import LibraryPolicy, strategy_library
from ..env import (
    BAYS, CORRIDOR_ENTRIES, RING, AInfo, APolicy, Exo, Obs, Params, Trace, run_episode,
)
from ..causal import sample_exo
from ..planner import BeliefPlannerPolicy, Particle, Planner, PlannerPool, dp_agnostic
from ..session import episode_signature
from ..teammates import make_teammate

import numpy as np

SIG_KEYS = ("asked", "wait1", "went1", "same", "diff")


def sess_key(counts: dict[str, int], n_prev: int) -> tuple:
    return tuple(min(counts.get(k, 0), 2) for k in SIG_KEYS) + (min(n_prev, 2),)


def summarize_hist(hist: tuple) -> tuple:
    """Markov summary of B's observation/action history (what drives a scripted teammate,
    without any causal model): crate messages read (in order, with step), A's first corridor
    entry seen from J, whether B asked, the bay B found empty or full, B's first corridor and
    how many steps B has waited at J."""
    msgs: list = []
    a_entry = bay_seen = b_first = None
    asked = False
    waits = 0
    last_a = "J"
    for step, ((other, inbox, crate), act, msg) in enumerate(hist, start=1):
        msgs += [(step, m) for m in inbox if m in ("crate_R", "crate_L")]
        if other is not None:
            if a_entry is None and last_a == "J" and other in CORRIDOR_ENTRIES:
                a_entry = other
            last_a = other
        if crate is not None and bay_seen is None:
            bay_seen = crate
        asked = asked or msg == "ask"
        if act == "wait" and b_first is None:
            waits += 1
        if b_first is None and act in CORRIDOR_ENTRIES:
            b_first = act
    return (tuple(msgs), a_entry, asked, bay_seen, b_first, waits)


def state_of(hist: tuple, mode: str) -> tuple:
    """B4's representation of B's history: ``full`` = the raw history itself (default, the same
    raw inputs as our method), ``summary`` = ``summarize_hist`` (optional; smaller and pools
    equivalent histories)."""
    return hist if mode == "full" else summarize_hist(hist)


def _coarse(state: tuple) -> tuple:
    if len(state) == 6 and isinstance(state[2], bool):      # summary
        msgs, a_entry, asked, bay_seen, _b_first, _waits = state
        return (tuple(sorted({m for _s, m in msgs})), a_entry, asked, bay_seen)
    msgs, a_entry, asked, bay_seen, _b, _w = summarize_hist(state)
    return (tuple(sorted({m for _s, m in msgs})), a_entry, asked, bay_seen)


def feature_levels(ctx: tuple, sess: tuple, summ: tuple, cur: tuple, t: int, pb: str) -> list[tuple]:
    """Back-off levels, most specific first. ``summ`` is ``summarize_hist`` of B's history."""
    return [
        (0, ctx, sess, t, pb, summ, cur),
        (1, ctx, t, pb, summ, cur),
        (2, ctx[0], ctx[2], t, pb, cur, _coarse(summ)),
        (3, t, pb, cur),
        (4, pb),
    ]


class PredictorTable:
    """Count table with back-off over ``feature_levels``."""

    def __init__(self, k_min: int = 5, min_prob: float = 0.0, state: str = "full") -> None:
        self.state = state
        self.k_min = k_min
        self.min_prob = min_prob
        self.counts: dict[tuple, Counter] = defaultdict(Counter)
        self.cache: dict[tuple, list] = {}
        self.level_hits = Counter()

    def add(self, levels: list[tuple], y: tuple) -> None:
        for key in levels:
            self.counts[key][y] += 1

    def predict(self, levels: list[tuple]) -> list[tuple[float, tuple]]:
        k0 = levels[0]
        hit = self.cache.get(k0)
        if hit is not None:
            return hit
        for key in levels:
            c = self.counts.get(key)
            if c is not None and sum(c.values()) >= self.k_min:
                break
        else:
            c = Counter({("wait", None): 1})
        self.level_hits[key[0]] += 1
        z = sum(c.values())
        kept = [(n, y) for y, n in c.items() if n / z >= self.min_prob] or [max(((n, y) for y, n in c.items()), key=lambda ny: ny[0])]
        z2 = sum(n for n, _ in kept)
        out = [(n / z2, y) for n, y in sorted(kept, key=lambda ny: (-ny[0], str(ny[1])))]
        self.cache[k0] = out
        return out


class PredictorModel:
    """B as seen by B4: a stochastic model driven by the predictor (planner ``BModel``). Its
    state is the Markov summary of B's history, so equivalent histories share planner states."""

    __slots__ = ("table", "ctx", "sess", "hist", "summ")

    def __init__(self, table: "PredictorTable", ctx: tuple, sess: tuple, hist: tuple = ()) -> None:
        self.table, self.ctx, self.sess, self.hist = table, ctx, sess, hist
        self.summ = state_of(hist, table.state)

    def key(self) -> Hashable:
        return ("B4", self.ctx, self.sess, len(self.hist), self.summ)

    def step(self, obs: Obs):
        cur = (obs.other_pos, obs.inbox, obs.crate_here)
        dist = self.table.predict(feature_levels(self.ctx, self.sess, self.summ, cur, obs.t, obs.pos))
        return [(q, PredictorModel(self.table, self.ctx, self.sess, self.hist + ((cur, act, msg),)), act, msg)
                for q, (act, msg) in dist]


# --------------------------------------------------------------------------- data


def b_history(exo: Exo, tr: Trace) -> list[tuple[int, str, tuple, tuple]]:
    """Reconstruct B's per-step (t, position, observation, (action, message)) from a trace."""
    crate = "RB" if exo.moved else "LB"
    a_msgs = {t: (m, d) for t, s, m, d in tr.sent if s == "A"}
    b_msgs = {t: m for t, s, m, _ in tr.sent if s == "B"}
    rows = []
    for t in range(1, len(tr.act_b) + 1):
        pa, pb = tr.pos_a[t - 1], tr.pos_b[t - 1]
        other = pa if (pa in RING and pb in RING) else None
        prev = a_msgs.get(t - 1)
        inbox = (prev[0],) if prev and prev[1] else ()
        cur = (other, inbox, (crate == pb) if pb in BAYS else None)
        rows.append((t, pb, cur, (tr.act_b[t - 1], b_msgs.get(t))))
    return rows


class _Explore:
    """Behaviour policy for data collection: a library strategy with epsilon-random actions."""

    uses_privileged = False

    def __init__(self, inner: APolicy, params: Params, eps: float, rng: random.Random) -> None:
        self.inner, self.params, self.eps, self.rng = inner, params, eps, rng
        self.obs_log: list[Obs] = []

    def reset(self, info: AInfo) -> None:
        self.inner.reset(info)
        self.planner = Planner(self.params, info.moved, info.errand)
        self.visited = False
        self.obs_log = []

    def act(self, obs: Obs):
        self.obs_log.append(obs)
        self.visited = self.visited or obs.pos == "C"
        a = self.inner.act(obs)
        if self.eps and self.rng.random() < self.eps:
            a = self.rng.choice(self.planner.actions(obs.t, obs.pos, self.visited))
        return a


def collect(params: Params, types: Sequence[str], n_episodes: int, session_len: int, seed: int,
            eps: float = 0.15, state: str = "full"):
    """Training samples (feature levels, label) from sessions with exploratory A behaviour:
    half the episodes a random library strategy with epsilon-random actions, half the
    type-agnostic Bayes-optimal planner (so the data covers what a planner tends to do)."""
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    lib = strategy_library()
    pool = PlannerPool(params)
    n_sessions = max(1, n_episodes // session_len)
    for s in range(n_sessions):
        btype = types[s % len(types)]
        counts: dict[str, int] = {}
        for i in range(session_len):
            exo = sample_exo(nprng, params, btype)
            if rng.random() < 0.5:
                pol = _Explore(LibraryPolicy(rng.choice(lib)), params, eps, rng)
            else:
                pol = _Explore(dp_agnostic(pool, types), params, 0.0, rng)
            tr = run_episode(params, exo, pol, make_teammate(btype, params))
            ctx = (exo.moved, exo.errand, exo.cue)
            sess = sess_key(counts, i)
            hist: tuple = ()
            for t, pb, cur, y in b_history(exo, tr):
                yield s, feature_levels(ctx, sess, state_of(hist, state), cur, t, pb), y
                hist = hist + ((cur, y[0], y[1]),)
            for k, v in episode_signature(pol.obs_log).items():
                counts[k] = counts.get(k, 0) + v


def train_predictor(params: Params, types: Sequence[str], n_episodes: int, seed: int = 0,
                    session_len: int = 12, k_grid: Sequence[int] = (1, 3, 10, 30),
                    holdout: float = 0.1, state: str = "full",
                    min_prob: float = 0.0) -> tuple[PredictorTable, dict[int, float]]:
    """Fit the count table; choose k_min by held-out mean log-likelihood (the first ``holdout``
    share of sessions is held out), then add the held-out data back."""
    val_sessions = max(1, int(n_episodes * holdout) // session_len)
    val: list = []
    tab = PredictorTable(min_prob=min_prob, state=state)
    for sidx, lv, y in collect(params, types, n_episodes, session_len, seed, state=state):
        if sidx < val_sessions:
            val.append((lv, y))
        else:
            tab.add(lv, y)
    scores = {}
    for k in k_grid:
        tab.k_min, tab.cache = k, {}
        ll = 0.0
        for lv, y in val:
            p = dict((yy, q) for q, yy in tab.predict(lv)).get(y, 0.0)
            ll += math.log(max(p, 1e-6))
        scores[k] = ll / max(1, len(val))
    for lv, y in val:
        tab.add(lv, y)
    tab.k_min, tab.cache, tab.level_hits = max(scores, key=scores.get), {}, Counter()
    return tab, scores


# --------------------------------------------------------------------------- agent


class ActionPredictorAgent:
    """B4: predictor + our planner, with session memory through ``sess`` features."""

    def __init__(self, model_params: Params, table: PredictorTable, name: str = "B4",
                 session_memory: bool = True, key_decimals: int = 10,
                 max_memo: Optional[int] = None) -> None:
        self.pool = PlannerPool(model_params, key_decimals, max_memo)
        self.table = table
        self.name = name
        self.session_memory = session_memory
        self.counts: dict[str, int] = {}
        self.n_prev = 0

    def begin_session(self) -> None:
        self.counts, self.n_prev = {}, 0

    def policy(self) -> BeliefPlannerPolicy:
        sess = sess_key(self.counts, self.n_prev) if self.session_memory else sess_key({}, 0)

        def root(info: AInfo):
            model = PredictorModel(self.table, (info.moved, info.errand, info.cue), sess)
            return (1, "J", False, ((1.0, Particle("J", (), model, None)),))
        return BeliefPlannerPolicy(self.pool, root, self.name)

    def end_episode(self, policy: BeliefPlannerPolicy, trace: Trace) -> None:
        for k, v in episode_signature(policy.obs_log).items():
            self.counts[k] = self.counts.get(k, 0) + v
        self.n_prev += 1

    def type_posterior(self) -> Optional[dict[str, float]]:
        return None
