"""Tabular Q-learning: baseline B3 (raw observation history) and, later, our model-free variant.

B3 learns Q(s, a) where s is A's raw observation history within the episode: what A knows
before step 1 (crate moved, errand, cue) and, for every step so far, A's position, B's position
if visible, messages read and the message A sent. No belief, no type, no memory across
episodes. Actions are the planner's action set (feasible moves x {no message, truthful crate
message}), so B3 and the planners choose from the same options.

Training: episodic Q-learning (gamma = 1) with epsilon-greedy exploration, updated backwards
through each finished episode; per-step rewards reconstruct the shared team reward exactly.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Optional, Sequence

import numpy as np

from ..causal import sample_exo
from ..env import AInfo, Obs, Params, Trace, run_episode
from ..planner import Planner
from ..teammates import make_teammate

Action = tuple[str, Optional[str]]


def step_rewards(params: Params, tr: Trace) -> list[float]:
    """Per-step rewards that sum to ``tr.reward``."""
    n = len(tr.act_a)
    r = [0.0] * n
    for t, _s, _m, _d in tr.sent:
        r[t - 1] -= params.c_msg
    for t in range(1, n + 1):
        if tr.success and t == tr.t_lift:
            r[t - 1] += 1.0
        else:
            r[t - 1] -= 2 * params.c_step
    return r


class QPolicy:
    """Epsilon-greedy policy over a shared Q table; records (state, action) pairs."""

    uses_privileged = False

    def __init__(self, q: dict, params: Params, eps: float = 0.0, rng: Optional[random.Random] = None) -> None:
        self.q, self.params, self.eps = q, params, eps
        self.rng = rng or random.Random(0)
        self._planners: dict = {}

    def reset(self, info: AInfo) -> None:
        k = (info.moved, info.errand)
        if k not in self._planners:
            self._planners[k] = Planner(self.params, info.moved, info.errand)
        self.planner = self._planners[k]
        self.hist: tuple = (info.moved, info.errand, info.cue)
        self.visited = False
        self.last_msg: Optional[str] = None
        self.traj: list[tuple[tuple, Action, list[Action]]] = []

    def act(self, obs: Obs) -> Action:
        self.visited = self.visited or obs.pos == "C"
        self.hist = self.hist + ((obs.pos, obs.other_pos, obs.inbox, self.last_msg),)
        acts = self.planner.actions(obs.t, obs.pos, self.visited)
        qs = self.q.get(self.hist)
        if self.eps and self.rng.random() < self.eps:
            a = self.rng.choice(acts)
        elif qs is None:
            a = acts[0]
        else:
            a = max(acts, key=lambda x: (qs.get(x, 0.0), -acts.index(x)))
        self.traj.append((self.hist, a, acts))
        self.last_msg = a[1]
        return a


def q_update(q: dict, traj: list, rewards: list[float], alpha: float) -> None:
    """Backward episodic Q-learning update."""
    nxt = 0.0
    for (s, a, _acts), r in zip(reversed(traj), reversed(rewards)):
        qs = q.setdefault(s, {})
        old = qs.get(a, 0.0)
        qs[a] = old + alpha * (r + nxt - old)
        nxt = max(qs.values()) if qs else 0.0


def train_q(params: Params, types: Sequence[str], n_episodes: int, seed: int = 0, alpha: float = 0.1,
            eps_start: float = 0.3, eps_end: float = 0.02) -> dict:
    """Train B3 at ``params`` on teammates drawn uniformly from ``types``."""
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    q: dict = {}
    pol = QPolicy(q, params, eps_start, rng)
    for i in range(n_episodes):
        pol.eps = eps_start + (eps_end - eps_start) * i / max(1, n_episodes - 1)
        btype = types[i % len(types)]
        exo = sample_exo(nprng, params, btype)
        tr = run_episode(params, exo, pol, make_teammate(btype, params))
        q_update(q, pol.traj, step_rewards(params, tr), alpha)
    return q


def evaluate_q(q: dict, params: Params, types: Sequence[str], n_episodes: int, seed: int) -> float:
    """Mean return of the greedy policy (validation for tuning)."""
    nprng = np.random.default_rng(seed)
    pol = QPolicy(q, params, 0.0)
    tot = 0.0
    for i in range(n_episodes):
        btype = types[i % len(types)]
        exo = sample_exo(nprng, params, btype)
        tot += run_episode(params, exo, pol, make_teammate(btype, params)).reward
    return tot / n_episodes


def tune_and_train_q(params: Params, types: Sequence[str], n_episodes: int, seed: int = 0,
                     alphas: Sequence[float] = (0.05, 0.2), n_val: int = 20000) -> tuple[dict, dict]:
    """Small tuning budget: one training run per alpha, pick by validation return."""
    scores, tables = {}, {}
    for a in alphas:
        tables[a] = train_q(params, types, n_episodes, seed, alpha=a)
        scores[a] = evaluate_q(tables[a], params, types, n_val, seed + 1)
    best = max(scores, key=scores.get)
    return tables[best], {"alpha_scores": scores, "best_alpha": best, "states": len(tables[best])}
