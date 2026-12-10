"""Sessions: N episodes with the same teammate, played by an agent that may adapt across them.

An ``Agent`` hands out one A policy per episode and sees the result afterwards. The exogenous
draws of a session depend only on (seed, condition-independent stream, type), so every agent
faces identical episodes (common random numbers).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

from .causal import sample_exos
from .env import APolicy, Obs, Params, Trace, run_episode
from .teammates import make_teammate


class Agent(Protocol):
    name: str

    def begin_session(self) -> None: ...

    def policy(self) -> APolicy: ...

    def end_episode(self, policy: APolicy, trace: Trace) -> None: ...

    def type_posterior(self) -> Optional[dict[str, float]]: ...


class StaticAgent:
    """Wraps a policy factory: no adaptation across episodes."""

    def __init__(self, name: str, factory) -> None:
        self.name, self.factory = name, factory

    def begin_session(self) -> None:
        pass

    def policy(self) -> APolicy:
        return self.factory()

    def end_episode(self, policy: APolicy, trace: Trace) -> None:
        pass

    def type_posterior(self) -> Optional[dict[str, float]]:
        return None


def session_seed(seed: int, btype: str, k: int) -> int:
    """Deterministic seed of session k with type ``btype`` under experiment seed ``seed``."""
    return zlib.crc32(f"{seed}/{btype}/{k}".encode())


@dataclass
class EpisodeRecord:
    episode: int
    success: bool
    reward: float
    msgs: int
    t_lift: Optional[int]
    p_true_type: Optional[float]


def run_session(env_params: Params, btype: str, n: int, agent: Agent, seed: int) -> list[EpisodeRecord]:
    """Play ``n`` episodes against one teammate of type ``btype``."""
    exos = sample_exos(seed, env_params, btype, n)
    agent.begin_session()
    out = []
    for i, exo in enumerate(exos):
        pol = agent.policy()
        tr = run_episode(env_params, exo, pol, make_teammate(btype, env_params))
        agent.end_episode(pol, tr)
        post = agent.type_posterior()
        out.append(EpisodeRecord(i, tr.success, tr.reward, tr.msgs, tr.t_lift,
                                 None if post is None else post.get(btype, 0.0)))
    return out


# --------------------------------------------------------------------------- A-observable summaries


def episode_signature(obs_log: Sequence[Obs]) -> dict[str, int]:
    """What A saw of B in one episode, as indicator features (used by B4's session memory):
    asked: B's ``ask`` arrived; wait1: B was still at J after step 1; went1: B had left J after
    step 1; same/diff: B's first corridor (when seen) was on the same / other side as A's."""
    sig = {"asked": 0, "wait1": 0, "went1": 0, "same": 0, "diff": 0}
    side = {"L1": "L", "R1": "R", "P1": "R"}
    a_first = b_first = None
    last_b = "J"
    for o in obs_log:
        if "ask" in o.inbox:
            sig["asked"] = 1
        if a_first is None and o.pos in side:
            a_first = side[o.pos]
        if o.t == 2 and o.other_pos is not None:
            sig["wait1" if o.other_pos == "J" else "went1"] = 1
        if o.other_pos is not None:
            if b_first is None and last_b == "J" and o.other_pos in side:
                b_first = side[o.other_pos]
            last_b = o.other_pos
    if b_first is not None and a_first is not None:
        sig["same" if b_first == a_first else "diff"] = 1
    return sig
