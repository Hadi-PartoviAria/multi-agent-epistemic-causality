"""Our method, model-based variant.

Information state: A's belief over particles (B's type in T1..T4, B's view, B's position and
unread messages, B's internal belief state), filtered exactly with every observation using the
scripted causal models of the teammate types. Each step A plays the action that maximizes
expected return under that belief (exact expectimax, ``htl.planner``); this is the decision query
E[lift | do(a), A's observations] - cost(a) evaluated for every available action and continued
optimally. The type posterior carries over across the episodes of a session.

The planner uses the *training* parameters (main regime); at test time the environment may
differ (transfer tests) and the model is not re-fitted.
"""

from __future__ import annotations

from typing import Optional, Sequence

from ..env import Params, Trace
from ..planner import BeliefPlannerPolicy, PlannerPool, typed_policy


class ModelBasedAgent:
    """Bayes-adaptive (across episodes) belief planner over the training teammate types."""

    def __init__(self, model_params: Params, types: Sequence[str], eps: float = 0.02,
                 name: str = "Ours-MB", learn: bool = True, key_decimals: int = 10,
                 max_memo: Optional[int] = None) -> None:
        self.pool = PlannerPool(model_params, key_decimals, max_memo)
        self.types = list(types)
        self.eps = eps
        self.name = name
        self.learn = learn
        self.post: dict[str, float] = {}

    def begin_session(self) -> None:
        self.post = {t: 1.0 / len(self.types) for t in self.types}

    def policy(self) -> BeliefPlannerPolicy:
        return typed_policy(self.pool, dict(self.post), self.name)

    def end_episode(self, policy: BeliefPlannerPolicy, trace: Trace) -> None:
        if not self.learn:
            return
        tags = policy.end_episode(trace.success)
        post = {t: 0.0 for t in self.types}
        for (btype, _view), w in tags.items():
            post[btype] += w
        k = len(self.types)
        self.post = {t: (1 - self.eps) * post[t] + self.eps / k for t in self.types}

    def type_posterior(self) -> Optional[dict[str, float]]:
        return dict(self.post)
