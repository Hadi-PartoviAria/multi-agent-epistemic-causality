"""Metrics over weighted episode outcomes and confidence intervals across seeds."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from ..env import Exo, Trace

# two-sided 97.5% t quantiles for df = 1..30
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
         2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
         2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def summarize(rows: Iterable[tuple[float, Exo, Trace]]) -> dict[str, float]:
    """Weighted metrics of (weight, exo, trace) rows (weights need not be normalized).

    * on_time: P(lift by D)
    * msgs_per_lift: messages by either robot / lifts (A_msgs_per_lift: A's only)
    * steps_to_lift: mean lift step among successful episodes
    * return: mean shared reward"""
    w_tot = s = msgs = a_msgs = steps = ret = 0.0
    for w, _exo, tr in rows:
        w_tot += w
        s += w * tr.success
        msgs += w * tr.msgs
        a_msgs += w * tr.msgs_a
        ret += w * tr.reward
        if tr.success:
            steps += w * tr.t_lift
    return {
        "on_time": s / w_tot,
        "msgs_per_lift": msgs / s if s else math.nan,
        "A_msgs_per_lift": a_msgs / s if s else math.nan,
        "steps_to_lift": steps / s if s else math.nan,
        "return": ret / w_tot,
    }


def mean_ci(x: Sequence[float]) -> tuple[float, float]:
    """Mean and half-width of the 95% t confidence interval."""
    a = np.asarray(x, dtype=float)
    n = len(a)
    if n < 2:
        return float(a.mean()), math.nan
    t = _T975[n - 2] if n - 1 <= len(_T975) else 1.96
    return float(a.mean()), float(t * a.std(ddof=1) / math.sqrt(n))
