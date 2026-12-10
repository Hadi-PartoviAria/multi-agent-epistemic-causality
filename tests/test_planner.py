"""Exact belief-space planner, true oracle and milestone-2 agents."""

import itertools

import pytest

from htl.agents.action_predictor import PredictorModel, train_predictor
from htl.agents.model_based import ModelBasedAgent
from htl.agents.q_learning import QPolicy, step_rewards, train_q
from htl.agents.scripted import library_oracle_policy, strategy_library
from htl.causal import exact_cell_table, replay, sample_exos
from htl.env import AInfo, Obs, Params
from htl.experiments.library import best_table, library_values
from htl.experiments.metrics import summarize
from htl.planner import PlannerPool, dp_oracle, root_node
from htl.session import episode_signature, run_session, session_seed

EASY = Params(v=0.5, rho=0.9)
MAIN = Params(v=0.2, rho=0.7)


def test_dp_root_value_matches_exact_evaluation():
    """The planner's value equals the exactly enumerated return of the policy it plays."""
    pool = PlannerPool(EASY)
    for btype in ("T1", "T4"):
        rows = exact_cell_table(EASY, btype, lambda: dp_oracle(pool))
        realized = summarize(rows)["return"]
        predicted = 0.0
        for m, v, c, e in itertools.product((True, False), repeat=4):
            p = ((EASY.p_move if m else 1 - EASY.p_move) * (EASY.v if v else 1 - EASY.v)
                 * (EASY.q if c else 1 - EASY.q) * (EASY.p_err if e else 1 - EASY.p_err))
            cue = v if c else not v
            info = AInfo(m, e, cue, EASY)
            predicted += p * pool.get(m, e).value(root_node(EASY, info, {btype: 1.0}, v))[0]
        assert realized == pytest.approx(predicted, abs=1e-9)


def test_true_oracle_beats_library_oracle():
    lib = strategy_library()
    vals = library_values(MAIN, ("T1", "T2"), lib)
    tab = best_table(vals, ["type", "moved", "errand", "view", "cue"], lib)
    pool = PlannerPool(MAIN)
    for btype in ("T1", "T2"):
        dp = summarize(exact_cell_table(MAIN, btype, lambda: dp_oracle(pool)))["return"]
        lo = summarize(exact_cell_table(MAIN, btype, lambda: library_oracle_policy(tab)))["return"]
        assert dp >= lo - 1e-12


def test_model_based_identifies_type():
    agent = ModelBasedAgent(MAIN, ["T1", "T2", "T3", "T4"], key_decimals=3)
    for btype in ("T1", "T3"):
        recs = run_session(MAIN, btype, 12, agent, session_seed(0, btype, 0))
        post = agent.type_posterior()
        assert max(post, key=post.get) == btype and post[btype] > 0.6
        assert all(0 <= r.p_true_type <= 1 for r in recs)


def test_q_learning_rewards_and_policy():
    exos = sample_exos(0, MAIN, "T4", 30)
    q = train_q(MAIN, ["T1", "T2", "T3", "T4"], 2000, seed=0)
    for exo in exos:
        tr = replay(MAIN, exo, lambda: QPolicy(q, MAIN))
        assert sum(step_rewards(MAIN, tr)) == pytest.approx(tr.reward)


def test_b4_predictor_distribution():
    tab, scores = train_predictor(MAIN, ["T1", "T2", "T3", "T4"], 600, seed=0)
    assert tab.k_min in scores
    model = PredictorModel(tab, (True, False, False), (0, 0, 0, 0, 0, 0))
    outs = model.step(Obs(1, "J", "J", (), None))
    assert sum(q for q, *_ in outs) == pytest.approx(1.0)
    assert all(m2.key() != model.key() for _q, m2, _a, _m in outs)


def test_episode_signature():
    obs = [Obs(1, "J", "J", (), None), Obs(2, "R1", "J", ("ask",), None),
           Obs(3, "R2", None, (), None)]
    sig = episode_signature(obs)
    assert sig["asked"] == 1 and sig["wait1"] == 1 and sig["went1"] == 0
