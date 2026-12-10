"""Belief bases: SAT and enumeration backends agree; domain axioms behave as intended."""

import random

import pytest

from htl.beliefs import (
    AND, OR, A, Bm, BeliefBase, Iff, Implies, Not, a_belief_base, domain_axioms, e, lane, m,
    rR, reports, sR, silence_reader_axiom, trusts, v,
)
from htl.env import Params

P = Params()
NAMES = ["a", "b", "c", "d", "x"]


def rand_formula(rng: random.Random, depth: int):
    if depth == 0 or rng.random() < 0.25:
        f = A(rng.choice(NAMES))
        return Not(f) if rng.random() < 0.3 else f
    k = rng.randrange(5)
    sub = lambda: rand_formula(rng, depth - 1)  # noqa: E731
    if k == 0:
        return Not(sub())
    if k == 1:
        return AND(sub(), sub())
    if k == 2:
        return OR(sub(), sub(), sub())
    if k == 3:
        return Implies(sub(), sub())
    return Iff(sub(), sub())


def test_backends_agree_random():
    rng = random.Random(0)
    priors = {"a": 0.3, "b": 0.6, "x": 0.9}
    checked = 0
    for _ in range(150):
        kb = [rand_formula(rng, 3) for _ in range(rng.randrange(1, 4))]
        bases = [BeliefBase([], priors, b, atoms=NAMES).tell(*kb) for b in ("sat", "enum")]
        assert bases[0].worlds() == bases[1].worlds()
        assert bases[0].consistent() == bases[1].consistent()
        for _ in range(4):
            q = rand_formula(rng, 3)
            assert bases[0].entails(q) == bases[1].entails(q)
            if bases[0].consistent() and sum(bases[0].weight(w) for w in bases[0].worlds()) > 0:
                assert bases[0].prob(q) == pytest.approx(bases[1].prob(q))
                checked += 1
    assert checked > 100


@pytest.mark.parametrize("backend", ["sat", "enum"])
def test_domain_entailments(backend):
    kb = a_belief_base(P, moved=True, errand=False, backend=backend)
    assert kb.entails(m) and not kb.entails(Bm)
    assert kb.copy().tell(v).entails(Bm)                           # B saw the move
    assert kb.copy().tell(rR, trusts).entails(Bm)                  # trusted message received
    assert kb.copy().tell(Not(v), Not(rR)).entails(Bm) is False
    assert kb.copy().tell(sR).prob(rR) == pytest.approx(P.rho)
    assert kb.prob(Bm, given=AND(v, trusts)) == pytest.approx(1.0)
    left = a_belief_base(P, moved=False, errand=False, backend=backend)
    assert not left.copy().tell(lane).consistent()                 # lane rule
    assert left.entails(A("enter_L1"))


@pytest.mark.parametrize("backend", ["sat", "enum"])
def test_second_order_probability(backend):
    """A's estimate of B's belief: P(Bm | moved, no message) comes from P(v)."""
    kb = a_belief_base(P, moved=True, errand=False, backend=backend).tell(Not(sR))
    # Bm is forced true when v; free (uniform) when not v
    assert kb.prob(Bm) == pytest.approx(P.v + (1 - P.v) * 0.5)


def test_silence_reader_axiom():
    b = BeliefBase(domain_axioms(), backend="sat").tell(silence_reader_axiom(), reports, Not(rR))
    assert b.entails(Not(m))
    assert not BeliefBase(domain_axioms()).tell(Not(rR)).entails(Not(m))


def test_world_count_small():
    kb = a_belief_base(P, moved=True, errand=True)
    assert 0 < len(kb.worlds()) < 100
    assert kb.entails(e)
