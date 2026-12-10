"""Belief bases with SAT entailment and probability over worlds (BEQRM style, written fresh).

A robot's explicit belief base Phi is a set of propositional formulas. Together with shared
domain axioms Gamma it determines:

* implicit beliefs: formulas entailed by Phi and Gamma (checked with python-sat, or by plain
  enumeration; both backends must agree);
* a probability over the worlds (satisfying assignments) of Phi and Gamma, from independent
  atom priors restricted to those worlds. SAT removes impossible worlds; the weights rank the rest.

Depth. A's first-order beliefs are about the world (m, e, v, deliveries). A's second-order beliefs
are about B's belief, written with the atom ``Bm`` ("B believes the crate is at RB"). B's belief
about A's policy ("A reports every move") is the first-order atom ``reports`` about A's behaviour.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Union

from pysat.solvers import Minisat22

# --------------------------------------------------------------------------- formulas


@dataclass(frozen=True)
class Atom:
    name: str


@dataclass(frozen=True)
class Not:
    f: "Formula"


@dataclass(frozen=True)
class And:
    fs: tuple["Formula", ...]


@dataclass(frozen=True)
class Or:
    fs: tuple["Formula", ...]


@dataclass(frozen=True)
class Implies:
    a: "Formula"
    b: "Formula"


@dataclass(frozen=True)
class Iff:
    a: "Formula"
    b: "Formula"


@dataclass(frozen=True)
class Const:
    value: bool


Formula = Union[Atom, Not, And, Or, Implies, Iff, Const]
TRUE, FALSE = Const(True), Const(False)


def A(name: str) -> Atom:
    return Atom(name)


def AND(*fs: Formula) -> Formula:
    return And(tuple(fs))


def OR(*fs: Formula) -> Formula:
    return Or(tuple(fs))


def atoms_of(f: Formula) -> set[str]:
    """Atom names in a formula."""
    if isinstance(f, Atom):
        return {f.name}
    if isinstance(f, Const):
        return set()
    if isinstance(f, Not):
        return atoms_of(f.f)
    if isinstance(f, (And, Or)):
        return set().union(*(atoms_of(g) for g in f.fs)) if f.fs else set()
    return atoms_of(f.a) | atoms_of(f.b)


def evaluate(f: Formula, w: Mapping[str, bool]) -> bool:
    """Truth value of ``f`` in world ``w``."""
    if isinstance(f, Atom):
        return w[f.name]
    if isinstance(f, Const):
        return f.value
    if isinstance(f, Not):
        return not evaluate(f.f, w)
    if isinstance(f, And):
        return all(evaluate(g, w) for g in f.fs)
    if isinstance(f, Or):
        return any(evaluate(g, w) for g in f.fs)
    if isinstance(f, Implies):
        return (not evaluate(f.a, w)) or evaluate(f.b, w)
    return evaluate(f.a, w) == evaluate(f.b, w)


class _Tseitin:
    """Equisatisfiable CNF with full (two-way) definitions, so auxiliary variables are functions
    of the atoms and model projection onto atoms is exact."""

    def __init__(self, atom_ids: dict[str, int]) -> None:
        self.ids = atom_ids
        self.next = max(atom_ids.values(), default=0) + 1
        self.clauses: list[list[int]] = []
        self.cache: dict[Formula, int] = {}

    def lit(self, f: Formula) -> int:
        if isinstance(f, Atom):
            return self.ids[f.name]
        if f in self.cache:
            return self.cache[f]
        x = self.next
        self.next += 1
        c = self.clauses
        if isinstance(f, Const):
            c.append([x] if f.value else [-x])
        elif isinstance(f, Not):
            a = self.lit(f.f)
            c += [[-x, -a], [x, a]]
        elif isinstance(f, And):
            ls = [self.lit(g) for g in f.fs]
            c += [[-x, l] for l in ls] + [[x] + [-l for l in ls]]
        elif isinstance(f, Or):
            ls = [self.lit(g) for g in f.fs]
            c += [[x, -l] for l in ls] + [[-x] + ls]
        elif isinstance(f, Implies):
            a, b = self.lit(f.a), self.lit(f.b)
            c += [[-x, -a, b], [x, a], [x, -b]]
        else:  # Iff
            a, b = self.lit(f.a), self.lit(f.b)
            c += [[-x, -a, b], [-x, a, -b], [x, a, b], [x, -a, -b]]
        self.cache[f] = x
        return x


# --------------------------------------------------------------------------- belief base


class BeliefBase:
    """Explicit beliefs Phi plus axioms Gamma, with entailment and world probabilities.

    ``backend`` is ``"sat"`` (python-sat) or ``"enum"`` (plain enumeration). Atoms without a
    prior get weight 1 for both values, i.e. a uniform split over the open completions."""

    def __init__(self, axioms: Iterable[Formula] = (), priors: Optional[Mapping[str, float]] = None,
                 backend: str = "sat", atoms: Iterable[str] = ()) -> None:
        if backend not in ("sat", "enum"):
            raise ValueError(backend)
        self.backend = backend
        self.axioms = list(axioms)
        self.phi: list[Formula] = []
        self.priors = dict(priors or {})
        self.extra_atoms = set(atoms)

    def tell(self, *fs: Formula) -> "BeliefBase":
        self.phi.extend(fs)
        return self

    def copy(self) -> "BeliefBase":
        bb = BeliefBase(self.axioms, self.priors, self.backend, self.extra_atoms)
        bb.phi = list(self.phi)
        return bb

    # -- worlds --------------------------------------------------------------------------
    def atoms(self, *extra: Formula) -> list[str]:
        s = set(self.extra_atoms) | set(self.priors)
        for f in [*self.axioms, *self.phi, *extra]:
            s |= atoms_of(f)
        return sorted(s)

    def _sat_models(self, names: list[str], constraints: list[Formula]) -> list[dict[str, bool]]:
        ids = {n: i + 1 for i, n in enumerate(names)}
        ts = _Tseitin(ids)
        ts.clauses += [[i, -i] for i in ids.values()]      # register every atom with the solver
        for f in constraints:
            ts.clauses.append([ts.lit(f)])
        models = []
        with Minisat22(bootstrap_with=ts.clauses) as s:
            while s.solve():
                model = s.get_model()
                w = {n: model[ids[n] - 1] > 0 for n in names}
                models.append(w)
                s.add_clause([-ids[n] if w[n] else ids[n] for n in names])
        return models

    def worlds(self, *extra_atoms_from: Formula) -> list[dict[str, bool]]:
        """Satisfying assignments of Phi and Gamma over all atoms in play."""
        names = self.atoms(*extra_atoms_from)
        cons = self.axioms + self.phi
        if self.backend == "sat":
            ws = self._sat_models(names, cons)
        else:
            ws = []
            for vals in itertools.product((False, True), repeat=len(names)):
                w = dict(zip(names, vals))
                if all(evaluate(f, w) for f in cons):
                    ws.append(w)
        return sorted(ws, key=lambda w: tuple(w[n] for n in names))

    def consistent(self) -> bool:
        if self.backend == "sat":
            return self._satisfiable(self.axioms + self.phi)
        return bool(self.worlds())

    def _satisfiable(self, cons: list[Formula]) -> bool:
        names = self.atoms(*cons)
        ids = {n: i + 1 for i, n in enumerate(names)}
        ts = _Tseitin(ids)
        for f in cons:
            ts.clauses.append([ts.lit(f)])
        with Minisat22(bootstrap_with=ts.clauses) as s:
            return s.solve()

    def entails(self, f: Formula) -> bool:
        """Phi, Gamma |= f (vacuously true when Phi and Gamma are inconsistent)."""
        if self.backend == "sat":
            return not self._satisfiable(self.axioms + self.phi + [Not(f)])
        return all(evaluate(f, w) for w in self.worlds(f))

    # -- probability ---------------------------------------------------------------------
    def _completions(self, w: Mapping[str, bool], names: list[str]) -> int:
        """Number of assignments of the derived atoms (no prior) that satisfy Gamma when the
        root atoms (with a prior) are fixed as in ``w``. Phi is not used: it is evidence."""
        roots = tuple(sorted((n, w[n]) for n in self.priors))
        key = (roots, tuple(names))
        cache = self.__dict__.setdefault("_ccache", {})
        if key in cache:
            return cache[key]
        derived = [n for n in names if n not in self.priors]
        if self.backend == "sat":
            ids = {n: i + 1 for i, n in enumerate(names)}
            ts = _Tseitin(ids)
            ts.clauses += [[i, -i] for i in ids.values()]
            for f in self.axioms:
                ts.clauses.append([ts.lit(f)])
            assum = [ids[n] if val else -ids[n] for n, val in roots]
            count = 0
            with Minisat22(bootstrap_with=ts.clauses) as s:
                while s.solve(assumptions=assum):
                    count += 1
                    if not derived:
                        break
                    model = s.get_model()
                    s.add_clause([-ids[n] if model[ids[n] - 1] > 0 else ids[n] for n in derived])
        else:
            count = 0
            base = dict(roots)
            for vals in itertools.product((False, True), repeat=len(derived)):
                ww = {**base, **dict(zip(derived, vals))}
                count += all(evaluate(f, ww) for f in self.axioms)
        cache[key] = count
        return count

    def weight(self, w: Mapping[str, bool], names: Optional[list[str]] = None) -> float:
        """Generative weight of a world: root atoms (those with a prior) are independent draws;
        derived atoms are uniform over the completions Gamma allows given the roots. Phi then
        acts as evidence (worlds outside Phi are dropped and the rest renormalized)."""
        p = 1.0
        for n, pr in self.priors.items():
            p *= pr if w[n] else (1.0 - pr)
        if p == 0.0:
            return 0.0
        c = self._completions(w, names or sorted(w))
        return p / c if c else 0.0

    def prob(self, f: Formula, given: Optional[Formula] = None) -> float:
        """P(f | Phi, Gamma[, given])."""
        extra = [f] + ([given] if given is not None else [])
        names = self.atoms(*extra)
        ws = self.worlds(*extra)
        if given is not None:
            ws = [w for w in ws if evaluate(given, w)]
        wts = [self.weight(w, names) for w in ws]
        z = sum(wts)
        if z == 0:
            raise ValueError("no world with positive weight")
        return sum(x for x, w in zip(wts, ws) if evaluate(f, w)) / z


# --------------------------------------------------------------------------- domain

m, v, e = A("m"), A("v"), A("e")             # crate at RB, B saw the conveyor, A has an errand
sR, rR, sL, rL = A("sent_R"), A("recv_R"), A("sent_L"), A("recv_L")
lane, r1, l1 = A("lane"), A("enter_R1"), A("enter_L1")   # A's first corridor entry
Bm = A("B_believes_m")                       # depth 2 for A: B's belief
trusts = A("B_trusts_radio")
reports = A("A_reports_moves")               # B's first-order belief about A's behaviour


def domain_axioms() -> list[Formula]:
    """Gamma, shared by both robots."""
    return [
        Implies(lane, m),                                  # pickup-lane rule
        Implies(rR, sR), Implies(rL, sL),                  # no spontaneous deliveries
        Implies(sR, m), Implies(sL, Not(m)),               # A reports truthfully
        Not(AND(sR, sL)),
        OR(AND(lane, Not(r1), Not(l1)), AND(r1, Not(lane), Not(l1)),
           AND(l1, Not(lane), Not(r1))),                   # exactly one first corridor
        Implies(AND(Not(m), Not(e)), l1),                  # A goes left iff nothing to do on the right
        Implies(l1, AND(Not(m), Not(e))),
        Implies(AND(v, m), Bm), Implies(AND(v, Not(m)), Not(Bm)),   # B's own view
        Implies(AND(rR, trusts), Bm), Implies(AND(rL, trusts), Not(Bm)),  # trusted messages
    ]


def default_priors(params) -> dict[str, float]:
    """Priors of the root atoms. Deliveries get rho (Gamma makes them conditional on sending);
    A's own actions get 0.5 placeholders (A always tells them); ``B_trusts_radio`` gets 0.75
    (T1, T2 and T4 of the four training types). ``B_believes_m`` is derived (no prior)."""
    return {"m": params.p_move, "v": params.v, "e": params.p_err,
            "recv_R": params.rho, "recv_L": params.rho,
            "sent_R": 0.5, "sent_L": 0.5, "lane": 0.5, "enter_R1": 0.5, "enter_L1": 0.5,
            "B_trusts_radio": 0.75}


def a_belief_base(params, moved: bool, errand: bool, backend: str = "sat") -> BeliefBase:
    """A's belief base at the start of the decision phase (before choosing actions)."""
    bb = BeliefBase(domain_axioms(), default_priors(params), backend,
                    atoms=[a.name for a in (m, v, e, sR, rR, sL, rL, lane, r1, l1, Bm, trusts)])
    bb.tell(m if moved else Not(m), e if errand else Not(e))
    return bb


def silence_reader_axiom() -> Formula:
    """T4's first-order belief about A's behaviour: if A reports moves, silence means no move."""
    return Implies(AND(reports, Not(rR)), Not(m))
