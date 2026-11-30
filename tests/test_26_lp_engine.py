"""The LP engine (engine='lp'): designs enumerated with LPs over the model, genes kept out of it.

Every problem is solved by the MILP path and by the LP engine, and the two have to agree: on the
set of designs for the MCS problems, on the optimal value for the optimisation problems.
"""
from .test_01_load_models_and_solvers import model_small_example, model_weak_coupling, model_gpr
import numpy as np
import pytest
import straindesign as sd
from straindesign.names import *
from straindesign.lp_enumeration import BoolLayer, BoundFacts, _blocking_sets, build_problem, gpr_blocked_formula, bits, mask


def _sets(sol, genes=False):
    if sol.is_lazy:
        sol.expand_all()
    sds = sol.gene_sd if genes else sol.reaction_sd
    return sorted(sorted(k for k, v in d.items() if v != 0) for d in sds)


def _both(model, modules, solver, engine='lp', genes=False, **kw):
    kw = dict(sd_modules=modules, solution_approach=POPULATE, solver=solver, gene_kos=genes, **kw)
    return sd.compute_strain_designs(model, **kw), sd.compute_strain_designs(model, engine=engine, **kw)


def test_blocking_sets_follow_the_rule():
    index = {'a': 0, 'b': 1, 'c': 2, 'd': 3}
    cost = [1.0] * 4
    # isozymes: both have to go; a complex: any subunit does
    assert _blocking_sets(gpr_blocked_formula('a or b', index), cost, 3) == [mask([0, 1])]
    assert sorted(_blocking_sets(gpr_blocked_formula('a and b', index), cost, 3)) == [1, 2]
    # (a and b) or (c and d): one subunit of each complex
    sets = _blocking_sets(gpr_blocked_formula('(a and b) or (c and d)', index), cost, 3)
    assert sorted(sorted(bits(J)) for J in sets) == [[0, 2], [0, 3], [1, 2], [1, 3]]
    # the budget cuts the list short, and a gene that cannot be knocked out protects its isozyme partner
    assert _blocking_sets(gpr_blocked_formula('a or b or c', index), cost, 2) == []
    assert gpr_blocked_formula('a or x', index) is False
    assert gpr_blocked_formula('a and x', index) == 0


def test_layer_extends_blocked_atoms():
    layer = BoolLayer([1.0, 1.0, 1.0], [0, ('and', [0, 1]), ('or', [1, 2])], 3)
    assert layer.X(mask([0])) == mask([0])
    assert layer.extend(mask([0]), mask([0]), mask([1])) == mask([0, 1, 2])
    assert layer.singles(1, mask([0])) == mask([1])
    assert layer.completions(1, 0, 3) == [mask([0, 1])]


def test_reaction_target_with_rule_is_blocked_either_way():
    """A reaction that can be knocked out itself and has a rule over knockable genes is blocked
    by its own knockout and by the genes, as is a target without rule that the compression lumps
    with a reaction that has one."""
    import cobra
    from straindesign.lp_enumeration import _atoms_and_layer
    model = cobra.Model('either_way')
    a, b = cobra.Metabolite('A', compartment='c'), cobra.Metabolite('B', compartment='c')
    up, conv, ex = cobra.Reaction('up', upper_bound=10), cobra.Reaction('conv', lower_bound=2,
                                                                        upper_bound=10), cobra.Reaction('ex', upper_bound=10)
    up.add_metabolites({a: 1})
    conv.add_metabolites({a: -1, b: 1})
    ex.add_metabolites({b: -1})
    model.add_reactions([up, conv, ex])
    conv.gene_reaction_rule = 'g1 and g2'
    names, layer, atom_rxn = _atoms_and_layer(model, {'conv': 2.0, 'ex': 1.0}, {'g1': 1.0, 'g2': 1.0}, 3, 'id')
    assert names == ['g1', 'g2', 'conv', 'ex'] and atom_rxn == [1, 2]
    assert sorted(layer.block[0]) == [mask([0]), mask([1]), mask([2])] and layer.block[1] == [mask([3])]
    # 'up' has no rule and is a target; the compression lumps it with 'conv', whose genes then block it too
    modules = [sd.SDModule(model, SUPPRESS, constraints=['ex >= 1'])]
    for compress in (True, False):
        sol = sd.compute_strain_designs(model,
                                        sd_modules=modules,
                                        solution_approach=POPULATE,
                                        max_cost=2,
                                        solver=GLPK,
                                        engine='lp',
                                        gene_kos=True,
                                        ko_cost={'up': 2.0},
                                        compress=compress)
        assert _sets(sol, True) == [['g1'], ['g2'], ['up']]


def test_bound_facts_keep_the_best_per_set():
    facts = BoundFacts(8)
    facts.add_lower(mask([0, 1]), 2.0)
    facts.add_lower(mask([0, 1]), 3.0)
    facts.add_lower(mask([2]), 5.0)
    facts.add_upper(mask([4]), 4.0)
    facts.add_upper(0, 9.0)
    assert facts.bounds(0) == (5.0, mask([2]), 9.0, 0)
    assert facts.bounds(mask([2, 4])) == (3.0, mask([0, 1]), 4.0, mask([4]))
    assert facts.bounds(mask([0, 2]))[0] == -np.inf
    facts.clear_lower()
    assert facts.bounds(mask([4]))[::2] == (-np.inf, 4.0)


@pytest.mark.parametrize('exact', [False, True])
def test_an_optimum_carries_over_to_other_blocked_sets(curr_solver, model_weak_coupling, exact):
    """The flux of an optimum is a lower bound wherever its atoms are spared, and the blocked atoms
    with a reduced cost of the right sign carry the upper bound on their own."""
    if exact and curr_solver != GLPK:
        pytest.skip('the exact backend is one')
    modules = [sd.SDModule(model_weak_coupling, SUPPRESS, inner_objective="r_BM", constraints=["r_P - 0.4 r_S <= 0", "r_S >= 0.1"])]
    ko_cost = {r.id: 1.0 for r in model_weak_coupling.reactions}
    _, layer, mods, _, _ = build_problem(model_weak_coupling, modules, ko_cost, None, 4, curr_solver, exact=exact)
    R, everything = mods[0].inner, (1 << layer.nA) - 1
    rng, n_cores = np.random.default_rng(1), 0
    for _ in range(40):
        X = mask(a for a in range(layer.nA) if rng.random() < 0.3)
        val, W, C = R.maximize(0, X)
        if val is None:
            continue
        assert not W & X and C & X == C
        assert R.maximize(0, C)[0] <= val + 1e-7  # the core alone holds the optimum down
        assert R.maximize(0, everything & ~W)[0] >= val - 1e-7  # the flux survives whatever else is blocked
        n_cores += C != X
    assert n_cores  # the cores are smaller than the blocked sets they come from


def test_mcs_suppress(curr_solver, model_small_example):
    modules = [sd.SDModule(model_small_example, SUPPRESS, constraints=["R3 - 0.5 R1 <= 0.0", "R2 <= 0", "R1 >= 0.1"])]
    ref, lp = _both(model_small_example, modules, curr_solver, max_cost=4)
    assert lp.status == OPTIMAL
    assert _sets(lp) == _sets(ref) and len(_sets(lp)) > 1


def test_mcs_suppress_protect(curr_solver, model_small_example):
    modules = [
        sd.SDModule(model_small_example, SUPPRESS, constraints=["1.0 R3 - 0.5 R1 - 0.5 R2 <= 0.0 ", "1.0 R2 >= 0.0 ", "1.0 R1 >= 0.1 "]),
        sd.SDModule(model_small_example, PROTECT, constraints=["1.0 R3 >= 1.0 "])
    ]
    ref, lp = _both(model_small_example, modules, curr_solver, max_cost=4)
    assert _sets(lp) == _sets(ref) and len(_sets(lp)) > 1


def test_mcs_genes(curr_solver, model_gpr):
    modules = [
        sd.SDModule(model_gpr, SUPPRESS, constraints=["1.0 rd_ex >= 1.0 "]),
        sd.SDModule(model_gpr, PROTECT, constraints=[[{
            'r_bm': 1.0
        }, '>=', 1.0]])
    ]
    ref, lp = _both(model_gpr, modules, curr_solver, genes=True, max_cost=4)
    assert _sets(lp, True) == _sets(ref, True) and len(_sets(lp, True)) > 1


def test_mcs_inner_objective(curr_solver, model_weak_coupling):
    modules = [
        sd.SDModule(model_weak_coupling, SUPPRESS, inner_objective="r_BM", constraints=["r_P - 0.4 r_S <= 0", "r_S >= 0.1"]),
        sd.SDModule(model_weak_coupling, PROTECT, constraints=["r_BM >= 0.2"])
    ]
    ref, lp = _both(model_weak_coupling, modules, curr_solver, max_cost=4)
    assert _sets(lp) == _sets(ref) and len(_sets(lp)) > 1


def test_exact_engine_matches(model_small_example, model_weak_coupling):
    modules = [sd.SDModule(model_small_example, SUPPRESS, constraints=["R3 - 0.5 R1 <= 0.0", "R2 <= 0", "R1 >= 0.1"])]
    ref, lp = _both(model_small_example, modules, GLPK, engine='lp_exact', max_cost=4)
    assert _sets(lp) == _sets(ref)
    modules = [
        sd.SDModule(model_weak_coupling, SUPPRESS, inner_objective="r_BM", constraints=["r_P - 0.4 r_S <= 0", "r_S >= 0.1"]),
        sd.SDModule(model_weak_coupling, PROTECT, constraints=["r_BM >= 0.2"])
    ]
    ref, lp = _both(model_weak_coupling, modules, GLPK, engine='lp_exact', max_cost=4)
    assert _sets(lp) == _sets(ref)


@pytest.mark.parametrize('module, value', [
    (dict(module_type=OPTKNOCK, outer_objective='r_P', inner_objective='r_BM', constraints='r_BM >= 1'), 5.0),
    (dict(module_type=ROBUSTKNOCK, outer_objective='r_P', inner_objective='r_BM', constraints='r_BM >= 1'), 5.0),
    (dict(module_type=OPTCOUPLE, prod_id='r_P', inner_objective='r_BM', min_gcp=1.0), 5.0),
])
def test_optimisation_modules(curr_solver, model_weak_coupling, module, value):
    modules = [sd.SDModule(model_weak_coupling, **module)]
    lp = sd.compute_strain_designs(model_weak_coupling,
                                   sd_modules=modules,
                                   solution_approach=BEST,
                                   max_cost=4,
                                   solver=curr_solver,
                                   engine='lp')
    assert lp.status == OPTIMAL and len(lp.reaction_sd) == 1
    assert abs(lp.objective_value - value) < 1e-5


def test_exact_engine_proves_that_nothing_beats_the_best(model_weak_coupling):
    """The last pass of an optimisation problem ends with proofs that no design beats the best one
    by more than a millionth: proofs with large multipliers, on thresholds that are no integers
    and that GLPK's exact simplex therefore rounds. They have to be accepted as the proofs they are."""
    modules = [sd.SDModule(model_weak_coupling, OPTKNOCK, outer_objective='r_P', inner_objective='r_BM', constraints='r_BM >= 1')]
    lp = sd.compute_strain_designs(model_weak_coupling,
                                   sd_modules=modules,
                                   solution_approach=BEST,
                                   max_cost=4,
                                   solver=GLPK,
                                   engine='lp_exact')
    assert lp.status == OPTIMAL and len(lp.reaction_sd) == 1
    assert abs(lp.objective_value - 5.0) < 1e-5


def test_robustknock_constraint_holds_at_the_guaranteed_value(curr_solver, model_weak_coupling):
    """A constraint on the product is met only by the designs that guarantee it, as in the MILP
    formulation: the best guarantee on this network is 5."""

    def run(constraints):
        modules = [sd.SDModule(model_weak_coupling, ROBUSTKNOCK, outer_objective='r_P', inner_objective='r_BM', constraints=constraints)]
        return sd.compute_strain_designs(model_weak_coupling,
                                         sd_modules=modules,
                                         solution_approach=BEST,
                                         max_cost=4,
                                         solver=curr_solver,
                                         engine='lp')

    met = run(['r_P >= 4', 'r_BM >= 0.5'])
    assert met.status == OPTIMAL and abs(met.objective_value - 5.0) < 1e-5
    asked_too_much = run(['r_P >= 6'])
    assert asked_too_much.status == INFEASIBLE and not asked_too_much.reaction_sd
    # a cap on the product caps the value
    assert abs(run(['r_P <= 3']).objective_value - 3.0) < 1e-5


def _signed(sol):
    return sorted(sorted((k, v) for k, v in d.items() if v != 0) for d in sol.reaction_sd)


def test_knock_ins(curr_solver, model_small_example):
    """A reaction with a knock-in cost is absent unless it is knocked in; designs mix both kinds."""
    modules = [
        sd.SDModule(model_small_example, SUPPRESS, constraints=["1.0 R3 - 0.5 R1 - 0.5 R2 <= 0.0 ", "1.0 R2 >= 0.0 ", "1.0 R1 >= 0.1 "]),
        sd.SDModule(model_small_example, PROTECT, constraints=["1.0 R3 >= 1.0 "])
    ]
    ko_cost = {r.id: 1.0 for r in model_small_example.reactions if r.id != 'R9'}
    for compress in (True, False):
        ref, lp = _both(model_small_example, modules, curr_solver, max_cost=4, ko_cost=ko_cost, ki_cost={'R9': 1.0}, compress=compress)
        assert _signed(lp) == _signed(ref)
        assert any(d.get('R9') == 1 for d in lp.reaction_sd) and len(lp.reaction_sd) > 1


def test_knock_in_sets_of_the_layer():
    layer = BoolLayer([1.0, 2.0, 1.0], [0, False, False], 3, needs=[-1, 1, 2])
    assert layer.ki == mask([1, 2])
    assert layer.X(0) == mask([1, 2]) and layer.X(mask([0, 2])) == mask([0, 1])
    assert layer.knock_in_sets(3) == [(0.0, 0), (1.0, mask([2])), (2.0, mask([1])), (3.0, mask([1, 2]))]
    assert layer.knock_in_sets(1) == [(0.0, 0), (1.0, mask([2]))]


def _gene_signed(sol):
    return sorted(sorted((k, v) for k, v in d.items() if v != 0) for d in sol.gene_sd)


def _gene_designs_by_definition(model, spec, gko, gki, max_cost):
    """The minimal sets of gene knockouts (-1) and knock-ins (1) within the budget, by plain LPs
    on the cobra model: a knock-in gene is switched off unless the set makes it."""
    import itertools
    genes = {g.name or g.id: g for g in model.genes}
    items = [(g, c, -1.0) for g, c in gko.items()] + [(g, c, 1.0) for g, c in gki.items()]

    def fulfils(chosen):
        made = {g for g, _, s in chosen if s > 0}
        with model:
            for g in [g for g, _, s in chosen if s < 0] + [g for g in gki if g not in made]:
                genes[g].knock_out()
            for kind, expr, rhs in spec:
                with model:
                    e = sum(c * model.reactions.get_by_id(r).flux_expression for r, c in expr.items())
                    model.add_cons_vars(model.problem.Constraint(e, lb=rhs))
                    model.objective = model.problem.Objective(0, direction='max')
                    if np.isnan(model.slim_optimize(error_value=np.nan)) != (kind == SUPPRESS):
                        return False
        return True

    designs = []
    for size in range(len(items) + 1):
        for chosen in itertools.combinations(items, size):
            z = frozenset((g, s) for g, _, s in chosen)
            if sum(c for _, c, _ in chosen) <= max_cost and not any(d <= z for d in designs) and fulfils(chosen):
                designs.append(z)
    return sorted(sorted(d) for d in designs)


def test_gene_knock_ins(curr_solver, model_gpr):
    """A gene with a knock-in cost is absent unless knocked in: the reactions that need it are
    blocked, the ones it is an alternative for lose it as an alternative."""
    spec = [(SUPPRESS, {'rd_ex': 1.0}, 1.0), (PROTECT, {'r_bm': 1.0}, 1.0)]
    modules = [sd.SDModule(model_gpr, kind, constraints=[[expr, '>=', rhs]]) for kind, expr, rhs in spec]
    genes = [g.name or g.id for g in model_gpr.genes]
    with_ki = 0
    for k in range(len(genes)):
        gki = {genes[k]: 1.0, genes[(k + 3) % len(genes)]: 2.0}
        gko = {g: 1.0 for g in genes if g not in gki}
        ref = _gene_designs_by_definition(model_gpr, spec, gko, gki, 4)
        for compress in (True, False):
            lp = sd.compute_strain_designs(model_gpr,
                                           sd_modules=modules,
                                           solution_approach=POPULATE,
                                           solver=curr_solver,
                                           engine='lp',
                                           gene_kos=True,
                                           max_cost=4,
                                           gko_cost=gko,
                                           gki_cost=gki,
                                           compress=compress)
            assert _gene_signed(lp) == ref
        with_ki += sum(1 for d in ref if any(v > 0 for _, v in d))
    assert with_ki


def test_blocking_sets_that_depend_on_a_knock_in():
    # atom 0 needs gene 0 or the knocked-in gene 2, atom 1 needs the knocked-in gene 3 and gene 1
    layer = BoolLayer([1.0, 1.0, 1.0, 1.0], [('and', [0, ('ki', 2)]), ('or', [1, ('ki', 3)])], 4)
    assert layer.ki == mask([2, 3])
    assert layer.X(0) == mask([1]) and layer.X(mask([0])) == mask([0, 1])
    assert layer.X(mask([0, 2])) == mask([1]) and layer.X(mask([3])) == 0 and layer.X(mask([1, 3])) == mask([1])
    assert layer.completions(0, 0, 4) == [mask([0])] and layer.completions(0, mask([2]), 4) == []
    assert layer.extend(mask([3]), 0, mask([1])) == mask([1]) and layer.extend(mask([2]), mask([1]), mask([0])) == mask([1])


class _ClauseModule:
    """Stands in for an LP oracle: a blocked set is fine unless it violates one of the clauses."""
    kind = SUPPRESS

    def __init__(self, clauses):
        self.clauses = clauses

    def decided(self, X):
        return False

    def check(self, X, avoid=0):
        for P, N in self.clauses:
            if not P & X and N & X == N:
                return False, P, N
        return True, None, None


def _random_walk_problem(rng, knock_ins):
    """A layer over a few interventions with random rules, and random clauses over its atoms."""
    nI, nA = int(rng.integers(4, 12)), int(rng.integers(4, 14))
    cost = [float(rng.choice([1, 1, 1, 2])) for _ in range(nI)]
    n_ki = int(rng.integers(1, 3)) if knock_ins else 0

    def formula(depth=0):
        r = rng.random()
        if depth == 2 or r < 0.5:
            i = int(rng.integers(nI))
            return ('ki', i) if i >= nI - n_ki else i
        return ('or' if r < 0.75 else 'and', [formula(depth + 1) for _ in range(int(rng.integers(2, 4)))])

    formulas = [formula() for _ in range(nA)]
    clauses = []
    for _ in range(int(rng.integers(2, 15))):
        kind = rng.random()
        P = mask(rng.choice(nA, size=int(rng.integers(1, 4)), replace=False)) if kind < 0.8 else 0
        N = mask(rng.choice(nA, size=int(rng.integers(1, 5)), replace=False)) if kind > 0.55 else 0
        clauses.append((P, N & ~P))
    return cost, formulas, [c for c in clauses if c != (0, 0)]


@pytest.mark.parametrize('knock_ins, digits', [(False, 8), (True, 8), (False, 1)])
def test_walk_finds_the_minimal_sets_that_violate_no_clause(knock_ins, digits, monkeypatch):
    """The walk against a plain search over all sets of interventions, on random rules and
    clauses: with clauses to repair, clauses that ask to spare an atom, and both in one. With one
    binary digit, the count of spared atoms holds no clause of two atoms, and those are tested
    one by one."""
    from straindesign import lp_enumeration
    from straindesign.lp_enumeration import LPEnumerator
    monkeypatch.setattr(lp_enumeration, '_DIGITS', digits)
    rng = np.random.default_rng(7 + knock_ins + digits)
    for _ in range(300):
        cost, formulas, clauses = _random_walk_problem(rng, knock_ins)
        max_cost = float(rng.integers(1, 6))
        layer = BoolLayer(cost, formulas, max_cost)
        module = _ClauseModule(clauses)
        fine = [z for z in range(1 << layer.nI) if layer.set_cost(z) <= max_cost and module.check(layer.X(z))[0]]
        minimal = sorted(z for z in fine if not any(y != z and y & z == y for y in fine))
        enum = LPEnumerator(layer, [module], max_cost)
        found, complete = enum.run()
        assert complete and sorted(found) == minimal, (cost, formulas, clauses, max_cost)
        # the lower bound never exceeds what the cheapest set costs that repairs the clauses
        violated = mask(i for i, (P, N) in enumerate(zip(enum.P, enum.Nn)) if not N and not P & layer.X(0))
        repairs = [
            layer.set_cost(z) for z in range(1 << layer.nI) if not z & layer.ki and all(P & layer.X(z)
                                                                                        for P, N in zip(enum.P, enum.Nn) if not N)
        ]
        if violated:
            pack = enum._packing(violated, max_cost, (1 << layer.nI) - 1 & ~layer.ki)
            if pack is None:
                assert not [c for c in repairs if c <= max_cost]
            else:
                assert pack[0] <= min(repairs) + 1e-9


def test_count_of_spared_atoms_follows_the_blocked_set():
    """Blocking atoms step by step: the count per clause that asks to spare an atom says that a
    clause has lost its last one exactly when the blocked set contains the clause."""
    from straindesign.lp_enumeration import LPEnumerator, _DIGITS
    rng = np.random.default_rng(3)
    nA = 40
    layer = BoolLayer([1.0] * nA, list(range(nA)), 3)
    for _ in range(50):
        enum = LPEnumerator(layer, [], 3)
        clauses = [mask(rng.choice(nA, size=int(rng.integers(1, 12)), replace=False)) for _ in range(int(rng.integers(1, 60)))]
        for C in clauses[:len(clauses) // 2]:
            enum._add_clause(0, C)
        X, spared = 0, enum._spared(0, [0] * _DIGITS, 0)
        for step in range(30):
            if step == 10:  # clauses that come up during the walk join the count
                for C in clauses[len(clauses) // 2:]:
                    enum._add_clause(0, C)
                spared = enum._spared(X, spared, len(clauses) // 2)
                assert (spared is None) == any(C & X == C for C in enum.N)
                if spared is None:
                    break
            new = mask(rng.choice(nA, size=int(rng.integers(1, 4)), replace=False)) & ~X
            res = enum._block(new, X | new, spared)
            assert (res is None) == any(C & (X | new) == C for C in enum.N)
            if res is None:
                continue
            X, spared = X | new, res[1]
            for j, C in enumerate(enum.N):
                assert sum(((spared[k] >> j) & 1) << k for k in range(_DIGITS)) == (C & ~X).bit_count()


def test_gene_given_by_its_id_next_to_named_genes():
    """A gene without a name is called by its ID; it is a candidate like the named ones."""
    from .test_24_regressions import _gene_mcs, _gene_sets, _model_two_routes
    sol = _gene_mcs(_model_two_routes(names=('N1', 'N2', '')), gko_cost={'N1': 1.0, 'N2': 1.0, 'x3': 1.0}, engine='lp')
    assert _gene_sets(sol) == [['N1', 'N2'], ['N1', 'x3']]
    sol = _gene_mcs(_model_two_routes(names=('N1', 'N2', 'N3')), gko_cost={'x1': 1.0, 'N2': 2.0, 'N3': 1.0}, engine='lp')
    assert _gene_sets(sol) == [['N1', 'N2'], ['N1', 'N3']]
    assert sorted(sol.sd_cost) == [2.0, 3.0]


def test_result_of_the_engine_is_saved_loaded_and_merged(curr_solver, model_small_example, tmp_path):
    modules = [sd.SDModule(model_small_example, SUPPRESS, constraints=["R3 - 0.5 R1 <= 0.0", "R2 <= 0", "R1 >= 0.1"])]
    sol = sd.compute_strain_designs(model_small_example,
                                    sd_modules=modules,
                                    max_cost=4,
                                    solution_approach=POPULATE,
                                    solver=curr_solver,
                                    engine='lp')
    assert len(sol.reaction_sd) > 0
    sol.save(str(tmp_path / 'designs.pkl'))
    loaded = sd.SDSolutions.load(str(tmp_path / 'designs.pkl'))
    assert _sets(loaded) == _sets(sol)
    assert {tuple(d) for d in _sets(sol + sol)} == {tuple(d) for d in _sets(sol)}
