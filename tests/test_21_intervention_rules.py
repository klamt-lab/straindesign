"""Constraints on groups of interventions (intervention_rules).

A budget with non-negative weights also holds for every subset of a design that meets it. The
minimal designs under such budgets are therefore the minimal designs without them that stay within
every budget, which is what the first tests here compare with.

A negative weight or budget gives that up: an intervention can then be what makes a set of
interventions admissible ("at least two of these", "this knock-in only with that knockout"). Those
tests compare with a brute-force search: every set of interventions within max_cost is tested
with plain LPs, and the designs are the sets that fulfil modules and constraints and contain no
other such set.
"""
import collections
import itertools
import logging
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from cobra.util.array import create_stoichiometric_matrix
from .test_01_load_models_and_solvers import *
import straindesign as sd
from straindesign.parse_constr import lineqlist2mat
from ._models import load_test_model


def _made(design):
    """The interventions a design makes (a knock-in candidate that is not added has value 0)."""
    return frozenset(k for k, v in design.items() if v != 0)


def _designs(solution, genes=False):
    return {_made(d) for d in (solution.gene_sd if genes else solution.reaction_sd)}


def _within(design, groups):
    return all(sum(w for k, w in weights.items() if k in design) <= budget for weights, budget in groups)


@pytest.fixture(scope='module')
def e_coli_core():
    return load_test_model('e_coli_core')


def _growth_cut_sets(model, solver, genes, compress=True, **kwargs):
    modules = [sd.SDModule(model, SUPPRESS, constraints=['BIOMASS_Ecoli_core_w_GAM >= 0.1'])]
    kwargs.setdefault('solution_approach', POPULATE)
    return sd.compute_strain_designs(model,
                                     sd_modules=modules,
                                     max_cost=3,
                                     solver=solver,
                                     compress=compress,
                                     gene_kos=genes,
                                     seed=1,
                                     **kwargs)


def _groups_from(designs, alias=lambda key: key):
    """Budgets that cut into a set of designs: a count, a weighted sum, a forbidden pair and a
    forbidden single knockout. ``alias`` gives the key under which the caller names a member."""
    top = [k for k, _ in collections.Counter(k for d in designs for k in d).most_common(11)]
    single = sorted(next(iter(d)) for d in designs if len(d) == 1)[0]
    return [({
        alias(k): 1 for k in top[:6]
    }, 1), ({
        alias(top[1]): 2,
        top[6]: 1,
        top[7]: 1,
        alias(top[8]): 3
    }, 2), ({
        top[9]: 1,
        top[10]: 1
    }, 0), ({
        single: 1
    }, 0)]


@pytest.mark.parametrize('genes', [False, True], ids=['reactions', 'genes'])
@pytest.mark.parametrize('compress', [True, False])
def test_budgets_keep_the_cut_sets_that_meet_them(curr_solver, e_coli_core, genes, compress):
    if curr_solver == GLPK or (curr_solver == SCIP and not compress):
        pytest.skip('takes minutes on this problem')
    free = _designs(_growth_cut_sets(e_coli_core, curr_solver, genes), genes)
    # half of the genes are named by their IDs, the designs call them by their names
    ids = {g.name: g.id for g in e_coli_core.genes if g.name}
    budgets = _groups_from(free, alias=lambda key: ids.get(key, key))
    solution = _growth_cut_sets(e_coli_core, curr_solver, genes, compress, intervention_rules=budgets)
    names = [({
        ({
            v: k for k, v in ids.items()
        }.get(key, key) if genes else key): w for key, w in weights.items()
    }, budget) for weights, budget in budgets]
    expected = {d for d in free if _within(d, names)}
    assert solution.status == OPTIMAL
    assert 0 < len(expected) < len(free)
    assert _designs(solution, genes) == expected
    assert solution.sd_setup[INTERVENTION_RULES] == budgets


@pytest.mark.parametrize('approach', [ANY, BEST])
def test_single_designs_stay_within_the_budgets(curr_solver, e_coli_core, approach):
    if curr_solver == GLPK:
        pytest.skip('takes minutes on this problem')
    free = _designs(_growth_cut_sets(e_coli_core, curr_solver, False))
    budgets = _groups_from(free)
    solution = _growth_cut_sets(e_coli_core, curr_solver, False, intervention_rules=budgets, solution_approach=approach, max_solutions=5)
    assert solution.status == OPTIMAL
    assert _designs(solution) and _designs(solution) <= {d for d in free if _within(d, budgets)}


def _gene_and_reaction_setup(model):
    modules = [
        sd.SDModule(model, SUPPRESS, constraints=["1.0 rd_ex >= 1.0 "]),
        sd.SDModule(model, PROTECT, constraints=[[{
            'r_bm': 1.0
        }, '>=', 1.0]])
    ]
    return dict(sd_modules=modules,
                max_cost=4,
                solution_approach=POPULATE,
                ko_cost={
                    'rs_up': 1.0,
                    'rd_ex': 1.0,
                    'rp_ex': 1.1,
                    'r_bm': 0.75
                },
                gko_cost={
                    'g1': 1.0,
                    'g2': 1.0,
                    'g4': 3.0,
                    'g5': 2.0,
                    'g6': 1.0,
                    'g7': 1.0,
                    'g8': 1.0,
                    'g9': 1.0
                },
                gki_cost={'g3': 1.0})


@pytest.mark.parametrize('compress', [True, False])
def test_budgets_over_knockouts_knock_ins_genes_and_reactions(curr_solver, model_gpr, compress):
    """Five designs without budgets; the knock-in of g3 counts in the first group, and g5 is named
    by its gene name in the second."""
    setup = _gene_and_reaction_setup(model_gpr)
    free = _designs(sd.compute_strain_designs(model_gpr, solver=curr_solver, compress=compress, **setup), genes=True)
    assert free == {frozenset(d) for d in (['rd_ex'], ['g7', 'g9'], ['g4'], ['g7', 'g5'], ['g8', 'g3'])}
    budgets = [({'g7': 1, 'g8': 1, 'g3': 1}, 1), ({'g9': 1, 'G_g5': 2, 'rd_ex': 1}, 1)]
    solution = sd.compute_strain_designs(model_gpr, solver=curr_solver, compress=compress, intervention_rules=budgets, **setup)
    assert solution.status == OPTIMAL
    assert _designs(solution, genes=True) == {frozenset(d) for d in (['rd_ex'], ['g7', 'g9'], ['g4'])}


def _weak_coupling_setup(model):
    modules = [
        sd.SDModule(model, SUPPRESS, constraints=['r_P - 0.4 r_S <= 0', 'r_S >= 0.1']),
        sd.SDModule(model, PROTECT, constraints=['r_BM >= 0.2'])
    ]
    return dict(sd_modules=modules,
                max_cost=6,
                solution_approach=POPULATE,
                ko_cost={
                    'r1': 1,
                    'r2': 1,
                    'r4': 1.1,
                    'r5': 0.75,
                    'r7': 0.8,
                    'r8': 1,
                    'r9': 1,
                    'r_S': 1.0,
                    'r_P': 1,
                    'r_BM': 1,
                    'r_Q': 1.5
                },
                ki_cost={
                    'r3': 0.6,
                    'r6': 1.0
                })


@pytest.mark.parametrize('budgets, expected', [([({
    'r4': 1,
    'r5': 1,
    'r9': 1
}, 1)], [['r5', 'r6', 'r7', 'r_Q'], ['r4', 'r6', 'r7', 'r_Q']]),
                                               ([({
                                                   'r6': 1,
                                                   'r_Q': 1.5
                                               }, 2)], [['r5', 'r6', 'r7', 'r9'], ['r4', 'r6', 'r7', 'r9']]), ([({
                                                   'r6': 1
                                               }, 0.5)], [])],
                         ids=['knockouts', 'knock-in and knockout', 'the knock-in every design needs'])
@pytest.mark.parametrize('compress', [True, False])
def test_budgets_with_reaction_knock_ins(curr_solver, model_weak_coupling, budgets, expected, compress):
    setup = _weak_coupling_setup(model_weak_coupling)
    free = _designs(sd.compute_strain_designs(model_weak_coupling, solver=curr_solver, compress=compress, **setup))
    assert len(free) == 4
    solution = sd.compute_strain_designs(model_weak_coupling, solver=curr_solver, compress=compress, intervention_rules=budgets, **setup)
    assert solution.status == (OPTIMAL if expected else INFEASIBLE)
    assert _designs(solution) == {frozenset(d) for d in expected} == {d for d in free if _within(d, budgets)}


def test_budget_of_zero_in_an_optimisation_problem_is_a_candidate_less(curr_solver, model_weak_coupling):
    """OptKnock: forbidding r4 by a budget gives the designs of the problem in which r4 is no
    knockout candidate."""
    modules = [sd.SDModule(model_weak_coupling, OPTKNOCK, inner_objective='r_BM', outer_objective='r_P', constraints=['r_BM >= 0.2'])]
    setup = dict(sd_modules=modules, max_cost=3, max_solutions=20, solution_approach=POPULATE, solver=curr_solver)
    free = _designs(sd.compute_strain_designs(model_weak_coupling, **setup))
    budgeted = sd.compute_strain_designs(model_weak_coupling, intervention_rules=[({'r4': 1}, 0)], **setup)
    without = sd.compute_strain_designs(model_weak_coupling,
                                        ko_cost={r.id: 1 for r in model_weak_coupling.reactions if r.id != 'r4'},
                                        **setup)
    assert budgeted.status == OPTIMAL
    assert _designs(budgeted) == _designs(without) == {frozenset(d) for d in ([], ['r5', 'r7'])}
    assert frozenset(['r4', 'r7']) in free


def test_budgets_survive_the_dump_of_the_preprocessed_problem(curr_solver, model_weak_coupling, tmp_path):
    setup = _weak_coupling_setup(model_weak_coupling)
    budgets = [({'r4': 1, 'r5': 1, 'r9': 1}, 1)]
    dump = str(tmp_path / 'preprocessed.pkl')
    sd.compute_strain_designs(model_weak_coupling, solver=curr_solver, intervention_rules=budgets, dump_preprocessed=dump, **setup)
    solution = sd.compute_strain_designs_from_preprocessed(dump)
    assert solution.status == OPTIMAL
    assert _designs(solution) == {frozenset(d) for d in (['r5', 'r6', 'r7', 'r_Q'], ['r4', 'r6', 'r7', 'r_Q'])}
    assert solution.sd_setup[INTERVENTION_RULES] == budgets


@pytest.mark.parametrize('kwargs, message', [(dict(intervention_rules=[({
    'r4': 1,
    'no_such_reaction': 1
}, 1)]), 'no reaction of the model'), (dict(intervention_rules=[({
    'r4': 'one'
}, 1)]), 'finite numbers'), (dict(intervention_rules=[({
    'r4': 1
}, float('inf'))]), 'finite numbers'), (dict(intervention_rules=[{
    'r4': 1
}]), 'pairs'), (dict(intervention_rules=[({
    'r4': 1
}, 1)], ko_cost={
    'r4': 0,
    'r5': 1
}), 'zero or negative')])
def test_budgets_that_are_refused(model_weak_coupling, kwargs, message):
    modules = [sd.SDModule(model_weak_coupling, SUPPRESS, constraints=['r_P - 0.4 r_S <= 0', 'r_S >= 0.1'])]
    with pytest.raises(Exception, match=message):
        sd.compute_strain_designs(model_weak_coupling, sd_modules=modules, max_cost=3, **kwargs)


def test_gene_in_a_budget_needs_gene_interventions(model_gpr):
    modules = [sd.SDModule(model_gpr, SUPPRESS, constraints=["1.0 rd_ex >= 1.0 "])]
    with pytest.raises(Exception, match='no reaction of the model'):
        sd.compute_strain_designs(model_gpr, sd_modules=modules, max_cost=2, intervention_rules=[({'g7': 1}, 0)])
    with pytest.raises(Exception, match='no reaction or gene of the model'):
        sd.compute_strain_designs(model_gpr, sd_modules=modules, max_cost=2, gene_kos=True, intervention_rules=[({'no_such_gene': 1}, 0)])


class _BruteForce:
    """The designs of a small problem by plain LPs over every set of interventions within max_cost.

    As in the package, a knockout against a bound that excludes zero leaves no flux at all."""

    def __init__(self, model, modules, ko_cost=None, ki_cost=None, gko_cost=None, gki_cost=None):
        self.model = model
        self.ids = [r.id for r in model.reactions]
        self.S = sparse.csr_matrix(create_stoichiometric_matrix(model))
        self.bounds = [(None if np.isinf(r.lower_bound) else r.lower_bound, None if np.isinf(r.upper_bound) else r.upper_bound)
                       for r in model.reactions]
        self.regions = [(m[MODULE_TYPE], lineqlist2mat(m[CONSTRAINTS], self.ids)) for m in modules]
        self.ko, self.ki, self.gko, self.gki = dict(ko_cost or {}), dict(ki_cost or {}), dict(gko_cost or {}), dict(gki_cost or {})
        self.cost = {**self.ko, **self.ki, **self.gko, **self.gki}
        self.memo = {}

    def _off(self, made):
        """The reactions without flux: knocked out, not knocked in, or without a gene they need."""
        off = {r for r in self.ko if r in made} | {r for r in self.ki if r not in made}
        absent = {g for g in self.gko if g in made} | {g for g in self.gki if g not in made}
        if absent:
            off |= {r.id for r in self.model.reactions if r.gene_reaction_rule and not r.gpr.eval(knockouts=absent)}
        return frozenset(off)

    def _feasible(self, k, off):
        if (k, off) not in self.memo:
            if any((lo or 0) > 0 or (0 if hi is None else hi) < 0 for i, (lo, hi) in zip(self.ids, self.bounds) if i in off):
                self.memo[k, off] = False
            else:
                A_ineq, b_ineq, A_eq, b_eq = self.regions[k][1]
                res = linprog(np.zeros(len(self.ids)),
                              A_ub=A_ineq if A_ineq.shape[0] else None,
                              b_ub=np.ravel(b_ineq) if A_ineq.shape[0] else None,
                              A_eq=sparse.vstack([self.S, A_eq]) if A_eq.shape[0] else self.S,
                              b_eq=np.concatenate([np.zeros(self.S.shape[0]), np.ravel(b_eq)]),
                              bounds=[(0, 0) if i in off else b for i, b in zip(self.ids, self.bounds)],
                              method='highs')
                assert res.status in (0, 2), res.message
                self.memo[k, off] = res.status == 0
        return self.memo[k, off]

    def designs(self, max_cost, constraints):
        names, cheapest, valid = sorted(self.cost), sorted(self.cost.values()), []
        for n in range(len(names) + 1):
            if sum(cheapest[:n]) > max_cost + 1e-9:
                break
            for made in map(frozenset, itertools.combinations(names, n)):
                if sum(self.cost[i] for i in made) <= max_cost + 1e-9 and _within(made, constraints):
                    off = self._off(made)
                    if all(self._feasible(k, off) == (kind == PROTECT) for k, (kind, _) in enumerate(self.regions)):
                        valid.append(made)
        return {d for d in valid if not any(e < d for e in valid)}


def _agrees_with_brute_force(model, modules, max_cost, constraints, solver, compress, approach, genes=False, **costs):
    expected = _BruteForce(model, modules, **costs).designs(max_cost, constraints)
    solution = sd.compute_strain_designs(model,
                                         sd_modules=modules,
                                         max_cost=max_cost,
                                         solution_approach=approach,
                                         solver=solver,
                                         compress=compress,
                                         gene_kos=genes,
                                         intervention_rules=constraints,
                                         seed=1,
                                         time_limit=120,
                                         **costs)
    found = _designs(solution, genes)
    assert solution.status == (OPTIMAL if expected else INFEASIBLE)
    if approach == POPULATE:
        assert found == expected
    else:
        assert found <= expected and bool(found) == bool(expected)
    if approach == BEST and expected:
        cost = lambda design: sum(v for d in costs.values() for k, v in d.items() if k in design)
        assert min(map(cost, found)) == pytest.approx(min(map(cost, expected)))
    return expected


_WEAK_COSTS = dict(ko_cost={
    'r1': 1,
    'r2': 1,
    'r4': 1.1,
    'r5': 0.75,
    'r7': 0.8,
    'r8': 1,
    'r9': 1,
    'r_S': 1.0,
    'r_P': 1,
    'r_BM': 1,
    'r_Q': 1.5
},
                   ki_cost={
                       'r3': 0.6,
                       'r6': 1.0
                   })


@pytest.mark.parametrize('constraints, n_designs', [
    ([({
        'r1': -1,
        'r2': -1,
        'r8': -1,
        'r9': -1
    }, -2)], 2),
    ([({
        'r3': -1,
        'r6': -1
    }, -2)], 2),
    ([({
        'r6': 1,
        'r9': -1
    }, 0)], 2),
    ([({
        'r6': 1,
        'r8': -1
    }, 0)], 2),
    ([({
        'r6': 1,
        'r9': -1
    }, 0), ({
        'r4': 1,
        'r7': 1
    }, 1)], 1),
    ([({
        'r7': -1,
        'r_Q': -1
    }, -2), ({
        'r6': -1
    }, -1)], 2),
    ([({
        'r1': -2,
        'r4': 1,
        'r5': 1
    }, 0)], 0),
],
                         ids=[
                             'at least two knockouts of four', 'both knock-ins', 'a knock-in only with a knockout its designs have',
                             'a knock-in only with a knockout its designs lack', 'with a budget', 'two constraints', 'no design left'
                         ])
@pytest.mark.parametrize('compress', [True, False])
def test_constraints_that_ask_for_interventions(curr_solver, model_weak_coupling, constraints, n_designs, compress):
    """Suppressed and protected flux states, reaction knockouts and knock-ins."""
    modules = [
        sd.SDModule(model_weak_coupling, SUPPRESS, constraints=['r_P - 0.4 r_S <= 0', 'r_S >= 0.1']),
        sd.SDModule(model_weak_coupling, PROTECT, constraints=['r_BM >= 0.2'])
    ]
    expected = _agrees_with_brute_force(model_weak_coupling, modules, 5, constraints, curr_solver, compress, POPULATE, **_WEAK_COSTS)
    assert len(expected) == n_designs


@pytest.mark.parametrize('constraints, designs', [([({
    'r1': -1,
    'r2': -1,
    'r8': -1
}, -1)], [['r1'], ['r8']]), ([({
    'r3': -1,
    'r6': -1
}, -1)], [['r3'], ['r6']]), ([({
    'r1': -1,
    'r9': -1
}, -2)], [['r1', 'r9']])],
                         ids=['one knockout of three', 'one knock-in of two', 'two knockouts'])
@pytest.mark.parametrize('approach', [POPULATE, BEST, ANY])
@pytest.mark.parametrize('compress', [True, False])
def test_wild_type_fulfils_the_modules_but_not_the_constraints(curr_solver, model_weak_coupling, constraints, designs, approach, compress):
    """Only a protected flux state: without the constraint the strain needs no intervention. With
    it, the designs are the cheapest ways to meet it that keep the flux state. The search ends
    when the constraint leaves nothing, which SCIP shows by returning a point that violates it."""
    modules = [sd.SDModule(model_weak_coupling, PROTECT, constraints=['r_BM >= 0.2'])]
    expected = _agrees_with_brute_force(model_weak_coupling, modules, 3, constraints, curr_solver, compress, approach, **_WEAK_COSTS)
    assert expected == {frozenset(d) for d in designs}


@pytest.mark.parametrize('constraints, n_designs', [([({
    'r1': -1,
    'r8': -1,
    'r9': -1
}, -1)], 17), ([({
    'r_P': -1,
    'r4': -1
}, -2)], 1), ([({
    'r_P': 1,
    'r_S': 1
}, 0), ({
    'r1': -1,
    'r9': -1
}, -1)], 7)],
                         ids=['one of three', 'a single cut set with company', 'single cut sets forbidden'])
@pytest.mark.parametrize('compress', [True, False])
def test_single_knockout_that_is_a_cut_set_stays_a_candidate(curr_solver, model_weak_coupling, constraints, n_designs, compress):
    """r_P alone is a cut set. A constraint can ask for more than it, or forbid it, and then the
    designs are sets that the search without constraints would never return."""
    modules = [sd.SDModule(model_weak_coupling, SUPPRESS, constraints=['r_P >= 0.1'])]
    costs = dict(ko_cost={k: 1 for k in _WEAK_COSTS['ko_cost']})
    expected = _agrees_with_brute_force(model_weak_coupling, modules, 3, constraints, curr_solver, compress, POPULATE, **costs)
    assert len(expected) == n_designs


_GPR_COSTS = dict(ko_cost={
    'rs_up': 1.0,
    'rd_ex': 1.0,
    'rp_ex': 1.1,
    'r_bm': 0.75
},
                  gko_cost={
                      'g1': 1.0,
                      'g2': 1.0,
                      'g4': 3.0,
                      'g5': 2.0,
                      'g6': 1.0,
                      'g7': 1.0,
                      'g8': 1.0,
                      'g9': 1.0
                  },
                  gki_cost={'g3': 1.0})


@pytest.mark.parametrize('constraints, n_designs', [
    ([({
        'g7': -1,
        'g8': -1,
        'g9': -1
    }, -2)], 3),
    ([({
        'g3': 1,
        'g7': -1
    }, 0)], 5),
    ([({
        'g3': 1,
        'rp_ex': -1
    }, 0)], 4),
    ([({
        'g1': -1,
        'g2': -1,
        'g6': -1
    }, -1)], 7),
    ([({
        'g4': -1,
        'rd_ex': -1
    }, -1), ({
        'g7': 1,
        'g9': 1
    }, 1)], 2),
],
                         ids=[
                             'two of three genes', 'gene knock-in only with a gene knockout', 'gene knock-in only with a reaction knockout',
                             'a gene that only a knock-in lets go', 'with a budget'
                         ])
@pytest.mark.parametrize('compress', [True, False])
def test_constraints_on_genes_that_ask_for_interventions(curr_solver, model_gpr, constraints, n_designs, compress):
    """Gene and reaction interventions. g2 serves reactions that growth needs and can only be
    knocked out together with the knock-in of g3, which takes over: a pair no design holds
    unless a constraint asks for it."""
    modules = [
        sd.SDModule(model_gpr, SUPPRESS, constraints=["1.0 rd_ex >= 1.0 "]),
        sd.SDModule(model_gpr, PROTECT, constraints=[[{
            'r_bm': 1.0
        }, '>=', 1.0]])
    ]
    expected = _agrees_with_brute_force(model_gpr, modules, 4, constraints, curr_solver, compress, POPULATE, genes=True, **_GPR_COSTS)
    assert len(expected) == n_designs


@pytest.mark.parametrize('approach', [POPULATE, BEST, ANY])
@pytest.mark.parametrize('compress', [True, False])
def test_search_ends_when_a_constraint_fixes_a_design(curr_solver, model_gpr, approach, compress):
    """Two of g7, g8 and g9: g8 cannot go without the knock-in of g3, so the cheapest design is
    fixed by the constraint. Its exclusion then leaves SCIP a row whose variables are all fixed."""
    modules = [sd.SDModule(model_gpr, PROTECT, constraints=[[{'r_bm': 1.0}, '>=', 1.0]])]
    constraints = [({'g7': -1, 'g8': -1, 'g9': -1}, -2)]
    expected = _agrees_with_brute_force(model_gpr, modules, 3, constraints, curr_solver, compress, approach, genes=True, **_GPR_COSTS)
    assert expected == {frozenset(d) for d in (['g7', 'g9'], ['g3', 'g7', 'g8'], ['g3', 'g8', 'g9'])}


@pytest.mark.parametrize('constraints', [[({
    'r4': 1
}, -1)], [({
    'r_BM': -1
}, -1)], [({
    'r1': -1,
    'r_BM': -1
}, -2)]],
                         ids=['negative budget', 'a knockout no design can make', 'more than the candidates give'])
def test_constraint_that_no_set_of_interventions_meets(curr_solver, model_weak_coupling, caplog, constraints):
    modules = [sd.SDModule(model_weak_coupling, PROTECT, constraints=['r_BM >= 0.2'])]
    with caplog.at_level(logging.WARNING):
        solution = sd.compute_strain_designs(model_weak_coupling,
                                             sd_modules=modules,
                                             max_cost=3,
                                             solver=curr_solver,
                                             intervention_rules=constraints,
                                             **_WEAK_COSTS)
    assert solution.status == INFEASIBLE and solution.reaction_sd == []
    assert 'No set of interventions meets' in caplog.text
    assert solution.sd_setup[INTERVENTION_RULES] == constraints
