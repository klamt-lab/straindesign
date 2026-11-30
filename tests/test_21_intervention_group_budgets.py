"""Budgets on groups of interventions (extra_costs).

A budget with non-negative weights also holds for every subset of a design that meets it. The
minimal designs under budgets are therefore the minimal designs without them that stay within every
budget, which is what most tests here compare with.
"""
import collections
from .test_01_load_models_and_solvers import *
import straindesign as sd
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
    solution = _growth_cut_sets(e_coli_core, curr_solver, genes, compress, extra_costs=budgets)
    names = [({
        ({
            v: k for k, v in ids.items()
        }.get(key, key) if genes else key): w for key, w in weights.items()
    }, budget) for weights, budget in budgets]
    expected = {d for d in free if _within(d, names)}
    assert solution.status == OPTIMAL
    assert 0 < len(expected) < len(free)
    assert _designs(solution, genes) == expected
    assert solution.sd_setup[EXTRA_COSTS] == budgets


@pytest.mark.parametrize('approach', [ANY, BEST])
def test_single_designs_stay_within_the_budgets(curr_solver, e_coli_core, approach):
    if curr_solver == GLPK:
        pytest.skip('takes minutes on this problem')
    free = _designs(_growth_cut_sets(e_coli_core, curr_solver, False))
    budgets = _groups_from(free)
    solution = _growth_cut_sets(e_coli_core, curr_solver, False, extra_costs=budgets, solution_approach=approach, max_solutions=5)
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
    solution = sd.compute_strain_designs(model_gpr, solver=curr_solver, compress=compress, extra_costs=budgets, **setup)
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
    solution = sd.compute_strain_designs(model_weak_coupling, solver=curr_solver, compress=compress, extra_costs=budgets, **setup)
    assert solution.status == (OPTIMAL if expected else INFEASIBLE)
    assert _designs(solution) == {frozenset(d) for d in expected} == {d for d in free if _within(d, budgets)}


def test_budget_of_zero_in_an_optimisation_problem_is_a_candidate_less(curr_solver, model_weak_coupling):
    """OptKnock: forbidding r4 by a budget gives the designs of the problem in which r4 is no
    knockout candidate."""
    modules = [sd.SDModule(model_weak_coupling, OPTKNOCK, inner_objective='r_BM', outer_objective='r_P', constraints=['r_BM >= 0.2'])]
    setup = dict(sd_modules=modules, max_cost=3, max_solutions=20, solution_approach=POPULATE, solver=curr_solver)
    free = _designs(sd.compute_strain_designs(model_weak_coupling, **setup))
    budgeted = sd.compute_strain_designs(model_weak_coupling, extra_costs=[({'r4': 1}, 0)], **setup)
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
    sd.compute_strain_designs(model_weak_coupling, solver=curr_solver, extra_costs=budgets, dump_preprocessed=dump, **setup)
    solution = sd.compute_strain_designs_from_preprocessed(dump)
    assert solution.status == OPTIMAL
    assert _designs(solution) == {frozenset(d) for d in (['r5', 'r6', 'r7', 'r_Q'], ['r4', 'r6', 'r7', 'r_Q'])}
    assert solution.sd_setup[EXTRA_COSTS] == budgets


@pytest.mark.parametrize('kwargs, message', [(dict(extra_costs=[({
    'r4': 1,
    'no_such_reaction': 1
}, 1)]), 'no reaction of the model'), (dict(extra_costs=[({
    'r4': -1
}, 1)]), 'must not be negative'), (dict(extra_costs=[({
    'r4': 1
}, -1)]), 'must not be negative'), (dict(extra_costs=[{
    'r4': 1
}]), 'pairs'), (dict(extra_costs=[({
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
        sd.compute_strain_designs(model_gpr, sd_modules=modules, max_cost=2, extra_costs=[({'g7': 1}, 0)])
    with pytest.raises(Exception, match='no reaction or gene of the model'):
        sd.compute_strain_designs(model_gpr, sd_modules=modules, max_cost=2, gene_kos=True, extra_costs=[({'no_such_gene': 1}, 0)])
