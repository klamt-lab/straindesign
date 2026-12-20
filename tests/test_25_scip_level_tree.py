"""SCIP enumerates a cost level in one tree through a constraint handler."""
from .test_01_load_models_and_solvers import model_small_example
import pytest
import straindesign as sd
from straindesign.names import *


def _mcs(model, solver, **kw):
    modules = [sd.SDModule(model, SUPPRESS, constraints=["R4 >= 1"])]
    return sd.compute_strain_designs(model, sd_modules=modules, solution_approach=POPULATE, max_cost=3, solver=solver, **kw)


def test_scip_populate_matches_glpk(model_small_example):
    if SCIP not in sd.avail_solvers:
        pytest.skip('SCIP not available')
    scip = _mcs(model_small_example, SCIP)
    ref = _mcs(model_small_example, GLPK)
    assert scip.status == OPTIMAL
    assert len(scip.reaction_sd) > 1
    assert sorted(sorted(d) for d in scip.reaction_sd) == sorted(sorted(d) for d in ref.reaction_sd)


def test_scip_populate_respects_max_solutions(model_small_example):
    if SCIP not in sd.avail_solvers:
        pytest.skip('SCIP not available')
    every = _mcs(model_small_example, SCIP)
    some = _mcs(model_small_example, SCIP, max_solutions=1)
    ref = _mcs(model_small_example, GLPK, max_solutions=1)
    # designs of size 1 come from preprocessing and do not count towards the limit
    assert len(some.reaction_sd) == len(ref.reaction_sd) < len(every.reaction_sd)
    assert all(d in every.reaction_sd for d in some.reaction_sd)


def _designs(result):
    return sorted(sorted(d) for d in result.reaction_sd)


def _fail_level_trees(monkeypatch, failing):
    """Make the first `failing` optimize() calls of a level tree raise the SCIP LP error."""
    import pyscipopt
    from straindesign.scip_interface import SCIP_MILP
    real = pyscipopt.Model.optimize
    calls = []

    def optimize(self):
        if getattr(self, '_sd_ko_cols', None) is None:
            return real(self)
        calls.append(self.getParam('randomization/randomseedshift'))
        if len(calls) <= failing:
            raise Exception('SCIP: error in LP solver!')
        return real(self)

    monkeypatch.setattr(SCIP_MILP, 'optimize', optimize)
    return calls


def test_scip_level_tree_is_retried_after_an_lp_error(model_small_example, monkeypatch, caplog):
    if SCIP not in sd.avail_solvers:
        pytest.skip('SCIP not available')
    ref = _mcs(model_small_example, SCIP)
    calls = _fail_level_trees(monkeypatch, 2)
    with caplog.at_level('WARNING'):
        res = _mcs(model_small_example, SCIP)
    assert res.status == OPTIMAL
    assert _designs(res) == _designs(ref)
    assert len([r for r in caplog.records if 'level tree failed' in r.getMessage()]) == 2
    # the first tree ran three times, with another seed shift each time; the next tree starts from the original one
    assert calls[1] == calls[0] + 1 and calls[2] == calls[0] + 2 and calls[3] == calls[0]


def test_scip_level_tree_gives_up_after_three_attempts(model_small_example, monkeypatch):
    if SCIP not in sd.avail_solvers:
        pytest.skip('SCIP not available')
    calls = _fail_level_trees(monkeypatch, 10**6)
    res = _mcs(model_small_example, SCIP)
    assert res.status == ERROR
    assert len(calls) == 3
