"""Test if basic lp-functions finish correctly (FBA, FVA, yield optimization)."""
from .test_01_load_models_and_solvers import *
import straindesign as sd
from numpy import inf, isinf, isnan
import numpy as np


def test_fba(curr_solver, model_gpr):
    """Test FBA with constraints."""
    sol = sd.fba(model_gpr, solver=curr_solver, constraints=['r3 <= 3', 'r5 = 1.5'])
    assert (round(sol.objective_value, 9) == 4.5)
    assert (sol.status == sd.OPTIMAL)


def test_fba_unbounded(curr_solver, model_gpr):
    """Test unbounded FBA."""
    for r in model_gpr.reactions:
        if r._lower_bound < 0:
            r._lower_bound = -inf
        if r._upper_bound > 0:
            r._upper_bound = inf
    sol = sd.fba(model_gpr, solver=curr_solver)
    assert (sol.status == sd.UNBOUNDED)


def test_fba_infeasible(curr_solver, model_gpr):
    """Test infeasible FBA."""
    sol = sd.fba(model_gpr, solver=curr_solver, constraints='r3 <= -2')
    assert (sol.status == sd.INFEASIBLE)


def test_fva(curr_solver, model_gpr):
    """Test FVA with constraints."""
    sol = sd.fva(model_gpr, solver=curr_solver, constraints=['r3 <= 3', 'r5 = 1.5'])
    assert (sol.shape == (11, 2))


def test_fva_infeasible(curr_solver, model_gpr):
    """Test infeasible FVA with constraints."""
    sol = sd.fva(model_gpr, solver=curr_solver, constraints=['r3 <= -3', 'r5 = 1.5'])
    assert (sol.shape == (11, 2))
    assert (isnan(sol.values[1, 1]))


def test_fva_unbounded(curr_solver, model_small_example):
    """Test FVA that is partially unbounded."""
    for r in model_small_example.reactions:
        if r.name in ['R2', 'R3', 'R9']:
            if r._lower_bound < 0:
                r._lower_bound = -inf
            if r._upper_bound > 0:
                r._upper_bound = inf
    sol = sd.fva(model_small_example, solver=curr_solver, constraints=['R5 = 1.5'])
    assert (sol.shape == (10, 2))
    assert (isinf(sol.values[1, 1]))


def test_yield_opt(curr_solver, model_weak_coupling):
    """Test yield optimization."""
    constr = ['r4 = 0', 'r7 = 0', 'r9 = 0', 'r_BM >= 4']
    num = 'r_P'
    den = 'r_S'
    sol = sd.yopt(model_weak_coupling, obj_num=num, obj_den=den, solver=curr_solver, constraints=constr)
    assert (round(sol.objective_value, 9) == 0.6)
    sol = sd.yopt(model_weak_coupling, obj_sense='min', obj_num=num, obj_den=den, solver=curr_solver, constraints=constr)
    assert (round(sol.objective_value, 9) == 0.2)


def test_yield_opt_unbounded(curr_solver, model_small_example):
    """Test yield optimization that is unbounded."""
    num = 'R4'
    den = 'R2'
    sol = sd.yopt(model_small_example, obj_num=num, obj_den=den, solver=curr_solver)
    assert (sol.status == sd.UNBOUNDED)


def test_yield_opt_infeasible(curr_solver, model_small_example):
    """Test yield optimization that is infeasible."""
    constr = ['R1 = -1']
    num = 'R4'
    den = 'R1'
    sol = sd.yopt(model_small_example, obj_num=num, obj_den=den, constraints=constr, solver=curr_solver)
    assert (sol.status == sd.INFEASIBLE)


# ── FVA implementation correctness (e_coli_core) ─────────────────────
# Compares speedy_fva (compressed + uncompressed), fva_legacy, and cobra FVA.

from ._models import load_test_model
from cobra.flux_analysis import flux_variability_analysis as cobra_fva
from straindesign.lptools import fva, fva_legacy, select_solver
from straindesign.speedy_fva import speedy_fva

FVA_TOL = 1e-6


@pytest.fixture(scope="module")
def ecoli_core():
    return load_test_model("e_coli_core")


@pytest.fixture(scope="module")
def fva_solver(ecoli_core):
    return select_solver(None, ecoli_core)


@pytest.fixture(scope="module")
def ref_cobra(ecoli_core):
    """Cobra's own FVA as ground truth (unconstrained)."""
    return cobra_fva(ecoli_core.copy(), fraction_of_optimum=0.0)


@pytest.fixture(scope="module")
def ref_legacy(ecoli_core, fva_solver):
    """StrainDesign legacy (brute-force) FVA."""
    return fva_legacy(ecoli_core.copy(), solver=fva_solver)


@pytest.fixture(scope="module")
def res_compressed(ecoli_core, fva_solver):
    """speedy_fva with compression."""
    return speedy_fva(ecoli_core.copy(), solver=fva_solver, compress=True)


@pytest.fixture(scope="module")
def res_uncompressed(ecoli_core, fva_solver):
    """speedy_fva without compression."""
    return speedy_fva(ecoli_core.copy(), solver=fva_solver, compress=False)


def _max_err(a, b):
    """Max absolute error across min and max columns, aligning by index."""
    common = a.index.intersection(b.index)
    err_min = np.abs(a.loc[common, "minimum"].values - b.loc[common, "minimum"].values).max()
    err_max = np.abs(a.loc[common, "maximum"].values - b.loc[common, "maximum"].values).max()
    return max(err_min, err_max)


def test_fva_compressed_vs_legacy(res_compressed, ref_legacy):
    assert _max_err(res_compressed, ref_legacy) < FVA_TOL


def test_fva_uncompressed_vs_legacy(res_uncompressed, ref_legacy):
    assert _max_err(res_uncompressed, ref_legacy) < FVA_TOL


def test_fva_compressed_vs_cobra(res_compressed, ref_cobra):
    assert _max_err(res_compressed, ref_cobra) < FVA_TOL


def test_fva_uncompressed_vs_cobra(res_uncompressed, ref_cobra):
    assert _max_err(res_uncompressed, ref_cobra) < FVA_TOL


def test_fva_wrapper_matches_speedy(ecoli_core, fva_solver):
    """fva() wrapper should produce identical results to speedy_fva()."""
    res_wrapper = fva(ecoli_core.copy(), solver=fva_solver)
    res_direct = speedy_fva(ecoli_core.copy(), solver=fva_solver)
    assert _max_err(res_wrapper, res_direct) < FVA_TOL


def test_fva_all_reactions_present(ecoli_core, res_compressed):
    """FVA result must contain every reaction in the model."""
    assert set(res_compressed.index) == {r.id for r in ecoli_core.reactions}


def test_fva_small_model_stays_sequential(ecoli_core, fva_solver, ref_legacy, monkeypatch):
    """A network this small solves faster in-process than a worker pool can start."""
    import straindesign.speedy_fva as sf
    monkeypatch.setattr(sf, "_PARALLEL_PHASE2_MIN", 1)
    res = speedy_fva(ecoli_core.copy(), solver=fva_solver, compress=False, precheck=False, threads=2)
    assert res.attrs["pooled"] is False
    assert _max_err(res, ref_legacy) < FVA_TOL


def test_fva_hands_off_to_pool(ecoli_core, ref_legacy, monkeypatch):
    """Once the probe projects more work than the pool's start-up, the rest goes to the pool."""
    import straindesign.speedy_fva as sf
    from straindesign import avail_solvers
    fva_solver = next((s for s in (CPLEX, GUROBI) if s in avail_solvers), None)
    if fva_solver is None:
        pytest.skip("the pool hand-off needs CPLEX or Gurobi (GLPK FVA never pools)")
    monkeypatch.setattr(sf, "_PARALLEL_PHASE2_MIN", 1)
    monkeypatch.setattr(sf, "_PROBE_LPS", 5)
    monkeypatch.setattr(sf, "_POOL_START_SECONDS", 0.0)
    monkeypatch.setattr(sf, "_POOL_START_SECONDS_PER_WORKER", 0.0)
    res = speedy_fva(ecoli_core.copy(), solver=fva_solver, compress=False, precheck=False, threads=2)
    assert res.attrs["pooled"] is True, fva_solver
    assert _max_err(res, ref_legacy) < FVA_TOL


def _recording_pool(sf, monkeypatch):
    """Replace speedy_fva's SDPool with one that records that it was started."""
    started = []

    class RecordingPool(sf.SDPool):

        def __init__(self, *args, **kwargs):
            started.append(True)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(sf, "SDPool", RecordingPool)
    return started


def test_reversibility_small_model_stays_sequential(ecoli_core, fva_solver, monkeypatch):
    """A network this small finishes its reversibility scan before a worker pool could start."""
    import straindesign.speedy_fva as sf
    started = _recording_pool(sf, monkeypatch)
    sf.fast_reversibility(ecoli_core.copy(), solver=fva_solver, compress=False, threads=2)
    assert not started


def test_reversibility_hands_off_to_pool(ecoli_core, monkeypatch):
    """Once the probe projects more work than the pool's start-up, the remaining directions go to
    the pool, and the result is the sequential scan's."""
    import straindesign.speedy_fva as sf
    from straindesign import avail_solvers
    solver = next((s for s in (CPLEX, GUROBI) if s in avail_solvers), None)
    if solver is None:
        pytest.skip("the pool hand-off needs CPLEX or Gurobi")
    sequential = sf.fast_reversibility(ecoli_core.copy(), solver=solver, compress=False, threads=1)
    started = _recording_pool(sf, monkeypatch)
    monkeypatch.setattr(sf, "_PROBE_LPS", 5)
    monkeypatch.setattr(sf, "_POOL_START_SECONDS", 0.0)
    monkeypatch.setattr(sf, "_POOL_START_SECONDS_PER_WORKER", 0.0)
    pooled = sf.fast_reversibility(ecoli_core.copy(), solver=solver, compress=False, threads=2)
    assert started
    assert pooled == sequential


def _directions_from_fva(fva, tol=1e-9):
    return {r: (bool(fva.at[r, 'maximum'] > tol), bool(fva.at[r, 'minimum'] < -tol)) for r in fva.index}


def _model_forced_backward_and_a_blocked_loop():
    """r_rev can only run backward (P is taken up at 1 or more and has no other consumer), r_q only
    forward; r_w, r_v2 and r_vw are irreversible and blocked by stoichiometry alone (W -> 2 V -> 2 W
    with no other exit), which no single-producer or dead-end rule sees."""
    from cobra import Model, Metabolite, Reaction
    model = Model('forced_backward_and_a_blocked_loop')
    mets = {m: Metabolite(m, compartment='c') for m in ('S', 'P', 'Q', 'W', 'V')}
    for rid, stoich, lb, ub in [('ex_p', {
            'P': 1
    }, 1, 10), ('r_rev', {
            'S': -1,
            'P': 1
    }, -1000, 1000), ('ex_s', {
            'S': -1
    }, 0, 10), ('r_q', {
            'S': -1,
            'Q': 1
    }, -1000, 1000), ('ex_q', {
            'Q': -1
    }, 0, 10), ('r_w', {
            'S': -1,
            'W': 1
    }, 0, 1000), ('r_v2', {
            'W': -1,
            'V': 2
    }, 0, 1000), ('r_vw', {
            'V': -1,
            'W': 1
    }, 0, 1000)]:
        reaction = Reaction(rid, lower_bound=lb, upper_bound=ub)
        model.add_reactions([reaction])
        reaction.add_metabolites({mets[m]: v for m, v in stoich.items()})
    return model


def test_witness_lp_stays_feasible_and_cone_lp_blocks(curr_solver):
    import straindesign.speedy_fva as sf
    from scipy import sparse
    from cobra.util.array import create_stoichiometric_matrix
    model = _model_forced_backward_and_a_blocked_loop()
    ids = [r.id for r in model.reactions]
    S = sparse.csr_matrix(create_stoichiometric_matrix(model))
    lb = np.array([r.lower_bound for r in model.reactions], dtype=float)
    ub = np.array([r.upper_bound for r in model.reactions], dtype=float)
    # forward directions of the two reversible reactions: r_rev forward is impossible
    status, r, z = sf._witness_lp(S, lb, ub, [(ids.index('r_rev'), 1), (ids.index('r_q'), 1)], curr_solver)
    assert status == sd.names.OPTIMAL
    assert z[0] == pytest.approx(0.0, abs=1e-6) and z[1] == pytest.approx(1.0, abs=1e-6)
    assert r[ids.index('r_q')] >= 1.0 - 1e-6
    # the sign cone admits ex_p and ex_s forward, not the loop
    dirs = [(ids.index(rid), 1) for rid in ('ex_p', 'ex_s', 'r_w', 'r_v2', 'r_vw')]
    status, _, z = sf._witness_lp(S, lb, ub, dirs, curr_solver, cone=True)
    assert status == sd.names.OPTIMAL
    assert z == pytest.approx([1.0, 1.0, 0.0, 0.0, 0.0], abs=1e-6)


@pytest.mark.parametrize('compress', [False, True])
def test_reversibility_of_the_small_network_is_fva_s(curr_solver, compress):
    import straindesign.speedy_fva as sf
    model = _model_forced_backward_and_a_blocked_loop()
    expected = {
        'ex_p': (True, False),
        'r_rev': (False, True),
        'ex_s': (True, False),
        'r_q': (True, False),
        'ex_q': (True, False),
        'r_w': (False, False),
        'r_v2': (False, False),
        'r_vw': (False, False)
    }
    assert _directions_from_fva(sf.speedy_fva(model.copy(), solver=curr_solver)) == expected
    assert sf.fast_reversibility(model.copy(), solver=curr_solver, compress=compress, threads=1) == expected


@pytest.mark.parametrize('witnesses', [True, False])
def test_reversibility_matches_fva_on_the_test_models(curr_solver, model_core, ecoli_core, witnesses, monkeypatch):
    """With and without the witness LPs before the per-direction LPs, no direction FVA finds is
    missed, and no direction is reported that a bound forbids. GLPK's vertices overshoot zero by
    ~1e-10, in its FVA as well, so a miss counts only for FVA fluxes beyond 1e-6, and with GLPK a
    reversible reaction can keep a direction only the network blocks."""
    import straindesign.speedy_fva as sf
    if not witnesses:
        monkeypatch.setattr(sf, '_REV_PREPASS_PROBE', 0)
    for model in (ecoli_core, model_core):
        limits = sf.speedy_fva(model.copy(), solver=curr_solver)
        fva, clear = _directions_from_fva(limits), _directions_from_fva(limits, tol=1e-6)
        rev = sf.fast_reversibility(model.copy(), solver=curr_solver, threads=1)
        missed = [r for r in fva if (clear[r][0] and not rev[r][0]) or (clear[r][1] and not rev[r][1])]
        extra = [r for r in fva if (rev[r][0] and not fva[r][0]) or (rev[r][1] and not fva[r][1])]
        assert not missed, [(r, rev[r], limits.at[r, 'minimum'], limits.at[r, 'maximum']) for r in missed]
        if curr_solver == GLPK:
            bounds = {r.id: (r.lower_bound, r.upper_bound) for r in model.reactions}
            assert all(bounds[r][0] < 0 < bounds[r][1] for r in extra), extra
        else:
            assert not extra


def test_indicator_is_one_directional(curr_solver):
    """An indicator gates its row in one direction only.

    z = indicval enforces the row; the other value leaves it out entirely, and in particular
    does NOT force the row to be violated. Minimal cut sets rely on exactly this: a knockout
    must be able to drop a constraint, but a constraint that happens to hold must not force
    the knockout binary back to zero. All backends have to agree on it.
    """
    from scipy import sparse

    def max_v(indicval, fix_z):
        ic = sd.IndicatorConstraints([1], sparse.csr_matrix([[1.0, 0.0]]), [0.0], 'L', [indicval])
        milp = sd.MILP_LP(c=[-1.0, 0.0],
                          A_ineq=sparse.csr_matrix((0, 2)),
                          b_ineq=[],
                          A_eq=sparse.csr_matrix((0, 2)),
                          b_eq=[],
                          lb=[0.0, float(fix_z)],
                          ub=[10.0, float(fix_z)],
                          vtype='CB',
                          indic_constr=ic,
                          solver=curr_solver)
        x, _, status = milp.solve()
        assert status == sd.names.OPTIMAL
        return x[0]

    for indicval in (0, 1):
        assert max_v(indicval, indicval) == pytest.approx(0.0)  # row enforced: v <= 0
        assert max_v(indicval, 1 - indicval) == pytest.approx(10.0)  # row absent: v free


# =============================================================================
# Solver status mapping: OPTIMAL, INFEASIBLE and UNBOUNDED only with a proof
# =============================================================================


def _small_lp(A_ineq, b_ineq, solver, vtype=None, lp_method=None):
    """min -x1 - x2 s.t. A_ineq x <= b_ineq, x >= 0"""
    from scipy import sparse
    lp = sd.MILP_LP(c=[-1.0, -1.0],
                    A_ineq=sparse.csr_matrix(A_ineq),
                    b_ineq=b_ineq,
                    A_eq=sparse.csr_matrix((0, 2)),
                    b_eq=[],
                    lb=[0.0, 0.0],
                    ub=[inf, inf],
                    vtype=vtype,
                    solver=solver)
    if lp_method is not None:
        lp.set_lp_method(lp_method)
    return lp


@pytest.mark.parametrize("vtype", [None, 'CI'])
@pytest.mark.parametrize("lp_method", [None, sd.names.LP_METHOD_PRIMAL, sd.names.LP_METHOD_DUAL])
def test_status_mapping(curr_solver, vtype, lp_method):
    """Feasible, infeasible and unbounded (MI)LPs get the matching status, with every LP method."""
    x, opt, status = _small_lp([[1.0, 1.0]], [4.0], curr_solver, vtype, lp_method).solve()
    assert status == sd.names.OPTIMAL
    assert opt == pytest.approx(-4.0)
    assert sum(x) == pytest.approx(4.0)
    x, opt, status = _small_lp([[1.0, 1.0]], [-1.0], curr_solver, vtype, lp_method).solve()
    assert status == sd.names.INFEASIBLE
    assert isnan(opt)
    x, opt, status = _small_lp([[1.0, -1.0]], [4.0], curr_solver, vtype, lp_method).solve()
    assert status == sd.names.UNBOUNDED
    assert opt == -inf


@pytest.mark.parametrize("lp_method", [None, sd.names.LP_METHOD_PRIMAL, sd.names.LP_METHOD_DUAL])
def test_warm_bound_changes_match_fresh_solve(curr_solver, lp_method):
    """A sequence of in-place bound changes, each solved warm, gives the optimum of a fresh LP.

    The sequence passes through infeasible bounds, so a warm solve after an infeasible one is
    covered too."""
    from scipy import sparse
    rng = np.random.default_rng(0)
    m, n = 12, 30
    A = sparse.random(m, n, density=0.3, random_state=1, data_rvs=lambda k: rng.integers(-3, 4, k)).tocsr()
    c = list(rng.integers(-5, 6, n).astype(float))
    lb0, ub0 = [-10.0] * n, [10.0] * n

    def build(lb, ub):
        lp = sd.MILP_LP(c=c,
                        A_ineq=sparse.csr_matrix((0, n)),
                        b_ineq=[],
                        A_eq=A,
                        b_eq=[0.0] * m,
                        lb=list(lb),
                        ub=list(ub),
                        solver=curr_solver)
        if lp_method is not None:
            lp.set_lp_method(lp_method)
        return lp

    warm = build(lb0, ub0)
    lb, ub = list(lb0), list(ub0)
    seen = set()
    for step in range(40):
        idx = [int(i) for i in rng.choice(n, 3, replace=False)]
        for i in idx:
            kind = rng.integers(4)
            if kind == 0:
                lb[i], ub[i] = 0.0, 10.0
            elif kind == 1:
                lb[i], ub[i] = -10.0, 0.0
            elif kind == 2:
                lb[i], ub[i] = -10.0, 10.0
            else:  # r_i >= 1 is infeasible whenever the network forces r_i <= 0
                lb[i], ub[i] = 1.0, 10.0
        warm.set_lb([[i, lb[i]] for i in idx])
        warm.set_ub([[i, ub[i]] for i in idx])
        _, opt_w, status_w = warm.solve()
        _, opt_f, status_f = build(lb, ub).solve()
        assert status_w == status_f
        assert status_f in [sd.names.OPTIMAL, sd.names.INFEASIBLE]
        seen.add(status_f)
        if status_f == sd.names.OPTIMAL:
            assert opt_w == pytest.approx(opt_f, abs=1e-7)
    assert seen == {sd.names.OPTIMAL, sd.names.INFEASIBLE}


@pytest.mark.skipif(sd.names.SCIP not in sd.avail_solvers, reason="SCIP not installed")
def test_scip_lp_recovers_from_lp_error(caplog, monkeypatch):
    """An LP error from a warm start is re-solved from scratch; a persistent one is an error."""
    lp = _small_lp([[1.0, 1.0]], [4.0], sd.names.SCIP)
    lp.solve()
    lp.set_ub([[0, 3.0]])
    backend = lp.backend
    optimize = backend.optimize
    calls = []

    def fail_once(dual=True):
        calls.append(dual)
        if len(calls) == 1:
            raise Exception('SCIP: error in LP solver!')
        return optimize(dual=dual)

    monkeypatch.setattr(backend, 'optimize', fail_once)
    with caplog.at_level('DEBUG'):
        x, opt, status = lp.solve()
    assert len(calls) == 2
    assert status == sd.names.OPTIMAL
    assert opt == pytest.approx(-4.0)
    assert not [r for r in caplog.records if r.levelno >= 40]
    assert backend.getIntParam(__import__('pyscipopt').SCIP_LPPARAM.FROMSCRATCH) == 0

    def fail(dual=True):
        raise Exception('SCIP: error in LP solver!')

    monkeypatch.setattr(backend, 'optimize', fail)
    x, opt, status = lp.solve()
    assert status == sd.names.ERROR
    assert isnan(opt) and all(isnan(x))
    assert isnan(lp.slim_solve())


@pytest.mark.skipif(sd.names.SCIP not in sd.avail_solvers, reason="SCIP not installed")
def test_scip_lp_stopped_early_is_not_optimal():
    """A SoPlex solve stopped by its iteration limit has a finite objective but is not optimal."""
    from pyscipopt import SCIP_LPPARAM
    from scipy import sparse
    lp = sd.MILP_LP(c=[1.0, 1.0, 1.0],
                    A_ineq=sparse.csr_matrix(-np.eye(3)),
                    b_ineq=[-1.0] * 3,
                    A_eq=sparse.csr_matrix((0, 3)),
                    b_eq=[],
                    lb=[0.0] * 3,
                    ub=[10.0] * 3,
                    solver=sd.names.SCIP)
    lp.backend.setIntParam(SCIP_LPPARAM.LPITLIM, 1)
    _, opt, status = lp.solve()
    assert status == sd.names.ERROR
    assert isnan(opt)
    lp.backend.setIntParam(SCIP_LPPARAM.LPITLIM, 2**31 - 1)
    _, opt, status = lp.solve()
    assert status == sd.names.OPTIMAL
    assert opt == pytest.approx(3.0)


def test_glpk_unproven_infeasibility_is_resolved(monkeypatch):
    """GLPK's GLP_INFEAS (current basis infeasible) and a dual-simplex GLP_NOFEAS are no proof.

    The first simplex call is cut short: with an iteration limit of one, the slack basis of
    x_i >= 1 (as rows) is still primal infeasible. Next, the dual simplex is made to report
    GLP_NOFEAS on the feasible LP. Both must end OPTIMAL, not INFEASIBLE."""
    import swiglpk
    import straindesign.glpk_interface as glpk_interface
    from scipy import sparse
    simplex = glpk_interface.glp_simplex
    get_status = glpk_interface.glp_get_status

    def build():
        return sd.MILP_LP(c=[1.0, 1.0, 1.0],
                          A_ineq=sparse.csr_matrix(-np.eye(3)),
                          b_ineq=[-1.0] * 3,
                          A_eq=sparse.csr_matrix((0, 3)),
                          b_eq=[],
                          lb=[0.0] * 3,
                          ub=[10.0] * 3,
                          solver=sd.names.GLPK)

    calls = []

    def simplex_itlim_once(prob, params):
        calls.append(1)
        if len(calls) > 1:
            return simplex(prob, params)
        it_lim, params.it_lim = params.it_lim, 1
        try:
            return simplex(prob, params)
        finally:
            params.it_lim = it_lim

    monkeypatch.setattr(glpk_interface, 'glp_simplex', simplex_itlim_once)
    _, opt, status = build().solve()
    assert status == sd.names.OPTIMAL
    assert opt == pytest.approx(3.0)
    monkeypatch.setattr(glpk_interface, 'glp_simplex', simplex)

    lp = build()
    lp.set_lp_method(sd.names.LP_METHOD_DUAL)
    reported = []

    def get_status_nofeas_once(prob):
        if not reported:
            reported.append(1)
            return swiglpk.GLP_NOFEAS
        return get_status(prob)

    monkeypatch.setattr(glpk_interface, 'glp_get_status', get_status_nofeas_once)
    _, opt, status = lp.solve()
    assert status == sd.names.OPTIMAL
    assert opt == pytest.approx(3.0)
    assert lp.get_lp_method() == sd.names.LP_METHOD_DUAL


@pytest.mark.parametrize('constraints', [
    None,
    ['r_BM >= 1'],
    ['r_BM >= 1', 'r_P - 0.4 r_S >= 0'],
    ['r_BM >= 100'],
])
def test_essential_reactions_small(curr_solver, model_weak_coupling, constraints):
    """The essential reactions are those whose flux range excludes zero; an empty region has none."""
    from straindesign.speedy_fva import essential_reactions
    kw = dict(solver=curr_solver) if constraints is None else dict(solver=curr_solver, constraints=constraints)
    ranges = sd.fva(model_weak_coupling, **kw)
    by_ranges = {r for r, (lo, hi) in ranges.iterrows() if min(abs(lo), abs(hi)) > 1e-8 and lo * hi > 0}
    assert essential_reactions(model_weak_coupling, **kw) == by_ranges


def test_essential_reactions_core(curr_solver, model_core):
    """On a core model with growth asked for, in both aerobic and anaerobic conditions, and with a
    reaction that only runs backwards."""
    from straindesign.speedy_fva import essential_reactions
    bio = [r.id for r in model_core.reactions if r.objective_coefficient][0]
    for constraints in ([f'{bio} >= 0.1'], [f'{bio} >= 0.05', 'EX_o2_e = 0'], [f'{bio} >= 0.1', 'EX_glc__D_e <= -5']):
        ranges = sd.fva(model_core, solver=curr_solver, constraints=constraints)
        by_ranges = {r for r, (lo, hi) in ranges.iterrows() if min(abs(lo), abs(hi)) > 1e-8 and lo * hi > 0}
        found = essential_reactions(model_core, solver=curr_solver, constraints=constraints)
        assert found == by_ranges
        assert bio in found and 'EX_glc__D_e' in found
