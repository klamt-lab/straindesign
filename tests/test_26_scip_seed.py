"""The SCIP backend passes the seed and the thread count to SCIP."""
import pytest
import straindesign as sd
from straindesign.names import *


def _scip_milp(**kw):
    from scipy import sparse
    return sd.MILP_LP(c=[-1.0, -1.0],
                      A_ineq=sparse.csr_matrix([[1.0, 1.0]]),
                      b_ineq=[3.0],
                      A_eq=sparse.csr_matrix((0, 2)),
                      b_eq=[],
                      lb=[0.0, 0.0],
                      ub=[1.0, 1.0],
                      vtype='BB',
                      solver=SCIP,
                      **kw)


def test_scip_milp_uses_the_given_seed():
    if SCIP not in sd.avail_solvers:
        pytest.skip('SCIP not available')
    milp = _scip_milp(seed=7, milp_threads=1)
    assert milp.backend.getParam('randomization/randomseedshift') == 7
    assert milp.backend.getParam('parallel/maxnthreads') == 1
    assert milp.solve()[2] == OPTIMAL
    assert milp.backend.getParam('randomization/randomseedshift') == 7


def test_scip_milp_uses_the_logged_seed(caplog):
    if SCIP not in sd.avail_solvers:
        pytest.skip('SCIP not available')
    with caplog.at_level('INFO'):
        milp = _scip_milp()
    logged = [int(r.getMessage().split(':')[1]) for r in caplog.records if 'MILP Seed' in r.getMessage()]
    assert len(logged) == 1
    assert milp.backend.getParam('randomization/randomseedshift') == logged[0]
