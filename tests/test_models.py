import unittest
import numpy as np
import numpy as np
from allocation import *

def test_diagonal_minimum():
    w = optimize(np.diag([1.0, 4.0]))
    assert np.allclose(w, [0.8, 0.2], atol=1e-06)

def test_equal_risk():
    c = np.diag([0.04, 0.16, 0.09])
    w = risk_parity(c)
    assert np.allclose(risk_contributions(w, c), 1 / 3, atol=1e-05)

def test_cap_and_target():
    w = optimize(np.diag([0.04, 0.09, 0.16]), [0.04, 0.08, 0.15], 0.09, 0.6)
    np.testing.assert_allclose(w.sum(), 1, rtol=1e-06, atol=1e-12)
    assert max(w) <= 0.6000001
    assert w @ [0.04, 0.08, 0.15] >= 0.09 - 1e-07

def test_infeasible():
    with unittest.TestCase().assertRaises(ValueError):
        optimize(np.eye(3), max_weight=0.2)
    with unittest.TestCase().assertRaises(ValueError):
        optimize(np.eye(2), [0.05, 0.06], 0.2)

def test_shrink_diagonal():
    c = shrink_cov([[1, 3], [2, 5], [5, 4]], 1)
    assert c[0, 1] == 0

def test_bl_view():
    c = np.diag([0.04, 0.04])
    result = black_litterman(c, [0.5, 0.5], [[1, -1]], [0.1], [[0.0001]])
    assert result[0] > result[1]

def test_cvar():
    r = np.array([[0.1, -0.1], [0.1, -0.2], [0.1, 0.4]])
    assert np.allclose(min_cvar(r, 0.7), [1, 0])

def test_frontier():
    rows = efficient_frontier(np.eye(2), [0.05, 0.1], [0.075, 0.09])
    assert rows[1]['volatility'] > rows[0]['volatility']

def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f))
