import unittest
from msan_research.exact_ordinal import evaluate

class ExactOrdinalCandidate(unittest.TestCase):
    def test_strict_boundary(self):
        for method in ("exact","hybrid"):
            for delta,expected in [(0.,False),(2.**-60,True)]:
                correct,flags=evaluate([[2.,.2,-1.,-2.]],[3],[1.],[0.,delta,0.,0.],method=method)
                self.assertEqual(correct.tolist(),[True])
                self.assertEqual(flags.tolist(),[[True,True,True,expected]])
    def test_reject_crossing(self):
        for method in ("exact","hybrid"):
            with self.assertRaises(ValueError):
                evaluate([[2.,.2,-1.,-2.]],[3],[1.],[0.,3.,0.,0.],method=method)
    def test_reject_overflow(self):
        for method in ("exact","hybrid"):
            with self.assertRaises(ValueError):
                evaluate([[1e308,2.,1.,0.]],[5],[1.],[1e308,0.,0.,0.],method=method)
