import unittest
from unittest.mock import patch
import numpy as np
from msan_research import grouped_evaluate, render_html
from msan_research.grouped import _intervals
from msan_research.__main__ import read_csv
from pathlib import Path


class GroupedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.groups, _ = read_csv(Path("examples/grouped.csv"))
        cls.report = grouped_evaluate(*cls.data,cls.groups,folds=3,mode=0,repeats=100)

    def test_repeatability(self):
        self.assertEqual(self.report,grouped_evaluate(*self.data,self.groups,folds=3,mode=0,repeats=100))

    def test_pooled(self):
        r=self.report
        self.assertEqual(sum(f['groups'] for f in r['folds']),60)
        self.assertEqual(sum(f['rows'] for f in r['folds']),240)
        self.assertAlmostEqual(r['paired']['accuracy_gain']['estimate'],r['adjusted']['accuracy']-r['baseline']['accuracy'])
        self.assertAlmostEqual(r['paired']['mae_reduction']['estimate'],r['baseline']['mae']-r['adjusted']['mae'])

    def test_disjoint(self):
        x=np.array([[i+1,-1,-2,-3] for i in range(8)])
        seen=[]
        def capture(a,*args):
            seen.append(set(a[:,0]))
            return np.zeros(4)
        with patch('msan_research.grouped.fit_candidate',capture):
            r=grouped_evaluate(x,[2]*8,[1]*8,['A',' a ','B','b','C','c','D','d'],folds=2)
        self.assertTrue(seen[0].isdisjoint(seen[1]))
        self.assertEqual(len(seen[0]),4)
        self.assertTrue(any({1,2}<=s for s in seen))
        self.assertEqual(r['paired']['accuracy_gain']['interval95'],[0,0])

    def test_unequal_groups(self):
        delta=np.array([[1,0],[1,0],[-1,0]])
        s=_intervals(delta,np.array([0,0,1]),500,np.random.default_rng(2))
        self.assertAlmostEqual(s['accuracy_gain']['estimate'],1/3)
        self.assertEqual(s['accuracy_gain']['interval95'],[-1,1])

    def test_controls(self):
        for kw in [dict(folds=1),dict(folds=61),dict(repeats=0),dict(seed=-1),dict(mode=6)]:
            with self.assertRaises(ValueError):
                grouped_evaluate(*self.data,self.groups,**kw)

    def test_no_ids(self):
        html=render_html(dict(self.report,scope='<script>'))
        self.assertNotIn('<script>',html)
        self.assertFalse(any(g in html for g in self.groups))
        self.assertIn('95%',html)

    def test_invalid_heldout_order(self):
        with patch('msan_research.grouped.fit_candidate',return_value=[0,5,0,0]):
            with self.assertRaises(ValueError):
                grouped_evaluate(*self.data,self.groups)
