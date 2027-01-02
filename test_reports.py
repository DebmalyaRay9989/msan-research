import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from msan_research import evaluate_holdout, summarize
from msan_research.__main__ import main, read_csv
from benchmark import verify

DATA = ([[.5, -.5, -1.5, -2.5]], [2], [5])


class Reports(unittest.TestCase):
    def test_reference(self):
        self.assertEqual(verify(4096)['mismatches'], 0)

    def test_confusion_direction(self):
        r = summarize(DATA[0], [3], [5])
        self.assertEqual(r['confusion'][2][1], 1)
        self.assertEqual(r['mae'], 1)
        self.assertEqual(r['correct_above_rate'], [0]*4)

    def test_exact_boundary(self):
        self.assertEqual(summarize(*DATA)['correct_above_count'], [1,1,0,0])

    def test_tie_neighbors(self):
        for v,y in [(0.,1),(np.nextafter(0.,1),2),(np.nextafter(0.,-1),1)]:
            self.assertEqual(summarize([[v,-1,-2,-3]],[y],[1])['accuracy'], 1)

    def test_overflow(self):
        with self.assertRaises(ValueError):
            summarize([[1e308,2,1,0]], [5], [1], [1e308,0,0,0])

    def test_overlap_before_fit(self):
        with patch('msan_research.report.fit_candidate') as fit:
            with self.assertRaises(ValueError):
                evaluate_holdout(DATA, DATA, [' Example '], ['example'])
            fit.assert_not_called()

    def test_invalid_groups(self):
        for ids in [[], [''], [None], [np.nan], 'a', [True]]:
            with self.assertRaises(ValueError):
                evaluate_holdout(DATA, DATA, ids, ['test'])

    def test_modes(self):
        a,g,_ = read_csv(Path('examples/calibration.csv'))
        b,h,_ = read_csv(Path('examples/test.csv'))
        for m in range(6):
            r = evaluate_holdout(a,b,g,h,m)
            self.assertEqual(r['adjusted']['rows'], 15)
            self.assertEqual(r['baseline'], summarize(*b))

    def cli(self,*args):
        buf=io.StringIO()
        with patch('sys.argv',['msan-research',*args]),redirect_stdout(buf),redirect_stderr(io.StringIO()):
            main()
        return buf.getvalue()

    def test_cli(self):
        r=self.cli('audit','examples/test.csv','--calibration','examples/calibration.csv','--mode','0')
        self.assertEqual(json.loads(r)['mode'],0)
        self.assertNotIn('calibration0',r)

    def test_bad_csv(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'bad.csv'
            for body in ['bad','group,label,gradient,l1,l2,l3,l4\na,1,xx,4,3,2,1']:
                p.write_text(body)
                with self.assertRaises(SystemExit):
                    self.cli('audit',str(p))

    def test_keep_output(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'report'
            p.write_text('keep')
            with self.assertRaises(SystemExit):
                self.cli('audit','examples/test.csv','--output',str(p))
            self.assertEqual(p.read_text(),'keep')
