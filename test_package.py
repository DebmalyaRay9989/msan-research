import unittest
import numpy as np
import msan_research as api

class PackageTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(5)[:,None] - np.arange(4) - .5
        self.y = np.arange(1,6)
        self.g = np.ones(5)

    def test_tie(self):
        correct, above = api.evaluate([[0,-1,-2,-3]], [1], [1])
        self.assertTrue(correct.all())
        self.assertFalse(above.any())

    def test_margin(self):
        _, above = api.evaluate(self.x,self.y,[1,3,6,12,24])
        self.assertEqual(above.sum(0).tolist(),[4,3,2,1])

    def test_invalid(self):
        for value in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                api.evaluate(self.x,self.y,[value]*5)
        with self.assertRaises(ValueError):
            api.evaluate(self.x,self.y,self.g,[0,2,0,0])

    def test_policies(self):
        for mode in range(6):
            t = api.fit_candidate(self.x,self.y,self.g,mode)
            self.assertEqual(t.shape,(4,))
            self.assertTrue(api.evaluate(self.x,self.y,self.g,t)[0].all())

    def test_radius_equality(self):
        _, above = api.evaluate([[.5,-.5,-1.5,-2.5]],[2],[5.])
        self.assertEqual(above.tolist(), [[True, True, False, False]])

    def test_invalid_inputs(self):
        for x, y, g in [(self.x, self.y[:-1], self.g),
                        (self.x, self.y + .2, self.g),
                        (self.x[:, ::-1], self.y, self.g),
                        (self.x * np.nan, self.y, self.g)]:
            with self.assertRaises(ValueError):
                api.evaluate(x, y, g)
        for mode in (-1, 6, True):
            with self.assertRaises(ValueError):
                api.fit_candidate(self.x, self.y, self.g, mode)


class SummaryTests(unittest.TestCase):
    def test_counts_at_boundary_and_missing_levels(self):
        from msan_research.__main__ import summarize
        data = dict(logits=[[.5, -.5, -1.5, -2.5]] * 2, labels=[2, 3], gradients=[5, 5])
        summary = summarize(data)
        self.assertEqual(summary["overall"], dict(n=2, correct=1, above=[1, 1, 0, 0]))
        self.assertEqual(summary["by_level"]["1"], dict(n=0, correct=0, above=[0]*4))
        self.assertEqual(summary["by_level"]["3"]["correct"], 0)
        data["offsets"] = [1]*4
        self.assertEqual(summarize(data)["by_level"]["3"]["correct"], 1)

    def test_cli(self):
        import json
        import subprocess
        import sys
        args = [sys.executable, "-m", "msan_research", "evaluate", "-"]
        data = dict(logits=[[0, -1, -2, -3]], labels=[1], gradients=[1])
        output = subprocess.check_output(args, input=json.dumps(data), text=True)
        self.assertEqual(json.loads(output)["overall"]["correct"], 1)
        data["offset"] = [1]*4
        result = subprocess.run(args, input=json.dumps(data), capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("Unexpected field", result.stderr)
