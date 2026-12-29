import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from msan_research.monitoring import FEATURES, Monitor, Policy, route


class TestMonitoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(113)
        cls.labels = np.repeat(np.arange(5), 100)
        cls.x = cls.labels + rng.normal(0, 0.45, 500)
        cls.y = cls.x[::5]
        X = pd.DataFrame(rng.normal(size=(100, 10)), columns=FEATURES)
        cls.forest = ExtraTreesClassifier(
            n_estimators=12, n_jobs=1, random_state=17
        ).fit(X, np.arange(100) % 2)
        cls.policy = Policy(100, 0.7, 1e6, 1, 1, 1)

    def test_cutoffs(self):
        for n in (100, 500):
            p = Policy(n, 0.7, 1, 1, 1, 1)
            for prob in (np.nextafter(0.7, 0), 0.7, np.nextafter(0.7, 1)):
                for f in (np.nextafter(1.0, 0), 1.0, np.nextafter(1.0, 2)):
                    for j in (np.nextafter(1.0, 0), 1.0, np.nextafter(1.0, 2)):
                        gate, score, flag = route(prob, f, p, j)
                        self.assertEqual(gate, prob > 0.7 and f <= 1)
                        self.assertEqual(flag, f > 1 or (gate and j > 1))
                        self.assertEqual(score, max(f, j) if gate else f)

    def test_distinct_routing_and_detection_cutoffs(self):
        # Public synthetic policies exercise both threshold orderings.
        def near(x):
            return (np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf))

        count = 0
        for size, threshold in ((100, 0.9), (500, 1.1)):
            policy = Policy(size, 0.7, 1, 1, 1, threshold)
            grid = near(1.0) + near(threshold) + (0.0,)
            for p in near(policy.gate_cut):
                for f in grid:
                    for j in grid:
                        expected = p > policy.gate_cut and f <= 1
                        gate, score, flag = route(p, f, policy, j if expected else None)
                        self.assertEqual(gate, expected)
                        self.assertEqual(score, j if expected and j > f else f)
                        self.assertEqual(flag, f > threshold or (expected and j > threshold))
                        count += 1
        self.assertEqual(count, 294)

    def test_errors(self):
        for prob, f in [(np.nan, 1), (2, 1), (0.5, np.inf), (0.8, -1), (0.8, 1)]:
            with self.assertRaises(ValueError):
                route(prob, f, self.policy)
        for n in [99, 101, 500.0]:
            with self.assertRaises(ValueError):
                Policy(n, 0.5, 1, 1, 1, 1)

    def test_schema(self):
        with self.assertRaises(ValueError):
            Monitor(-self.x, self.labels, self.forest, self.policy)
        with self.assertRaises(ValueError):
            Monitor(self.x, self.labels % 4, self.forest, self.policy)
        with self.assertRaises(ValueError):
            Policy.from_records(100, {"features": FEATURES[::-1]}, {})

    def test_monitor_size(self):
        m = Monitor(self.x, self.labels, self.forest, self.policy)
        for y in (self.x, self.y[:, None], self.y * np.nan):
            with self.assertRaises(ValueError):
                m.evaluate(y)

    def test_skip_joint(self):
        m = Monitor(self.x, self.labels, self.forest, Policy(100, 1, 1e6, 1, 1, 1))
        with patch("msan_research.monitoring.joint") as fn:
            r = m.evaluate(self.y)
            fn.assert_not_called()
        self.assertFalse(r.escalated)
        self.assertIsNone(r.joint_ratio)

    def test_joint(self):
        m = Monitor(self.x, self.labels, self.forest, Policy(100, 0, 1e6, 1, 1, 1))
        r = m.evaluate(self.y)
        self.assertTrue(r.escalated)
        self.assertEqual(r.adaptive_score, max(r.fast_ratio, r.joint_ratio))
        with patch("msan_research.monitoring.joint", return_value=(None, 0, 0)):
            with self.assertRaises(RuntimeError):
                m.evaluate(self.y)
