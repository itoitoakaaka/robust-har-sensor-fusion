import unittest

import numpy as np
import torch
from sklearn.metrics import f1_score

from analyze import scores
from corruptions import CONDITIONS, corrupt, train_corrupt
from data import split_windows, synthetic
from models import Fusion


class Checks(unittest.TestCase):
    def setUp(self):
        self.x = torch.ones(32, 2, 3, 128)

    def test_missing(self):
        x, mask = corrupt(self.x, "missing_gyro")
        self.assertTrue((x[:, 1] == 0).all())
        self.assertTrue((mask[:, 1] == 0).all() and (mask[:, 0] == 1).all())

    def test_gate(self):
        model = Fusion("gate_corrupt")
        x, mask = corrupt(self.x, "missing_acc")
        logits, w = model(x, mask)
        self.assertEqual(tuple(logits.shape), (32, 6))
        self.assertTrue((w[:, 0] == 0).all() and (w.sum(1) == 1).all())

    def test_shared_draws_and_noise_scaling(self):
        for c in CONDITIONS:
            a, m = corrupt(self.x, c, 4)
            b, n = corrupt(self.x, c, 4)
            self.assertTrue(torch.equal(a, b) and torch.equal(m, n))
        low, _ = corrupt(self.x, "noise_acc_0.5", 4)
        high, _ = corrupt(self.x, "noise_acc_2.0", 4)
        self.assertTrue(torch.allclose(4 * (low - self.x), high - self.x, atol=1e-6))

    def test_partial_contiguous_all_axes(self):
        x, m = corrupt(self.x, "partial_acc", 7)
        gap = x[:, 0] == 0
        self.assertTrue((gap.sum(-1) == 64).all() and (m == 1).all())
        self.assertTrue(torch.equal(gap[:, 0], gap[:, 2]) and (x[:, 1] == 1).all())
        for row in gap[:, 0]:
            self.assertEqual(int(torch.where(row)[0].diff().max()), 1)

    def test_training_corruption(self):
        x, mask = train_corrupt(self.x)
        self.assertTrue((mask.sum(1) >= 1).all())
        self.assertEqual(x.shape, self.x.shape)
        self.assertTrue((self.x == 1).all())

    def test_mean_control(self):
        m = torch.ones(len(self.x), 2)
        _, weights = Fusion("mean_corrupt")(self.x, m)
        self.assertTrue((weights == 0.5).all())
        self.assertIsNone(Fusion("concat_corrupt")(self.x, m)[1])

    def test_subjects(self):
        (x, y, ids), (_, _, test_ids) = synthetic()
        tr, va = split_windows(x, y, ids, test_ids)
        self.assertTrue(set(ids[tr]).isdisjoint(ids[va]))
        with self.assertRaises(AssertionError):
            split_windows(x, y, ids, ids[tr][:9])

    def test_f1_with_absent_predictions(self):
        y = np.arange(6).repeat(5)
        pred = np.zeros(len(y), dtype=int)
        cm = np.bincount(6 * y + pred, minlength=36).reshape(6, 6)
        acc, f1 = scores(cm)
        self.assertAlmostEqual(acc, (pred == y).mean())
        self.assertAlmostEqual(
            f1, f1_score(y, pred, average="macro", labels=range(6), zero_division=0)
        )


if __name__ == "__main__":
    unittest.main()
