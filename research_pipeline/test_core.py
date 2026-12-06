import unittest

import numpy as np

from confidence import confident_failure, precision_recall_auc, rank_auc
from metrics import (
    complete_miss,
    dice,
    lesion_wise_dice,
    precision,
    sensitivity,
    volume_error,
)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.zeros((8, 8, 8), dtype=bool)
        self.reference[1:3, 1:3, 1:3] = True
        self.reference[5:7, 5:7, 5:7] = True

    def test_empty_masks(self):
        empty = np.zeros_like(self.reference)
        self.assertTrue(np.isnan(dice(empty, empty)))
        self.assertEqual(complete_miss(empty, empty), 0)

    def test_perfect_prediction_and_complete_miss(self):
        empty = np.zeros_like(self.reference)
        self.assertEqual(dice(self.reference, self.reference), 1)
        self.assertEqual(sensitivity(empty, self.reference), 0)
        self.assertEqual(complete_miss(empty, self.reference), 1)

    def test_multiple_lesions(self):
        self.assertAlmostEqual(lesion_wise_dice(self.reference, self.reference), 1)
        self.assertEqual(volume_error(self.reference, self.reference), 0)
        self.assertEqual(precision(self.reference, self.reference), 1)

    def test_confident_failure(self):
        self.assertEqual(confident_failure(0.95, 0.2, 0.9, 0.5), 1)
        self.assertEqual(confident_failure(0.7, 0.2, 0.9, 0.5), 0)

    def test_auc(self):
        self.assertEqual(rank_auc([0.9, 0.1], [1, 0]), 1)
        self.assertGreater(precision_recall_auc([0.9, 0.1], [1, 0]), 0.5)


if __name__ == "__main__":
    unittest.main()
