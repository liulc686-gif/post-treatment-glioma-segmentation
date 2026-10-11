import unittest
import numpy as np
from metrics import dice, precision, sensitivity, volume_error, complete_miss, lesion_wise_dice
from confidence import confident_failure, rank_auc, precision_recall_auc

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.zeros((8,8,8), bool); self.ref[1:3,1:3,1:3] = 1; self.ref[5:7,5:7,5:7] = 1
    def test_empty_masks(self):
        z = np.zeros_like(self.ref); self.assertTrue(np.isnan(dice(z,z))); self.assertEqual(complete_miss(z,z), 0)
    def test_perfect_and_miss(self):
        self.assertEqual(dice(self.ref,self.ref), 1); self.assertEqual(sensitivity(np.zeros_like(self.ref),self.ref), 0); self.assertEqual(complete_miss(np.zeros_like(self.ref),self.ref), 1)
    def test_multiple_lesions(self):
        self.assertAlmostEqual(lesion_wise_dice(self.ref,self.ref), 1); self.assertEqual(volume_error(self.ref,self.ref), 0); self.assertEqual(precision(self.ref,self.ref), 1)
    def test_confident_failure(self):
        self.assertEqual(confident_failure(.95,.2,.9,.5), 1); self.assertEqual(confident_failure(.7,.2,.9,.5), 0)
    def test_auc(self):
        self.assertEqual(rank_auc([.9,.1],[1,0]), 1); self.assertGreater(precision_recall_auc([.9,.1],[1,0]), .5)

if __name__ == '__main__': unittest.main()
