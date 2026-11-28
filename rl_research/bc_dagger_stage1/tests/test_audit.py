import unittest
from ..audit_v2 import semantic_vectors_equal

class AuditComparatorTests(unittest.TestCase):
    def test_permutation_and_changed_score(self):
        original = dict(complete=True, ids=[1, 7, 3], scores=[2., 8., 8.], best=[7, 3], selected=3)
        permuted = dict(complete=True, ids=[3, 1, 7], scores=[8., 2., 8.], best=[3, 7], selected=3)
        self.assertTrue(semantic_vectors_equal(permuted, original))
        permuted['scores'][1] += .125
        self.assertFalse(semantic_vectors_equal(permuted, original))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            semantic_vectors_equal(dict(permuted, ids=[3, 3, 7]), original)
