import unittest
from fractions import Fraction
from expressions import rational, same, infer, calculate


class Expressions(unittest.TestCase):
    def test_rearranged_subtraction_is_one_equivalence_class(self):
        a = ('+', ('-', 0, 1), 2)
        b = ('-', 0, ('-', 1, 2))
        self.assertTrue(same(rational(a, 3), rational(b, 3)))

    def test_division_distributes_over_sum_in_numerator(self):
        a = ('/', ('+', 0, 1), 2)
        b = ('+', ('/', 0, 2), ('/', 1, 2))
        self.assertTrue(same(rational(a, 3), rational(b, 3)))
        self.assertFalse(same(rational(a, 3), rational(('/', 0, ('+', 1, 2)), 3)))

    def test_true_training_example_has_a_unique_operation_graph(self):
        tree = infer([64, 36, 4], Fraction(7))
        self.assertIsNotNone(tree)
        result, _ = calculate(tree, [64, 36, 4])
        self.assertEqual(result, 7)

    def test_coincidental_numeric_matches_do_not_become_training_graphs(self):
        self.assertIsNone(infer([1, 1, 1], Fraction(1)))

    def test_solution_trace_and_quantity_constraints(self):
        self.assertEqual(calculate(('-', ('*', 0, 1), 2), [4, 6, 5]),
                         (19, ['4 * 6 = 24.', '24 - 5 = 19.']))
        with self.assertRaises(ValueError):
            calculate(('/', 0, 1), [5, 2])
        with self.assertRaises(ValueError):
            calculate(('-', 0, 1), [2, 5])


if __name__ == '__main__':
    unittest.main()
