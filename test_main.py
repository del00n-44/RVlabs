import copy
import json
from pathlib import Path
import unittest
import numpy as np
from main import objective, tournament, crossover, mutate, genetic_algorithm, random_search

class AlgorithmTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path(__file__).with_name('config.json').read_text())
        self.rng = np.random.default_rng(42)

    def test_zero(self):
        self.assertEqual(objective(np.zeros(8)), 0)

    def test_weights(self):
        self.assertEqual(objective(np.ones(8)), 36)

    def test_known_point(self):
        x = np.zeros(8); x[-1] = 2
        self.assertEqual(objective(x), 32)

    def test_vectorized(self):
        np.testing.assert_allclose(objective(np.array([np.zeros(8), np.ones(8)])), [0, 36])

    def test_crossover_bounds(self):
        a = self.rng.uniform(-10, 10, (1000, 8)); b = -a
        children = crossover(a, b, 1, self.rng)
        self.assertTrue(np.all(children >= -10) and np.all(children <= 10))

    def test_crossover_disabled(self):
        a = self.rng.normal(size=(20, 8))
        np.testing.assert_array_equal(crossover(a, -a, 0, self.rng), a)

    def test_mutation_bounds(self):
        children = mutate(np.zeros((1000, 8)), 1, 100, -10, 10, self.rng)
        self.assertTrue(np.all(children >= -10) and np.all(children <= 10))

    def test_mutation_disabled(self):
        a = np.ones((20, 8))
        np.testing.assert_array_equal(mutate(a, 0, 10, -10, 10, self.rng), a)

    def test_tournament_membership(self):
        a = np.arange(80).reshape(10, 8)
        selected = tournament(a, objective(a), 100, 3, self.rng)
        self.assertTrue(all(any(np.array_equal(x, y) for y in a) for x in selected))

    def test_ga_reproducibility(self):
        a = genetic_algorithm(self.cfg, .05, 42); b = genetic_algorithm(self.cfg, .05, 42)
        self.assertEqual(a[0], b[0]); np.testing.assert_array_equal(a[1], b[1])
        self.assertEqual(a[2], b[2])

    def test_ga_budget_and_elitism(self):
        result = genetic_algorithm(self.cfg, .05, 42)
        history = np.asarray(result[2])
        self.assertEqual(history[-1, 1], 19700)
        self.assertEqual(len(history), 201)
        self.assertTrue(np.all(np.diff(history[:, 2]) <= 0))
        self.assertAlmostEqual(objective(result[1]), result[0])
        self.assertTrue(np.all(np.abs(result[1]) <= 10))

    def test_schedule(self):
        result = genetic_algorithm(self.cfg, .05, 42)
        self.assertAlmostEqual(result[4][0], 1)
        self.assertAlmostEqual(result[4][-1], .0001)

    def test_random_budget_reproducibility(self):
        a = random_search(self.cfg, 42); b = random_search(self.cfg, 42)
        self.assertEqual(a[0], b[0]); np.testing.assert_array_equal(a[1], b[1])
        self.assertEqual(a[2][-1][1], 19700)
        self.assertTrue(np.all(np.diff(np.asarray(a[2])[:, 2]) <= 0))

if __name__ == '__main__':
    unittest.main()
