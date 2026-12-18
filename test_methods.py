import math
import unittest

import torch

from evaluate import route_label
from inference import contains_answer, fast_choice, quality
from train import RESULTS, load, lsr_loss, marginal_nll


class MethodTests(unittest.TestCase):
    def test_sequence_probability_and_gradients(self):
        s = torch.zeros(1, 2, requires_grad=True)
        lp = torch.tensor([[0.8, 0.4]]).log().requires_grad_()
        loss = marginal_nll(s, lp)
        self.assertAlmostEqual(loss.item(), -math.log(0.6), places=6)
        loss.backward()
        self.assertLess(s.grad[0, 0].item(), 0)
        torch.testing.assert_close(lp.grad, torch.tensor([[-2 / 3, -1 / 3]]))

    def test_lsr_kl_and_frozen_teacher(self):
        s = torch.zeros(1, 2, requires_grad=True)
        lp = torch.tensor([[0.8, 0.4]]).log().requires_grad_()
        loss = lsr_loss(s, lp)
        self.assertAlmostEqual(loss.item(), math.log(math.cosh(2)), places=6)
        loss.backward()
        self.assertLess(s.grad[0, 0].item(), 0)
        self.assertIsNone(lp.grad)

    def test_fast_decoding_aggregates_shared_answers(self):
        candidates = torch.tensor([[[30, 1], [20, 1], [20, 1]]])
        result = fast_choice(candidates, torch.tensor([[0.4, 0.3, 0.3]]))
        self.assertEqual(result.tolist(), [[20, 1]])

    def test_max_over_gold_and_boundaries(self):
        self.assertEqual(quality("The Nile!", ["Blue Nile", "Nile"]), (1, 1.0))
        self.assertEqual(quality("red red", ["red blue"]), (0, 0.5))
        self.assertFalse(contains_answer({"title": "", "text": "1900"}, ["19"]))

    def test_routes(self):
        self.assertEqual(route_label([1, 1, 1]), 0)
        self.assertEqual(route_label([0, 0, 0]), 1)
        self.assertEqual(route_label([0, 0.5, 1]), 2)

    def test_split_disjointness(self):
        rows = sum(load(RESULTS / "splits.json").values(), [])
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual(len({r["question"] for r in rows}), len(rows))
