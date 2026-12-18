import math
import re
import unittest

import torch

from analyze_refinement import aggregate
from evaluate import gated_routes, route_label
from inference import contains_answer, fast_choice, quality
from refine import BUDGET, OUT, select_routes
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

    def test_length_normalized_teacher_with_prior(self):
        prior = torch.tensor([[0.5, -0.5]], requires_grad=True)
        logp = torch.tensor([[0.25, 0.04]]).log().requires_grad_()
        scores = torch.zeros_like(logp, requires_grad=True)
        loss = lsr_loss(scores, logp, beta=0.3, lengths=torch.tensor([[2, 2]]), prior=prior)
        # The teacher logit difference is (0.5 - 0.2) / 0.3 + 1 = 2.
        self.assertAlmostEqual(loss.item(), math.log(math.cosh(1)), places=6)
        loss.backward()
        self.assertLess(scores.grad[0, 0].item(), 0)
        self.assertIsNone(prior.grad)
        self.assertIsNone(logp.grad)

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

    def test_gated_routes(self):
        p = torch.tensor([[0.8, 0.1, 0.1], [0.95, 0.03, 0.02], [0, 0.3, 0.7], [0, 1, 0]])
        self.assertEqual(gated_routes(p, 0.8, 0.6).tolist(), [1, 0, 2, 1])
        self.assertEqual(gated_routes(p, 1, 1).tolist(), [1] * 4)
        self.assertEqual(gated_routes(p, 0, 0).tolist(), p.argmax(-1).tolist())

    def test_route_budget(self):
        p = torch.tensor([[0.96, 0.02, 0.02], [0.52, 0.4, 0.08], [0.1, 0.1, 0.8]])
        branches = [[{"em": i, "f1": i}] * 3 for i in (0, 1, 0)]
        choice = select_routes(p, branches)["selected"]
        self.assertLessEqual(choice["searches"], BUDGET)
        self.assertEqual(choice["counts"], [1, 2, 0])

    def test_seed_aggregation_keeps_questions_paired(self):
        records = {"a": [{"em": 1, "f1": 1.0}, {"em": 0, "f1": 0.5}],
                   "b": [{"em": 1, "f1": 1.0}, {"em": 1, "f1": 1.0}]}
        means, scores = aggregate(records, ["a", "b"])
        self.assertEqual(means, [{"em": 1, "f1": 1.0}, {"em": 0.5, "f1": 0.75}])
        self.assertAlmostEqual(scores["em"]["mean"], 75)
        self.assertAlmostEqual(scores["em"]["sd"], 50 / math.sqrt(2))

    def test_split_disjointness(self):
        rows = sum(load(RESULTS / "splits.json").values(), [])
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual(len({r["question"] for r in rows}), len(rows))

    @unittest.skipUnless((OUT / "splits.json").exists(), "Run refine.py lsr to create round 2")
    def test_independent_confirmation(self):
        extra = load(OUT / "splits.json")
        self.assertEqual([len(extra[k]) for k in ("cal", "confirm")], [768, 2048])
        rows = sum(load(RESULTS / "splits.json").values(), []) + sum(extra.values(), [])
        self.assertEqual(len({q["id"] for q in rows}), len(rows))
        keys = {" ".join(re.findall(r"\w+", q["question"].lower())) for q in rows}
        self.assertEqual(len(keys), len(rows))
