"""Check the diagnostic replay's normalization, RNG state and final gradients."""

import unittest

import torch

from .audit import repeat_backward, score


class TestReplay(unittest.TestCase):
    def test_scaled_difference_and_missing_rows(self):
        a = torch.nn.Linear(2, 1, bias=False)
        a.weight.grad = torch.tensor([[3.0, 4.0]])
        ref = {"weight": torch.tensor([[3.0, 0.0]])}
        summary = score(a, ref)
        self.assertAlmostEqual(summary["relative_l2"], 4 / 3)
        self.assertEqual(summary["max_abs"], 4.0)
        self.assertEqual(summary["values"], 2)
        self.assertEqual(summary["changed"], 1)
        a.weight.grad = None
        with self.assertRaises(RuntimeError):
            score(a, ref)

    def test_gradients_once_and_no_parameter_update(self):
        model = torch.nn.Linear(4, 1, bias=False)
        optimizer = torch.optim.AdamW(model.parameters())
        before = model.weight.detach().clone()
        calls = []
        torch.manual_seed(38)
        init = torch.get_rng_state()
        expected = torch.rand(4)
        after = torch.get_rng_state()
        torch.set_rng_state(init)

        def run(role):
            calls.append(role)
            x = torch.rand(4)
            model(x).sum().backward()
            return role

        result, report = repeat_backward(model, optimizer, run, device=None)
        self.assertEqual(result, "green")
        self.assertEqual(calls, ["base", "repeat", "green"])
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        self.assertTrue(torch.equal(expected.view_as(model.weight.grad), model.weight.grad))
        self.assertTrue(torch.equal(before, model.weight))
        self.assertFalse(optimizer.state)
        self.assertEqual(report["green"]["relative_l2"], 0)
        self.assertEqual(report["repeat"]["max_abs"], 0)

    def test_detect_modified_gradient(self):
        model = torch.nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.AdamW(model.parameters())

        def run(role):
            model(torch.ones(1) * (2 if role == "green" else 1)).sum().backward()

        _, report = repeat_backward(model, optimizer, run, device=None)
        self.assertEqual(report["green"]["relative_l2"], 1.0)
        self.assertEqual(report["repeat"]["relative_l2"], 0.0)
        self.assertEqual(model.weight.grad.item(), 2.0)
