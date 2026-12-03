"""CPU-only checks: independent reference, mask semantics and suite coverage."""
import unittest
from masks import MASKS, chunked_reference, mask_callback, metadata
from suite import cases, case_id

try:
    import torch
except ImportError:
    torch = None


class MatrixTests(unittest.TestCase):
    def test_cases_are_distinct_and_cover_28_and_32_core_boundaries(self):
        for stage in ("smoke", "validation", "compiler", "benchmark", "tails", "profile"):
            matrix = list(cases(stage))
            self.assertEqual(len(matrix), len({case_id(c) for c in matrix}))
        self.assertEqual({c["length"]//128 for c in cases("tails")}, {27,28,29,31,32,33})


@unittest.skipIf(torch is None, "Torch unavailable on this host")
class ReferenceTests(unittest.TestCase):
    def test_chunked_gradients_against_autograd_with_gqa(self):
        torch.manual_seed(4)
        q = torch.randn(1, 4, 32, 8, requires_grad=True)
        k = torch.randn(1, 2, 32, 8, requires_grad=True)
        v = torch.randn(1, 2, 32, 8, requires_grad=True)
        grad = torch.randn_like(q)
        rule = mask_callback("text_image", metadata(torch,32,1))
        rows = torch.arange(32)[:,None]
        columns = torch.arange(32)[None,:]
        p = ((q @ k.repeat_interleave(2,1).transpose(-1,-2)) / 8**.5).masked_fill(~rule(0,0,rows,columns),float("-inf")).softmax(-1)
        out = p @ v.repeat_interleave(2,1)
        out.backward(grad)
        expected = (out.detach(),q.grad,k.grad,v.grad)
        actual = chunked_reference(torch,q,k,v,grad,rule,chunk=7)
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-6)

    def test_dynamic_rules_preserve_valid_rows_and_change_connections(self):
        x = torch.arange(128)
        for strategy in MASKS:
            masks = [mask_callback(strategy, metadata(torch,128,i))(0,0,x[:,None],x[None,:]) for i in range(3)]
            for mask in masks:
                self.assertTrue(mask.diagonal().all())
            if strategy != "causal":
                self.assertFalse(torch.equal(masks[0], masks[1]))


if __name__ == "__main__":
    unittest.main()
