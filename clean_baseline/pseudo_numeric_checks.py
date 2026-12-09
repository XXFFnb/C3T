"""Deterministic CPU regressions for numerical targets, without optimizer steps."""

import unittest

import torch

from clean_baseline.sscbm import normalized_pseudo_concepts, repair_pseudo_boundary
from clean_baseline.unit_checks import model_pair, batch


class PseudoNumericChecks(unittest.TestCase):
    def inputs(self):
        return torch.ones(1,3,2),torch.tensor([[.36591655015945435,.33254435658454895,.3015391528606415]],dtype=torch.float32)

    def test_real_rounding_bce_backward(self):
        concepts,weights=self.inputs(); raw=(concepts*weights[:,:,None]).sum(1)
        self.assertEqual(raw.max().item(),1.0000001192092896)
        audit={}; target=normalized_pseudo_concepts(concepts,weights,diagnostics=audit)
        self.assertTrue(torch.equal(target,torch.ones_like(target)))
        self.assertEqual(audit['corrected_elements'],2)
        self.assertEqual(audit['max_correction'],1.1920928955078125e-7)
        logits=torch.zeros_like(target,requires_grad=True)
        loss=torch.nn.functional.binary_cross_entropy(logits.sigmoid(),target)
        loss.backward(); self.assertTrue(torch.isfinite(loss)); self.assertTrue(torch.isfinite(logits.grad).all())

    def test_all_zero(self):
        c,w=self.inputs(); self.assertTrue(torch.equal(normalized_pseudo_concepts(c*0,w),torch.zeros(1,2)))

    def test_mixed_binary(self):
        c,w=self.inputs(); c[0,1,0]=0; c[0,0,1]=0
        raw=(c*w[:,:,None]).sum(1)
        self.assertTrue(torch.equal(normalized_pseudo_concepts(c,w),raw))

    def test_interior_bitwise_unchanged(self):
        c,w=self.inputs(); c=torch.tensor([[[.2,.8],[.4,.6],[.5,.5]]])
        self.assertTrue(torch.equal(normalized_pseudo_concepts(c,w),(c*w[:,:,None]).sum(1)))

    def test_small_lower_boundary(self):
        raw=torch.tensor([-1e-7,.5,1.],dtype=torch.float64)
        self.assertTrue(torch.equal(repair_pseudo_boundary(raw),torch.tensor([0.,.5,1.],dtype=torch.float64)))

    def test_exact_legal_bounds(self):
        raw=torch.tensor([0.,.001,.999,1.]); self.assertTrue(torch.equal(repair_pseudo_boundary(raw),raw))

    def test_nonfinite_neighbor_concepts(self):
        for value in (float('nan'),float('inf'),-float('inf')):
            c,w=self.inputs(); c[0,0,0]=value
            with self.subTest(value=value),self.assertRaises(ValueError): normalized_pseudo_concepts(c,w)

    def test_nonfinite_weights(self):
        for value in (float('nan'),float('inf'),-float('inf')):
            c,w=self.inputs(); w[0,0]=value
            with self.subTest(value=value),self.assertRaises(ValueError): normalized_pseudo_concepts(c,w)

    def test_negative_weight(self):
        c,w=self.inputs(); w[0,0]=-1e-8
        with self.assertRaises(ValueError):normalized_pseudo_concepts(c,w)

    def test_wrong_normalization(self):
        c,w=self.inputs(); w*=.9
        with self.assertRaises(ValueError):normalized_pseudo_concepts(c,w)

    def test_absolute_normalization_tolerance(self):
        # Previously the implicit rtol could accept this. Raw interior targets
        # do not justify accepting unnormalized weights.
        c=torch.full((1,3,2),.5); w=torch.tensor([[.4,.3,.300005]],dtype=torch.float64)
        with self.assertRaises(ValueError):normalized_pseudo_concepts(c,w)

    def test_illegal_neighbor_concepts(self):
        for value in (-1e-8,1.0000001,-.1,1.1):
            c,w=self.inputs(); c[0,0,0]=value
            with self.subTest(value=value),self.assertRaises(ValueError):normalized_pseudo_concepts(c,w)

    def test_illegal_raw_boundary(self):
        for value in (-1.001e-6,1+1.001e-6,-.1,1.1):
            with self.subTest(value=value),self.assertRaises(ValueError):repair_pseudo_boundary(torch.tensor([value],dtype=torch.float64))

    def test_raw_nan_inf(self):
        for value in (float('nan'),float('inf'),-float('inf')):
            with self.subTest(value=value),self.assertRaises(ValueError):repair_pseudo_boundary(torch.tensor([value]))

    def test_empty_L_batch(self):
        _,model=model_pair(); data=list(batch(mask=(False,)*4)); c,w=self.inputs()
        data[4]=c.repeat(4,1,1);data[5]=w.repeat(4,1)
        loss,result=model._run_step(tuple(data),0,train=True); loss.backward()
        self.assertEqual(float(result['c_loss_labeled']),0.)
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertEqual(model.last_pseudo_numeric['corrected_elements'],8)

    def test_empty_U_batch(self):
        _,model=model_pair(); loss,result=model._run_step(batch(mask=(True,)*4),0,train=True); loss.backward()
        self.assertEqual(float(result['c_loss_unlabeled']),0.)
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertEqual(model.last_pseudo_numeric['status'],'EMPTY_U')
