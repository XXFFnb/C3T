"""Synthetic tests only. No historical images, annotations, checkpoints or predictions are opened."""
import csv
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from .common import ARMS, BRANCHES, RANDOM_SEEDS, SCHEMA, SEEDS, SETTINGS, csv_out, read, sha, source_hashes, write
from .predict import predict_endpoint
from .rotation import decompose, norm, random_tangent, semantic_head, variants
from .score import polarity_metrics, task_scores
from .summarize import METRICS, aggregate, main as summarize, render, screen


class InterventionTests(unittest.TestCase):
    def test_proxy_class_means_and_exclusions(self):
        w = np.zeros((4,4,3))
        states = np.array([[1,1,0,1],[1,1,0,0],[0,1,0,1],[1,1,0,0]],dtype=np.int8)
        reliable = np.ones_like(states,bool)
        reliable[-1,0] = False
        w[:,0,:] = [[2,2,0],[2,0,0],[1,1,0],[777,999,666]]
        g, valid, support = semantic_head(w,states,reliable)
        np.testing.assert_array_equal(valid,[1,0,0,0])
        np.testing.assert_allclose(g[0],[1,0,0])
        self.assertTrue(support[1]['missing_negative'] and support[2]['missing_positive'] and support[3]['zero_difference'])
        self.assertEqual(support[0]['positive_classes'],2)

    def test_geodesics_random_and_noops(self):
        e, f, _ = np.eye(3)
        x = np.stack([e,e,-e,e*0,e]).astype('f')
        g = np.stack([f,e,e,f,f])
        valid = np.array([1,1,1,1,0],bool)
        center = np.array([.5,.25,-.5],dtype='f')
        plus,minus = np.tile(center+x,(3,1,1)),np.tile(center-x,(3,1,1))
        items = list(variants(plus,minus,g,valid,12))
        geo = items[0][3]
        self.assertEqual([int(m.sum()) for m in geo.reasons.values()],[3,3,3,3])
        directions = {}
        for (arm,ratio,seed),(p,n,errors,_) in zip(SETTINGS,items):
            d = (p.astype('d')-n)*.5
            np.testing.assert_allclose((p.astype('d')+n)*.5, np.broadcast_to(center,p.shape),atol=1e-7)
            np.testing.assert_allclose(norm(d),geo.radius,atol=1e-7)
            np.testing.assert_array_equal(p[:,1:],plus[:,1:])
            if ratio == 0:
                np.testing.assert_array_equal(p,plus)
                np.testing.assert_array_equal(n,minus)
            expected = ratio*np.pi/2
            np.testing.assert_allclose(d[:,0,0],np.cos(expected),atol=1e-7)
            if arm in ('B','D'):
                np.testing.assert_allclose(d[:,0,1],np.sin(expected)*(1 if arm=='B' else -1),atol=1e-7)
            if arm == 'C' and ratio == .25:
                directions[seed] = d[:,0].tobytes()
        self.assertEqual(len(set(directions.values())),5)
        sliced = decompose(plus[1:],minus[1:],g,valid)
        np.testing.assert_array_equal(random_tangent(geo,101,12)[1:],random_tangent(sliced,101,13))

    def test_native_probability_and_offline_replay(self):
        rng = np.random.default_rng(377)
        k = 3
        w = rng.normal(size=(200,k,32)).astype('f')
        state = {'c2y_model.0.weight':torch.from_numpy(w.reshape(200,-1)),
                 'c2y_model.0.bias':torch.from_numpy(rng.normal(size=200).astype('f')),
                 'concept_prob_generators.0.weight':torch.from_numpy(rng.normal(size=(1,64)).astype('f')),
                 'concept_prob_generators.0.bias':torch.tensor([.1])}
        pos = rng.normal(size=(17,k,32)).astype('f')
        neg = rng.normal(size=pos.shape).astype('f')
        ctx = torch.from_numpy(np.concatenate((pos,neg),axis=2))
        p = torch.sigmoid(ctx @ state['concept_prob_generators.0.weight'].T+.1).numpy()[:,:,0]
        z = pos*p[:,:,None]+neg*(1-p[:,:,None])
        l = (torch.from_numpy(z.reshape(17,-1)) @ state['c2y_model.0.weight'].T+state['c2y_model.0.bias']).numpy()
        data = dict(W=w,positive=pos,negative=neg,p=p,logits=l)
        states = rng.integers(0,2,size=(200,k),dtype=np.int8)
        reliable = np.ones_like(states,bool)
        with TemporaryDirectory() as tmp:
            with patch('polarity_intervention.predict.endpoint_arrays',return_value=data), \
                 patch('cub_heldout_polarity.evaluate.load_endpoint',return_value={'state_dict':state}):
                audit = predict_endpoint(Path(tmp),'toy',{},states,reliable,csv.writer(io.StringIO()))
            with np.load(Path(tmp)/'toy.npz') as outputs:
                moved = SETTINGS.index(('B',.25,-1))
                self.assertGreater(np.abs(outputs['p'][moved]-outputs['p'][0]).max(),.001)
                self.assertGreater(np.abs(outputs['logits'][moved]-outputs['fixed_logits'][moved]).max(),.001)
                g,valid,_ = semantic_head(w,states,reliable)
                a,b,_,_ = list(variants(pos,neg,g,valid,0))[moved]
                dz = (outputs['p'][moved].astype('d')-p)[:,:,None]*(a.astype('d')-b)
                expected = dz.reshape(len(p),-1) @ w.reshape(200,-1).T
                np.testing.assert_allclose(outputs['logits'][moved]-outputs['fixed_logits'][moved],
                                           expected,atol=3e-5,rtol=1e-5)
                np.testing.assert_array_equal(outputs['logits'][SETTINGS.index(('D',0.,-1))],outputs['logits'][0])
            y = np.zeros(17,dtype=int)
            ranks = np.tile([1,2,3],(17,1))
            result = polarity_metrics('toy',data,states,reliable,y,ranks,audit['conditions'])
            self.assertGreater(result[moved]['semantic_alignment'],result[0]['semantic_alignment'])
            self.assertEqual(result[0]['semantic_slots'],17*k)
            # A label permutation can change offline scores while all frozen geometry hashes still verify.
            polarity_metrics('toy',data,states,reliable,y+5,ranks,audit['conditions'])

    def test_noop_preserves_small_endpoints_and_signed_zero(self):
        # These FP32 inputs round-trip one ULP apart through FP64 m - d.
        small = -np.nextafter(np.float32(2.**-30), np.float32(1))
        plus = np.tile(np.array([3., -0., 0.], dtype='f'), (1,5,1))
        minus = np.tile(np.array([small, 0., -0.], dtype='f'), (1,5,1))
        minus[:,4] = plus[:,4]
        g = np.array([[0,1,0],[1,0,0],[-1,0,0],[0,1,0],[0,1,0]], dtype='d')
        valid = np.array([True,True,True,False,True])
        geo = decompose(plus,minus,g,valid)
        legacy = np.float32((geo.center-geo.half)[0,0,0])
        self.assertEqual(abs(int(legacy.view('u4'))-int(small.view('u4'))), 1)
        np.testing.assert_array_equal(geo.active, [[True,False,False,False,False]])
        for (_,f,_),(p,n,_,_) in zip(SETTINGS,variants(plus,minus,g,valid,0), strict=True):
            noop = ~(geo.active & (f != 0))
            np.testing.assert_array_equal(p[noop].view('u4'),plus[noop].view('u4'))
            np.testing.assert_array_equal(n[noop].view('u4'),minus[noop].view('u4'))
            if f:
                self.assertFalse(np.array_equal(n[geo.active],minus[geo.active]))

    def test_offline_decisions(self):
        scores = np.array([[1.,2.,0.],[4.,3.,1.],[0.,1.,3.],[1.,0.,4.]])
        y = np.array([1,1,2,0])
        original = np.array([2,1,2,1])
        r = task_scores(scores,y,original)
        self.assertEqual((r['corrected'],r['worsened'],r['accuracy_pct']),(1,1,50.))
        self.assertAlmostEqual(r['margin'],(1-1+2-3)/4)

    def test_near_antipodal_and_nonfinite(self):
        e = np.array([[[1,0,0]]],dtype='f')
        g = np.array([[-1,1e-8,0.]])
        g /= np.linalg.norm(g)
        settings = list(variants(e,-e,g,np.array([True]),0))
        plus,_,_,geo = settings[SETTINGS.index(('B',.5,-1))]
        self.assertTrue(geo.active.all())
        np.testing.assert_allclose(plus[0,0],[0,1,0],atol=1e-7)
        with self.assertRaises(ArithmeticError):
            decompose(e*np.nan,-e,g,np.array([True]))

    def test_primary_screen_and_random_nesting(self):
        records = []
        for s in SEEDS:
            for model in ARMS:
                for arm,f,r in SETTINGS:
                    for branch in BRANCHES:
                        hits = (7 if arm == 'B' else (1+RANDOM_SEEDS.index(r) if arm=='C' else 0)) if f else 0
                        vals = dict.fromkeys(METRICS,0.)
                        vals.update(accuracy_pct=100*(900+hits)/1198,corrected=hits,concept_accuracy_pct=80.)
                        records.append(dict(seed=s,model=model,control=arm,fraction=f,random_seed=r,probability=branch,
                                            images=1198,valid_slots=20,**vals))
        data = pd.DataFrame(records)
        _,summary,main = aggregate(data)
        decision = screen(main)
        self.assertEqual(decision['decision'],'screen_met')
        self.assertAlmostEqual(decision['semantic_minus_random_pp'],100*4/1198)
        self.assertEqual(screen(main.assign(concept_change_pp=-.01))['decision'],'concept_review_needed')
        self.assertIn('C_mean5',render(summary,main,decision,[],dict(annotation=dict(covered_images=2,valid_slots=20))))
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            data.to_csv(out/'per_seed_metrics.csv',index=False)
            csv_out(out/'phase1_absolute.csv',[dict(K=5,endpoint='M')])
            write(out/'config.json',dict(sources=source_hashes()))
            write(out/'PREDICTIONS_COMPLETE.json',dict(schema=SCHEMA,sha256={'config.json':sha(out/'config.json')}))
            write(out/'evaluation_access.json',dict(annotation=dict(covered_images=2,valid_slots=20)))
            scored = ('phase1_absolute.csv','per_seed_metrics.csv','evaluation_access.json','PREDICTIONS_COMPLETE.json')
            write(out/'EVALUATION_COMPLETE.json',dict(schema=SCHEMA,sha256={n:sha(out/n) for n in scored}))
            with patch('polarity_intervention.summarize.OUT',out), redirect_stdout(io.StringIO()):
                summarize()
            self.assertTrue((out/'POLARITY_INTERVENTION_REPORT.md').is_file())
            for name,digest in read(out/'SUMMARY_COMPLETE.json')['sha256'].items():
                self.assertEqual(sha(out/name),digest)
        with self.assertRaises(RuntimeError):
            aggregate(data.iloc[1:])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
