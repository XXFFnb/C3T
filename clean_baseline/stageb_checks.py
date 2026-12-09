"""Stage B CPU regression checks; no images, training or old receipt writes."""

import unittest
import numpy as np

from clean_baseline.stageb_sampling import build_schedule
from clean_baseline.stageb_analysis import freeze_d,margins,analyze_pairs


class StageBChecks(unittest.TestCase):
    def schedules(self):
        labels=np.arange(4796)%200
        pairs=[dict(target=i,base=i+5) for i in range(5)]
        one,m1=build_schedule(labels,pairs,'C1');two,m2=build_schedule(labels,pairs,'C2')
        return labels,pairs,one,two,m1,m2

    def test_exact_budget(self):
        _,_,a,b,m1,m2=self.schedules()
        self.assertEqual(a.size,b.size);self.assertEqual(a.size,94720)
        self.assertEqual(m2['uniform_exposures'],71040);self.assertEqual(m2['replay_exposures'],23680)

    def test_common_natural_permutations(self):
        _,_,a,b,_,_=self.schedules()
        for epoch in range(20):
            np.testing.assert_array_equal(a[epoch].ravel()[:3552],b[epoch,:,:48].ravel())
            self.assertEqual(len(np.unique(a[epoch])),4736)
            self.assertEqual(len(np.unique(b[epoch,:,:48])),3552)

    def test_balanced_replay_membership(self):
        labels,_,_,b,_,m=self.schedules()
        classes,counts=np.unique(labels[b[:,:,48:]],return_counts=True)
        np.testing.assert_array_equal(classes,np.arange(10));self.assertTrue((counts==2368).all())
        self.assertEqual(set(m['replay_per_class'].values()),{2368})

    def test_determinism(self):
        labels,pairs,a,_,_,_=self.schedules()
        np.testing.assert_array_equal(a,build_schedule(labels,pairs,'C1')[0])
        self.assertFalse(np.array_equal(a,build_schedule(labels,pairs,'C1',seed=1)[0]))

    def test_invalid_pool_protocol(self):
        with self.assertRaises(ValueError):build_schedule(np.zeros(4796),[dict(target=i,base=i+5) for i in range(5)],'C2')
        with self.assertRaises(ValueError):build_schedule(np.arange(4796)%200,[dict(target=1,base=2)]*5,'C2')

    def test_D_only_L_poison(self):
        class Data:pass
        ds=Data();ds.labeled_global_indices=[0,2]
        ds.data=[dict(class_label=c,attribute_label=a) for c,a in [(0,[1,0,1]),(0,[np.nan]*3),(1,[0,1,1]),(1,[np.nan]*3)]]
        d=freeze_d(ds,[dict(target=0,base=1)])[0]
        self.assertEqual(d['indices'],[0,1]);self.assertEqual(d['signs'],[1,-1])
        self.assertFalse(d['U_GT_used']);self.assertFalse(d['validation_used'])

    def test_true_multiclass_margin(self):
        selected,full=margins(np.array([[2.,1.,3.]]),[0],[1])
        self.assertEqual(selected[0],1);self.assertEqual(full[0],-1)

    def test_pair_macro_and_D_AUC(self):
        logits=np.array([[4.,0.,1.],[1.,0.,3.],[0.,4.,1.]])
        prob=np.array([[.9,.1],[.8,.2],[.1,.9]]);y=np.array([0,0,1]);truth=np.array([[1,0],[1,0],[0,1]])
        d=[dict(target=0,base=1,indices=[0,1],signs=[1,-1])]
        result,images,rows=analyze_pairs(logits,prob,prob,y,truth,np.arange(3),d)
        self.assertEqual(result['aggregate']['pair_micro_accuracy'],2/3)
        self.assertEqual(result['aggregate']['pair_macro_accuracy'],.75)
        self.assertEqual(result['aggregate']['native_D']['pair_macro_auc'],1.)
        self.assertEqual(len(images),3);self.assertEqual(len(rows),4)
        self.assertEqual(result['pairs'][0]['target']['other_competitor_counts'],{'2':1})
