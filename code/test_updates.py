"""Small deterministic regression tests. Run with python code/test_updates.py."""
import unittest
import numpy as np
import pandas as pd
from unittest.mock import patch
import model
from analyze import paired,holm

class Checks(unittest.TestCase):
    def test_bad_allocation(self):
        z = {'y': np.arange(24) % 2, 'x': np.ones((24,2))}
        for k, split in [(5,'IID'), (6,'typo'), (4,'Skew')]:
            with self.assertRaises(ValueError):
                model.allocate(z,k,1,split,0)

    def test_corruption_bounds(self):
        z = {'y': np.arange(600) % 2, 'x': np.ones((600,2))}
        def labels(rate):
            return model.allocate(z,6,1,'IID',rate)[1]
        for rate in (-1, 101, np.nan, np.inf, None, '20'):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                labels(rate)
        clean = labels(0)
        for rate, count in [(False,0),(True,120),(1,120),(20,40),(40,80),(60,120),(100,200)]:
            self.assertEqual(np.count_nonzero(labels(rate) != clean), count)

    def test_unknown_method(self):
        for key in ('FedAvgg', 'F_NoHistor', 'M_Typo', 'Tune:1:2', 'Tune:nan:1:0.9'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                model.update(key,np.zeros(2),np.ones((6,2)),{},None,None,0,1)

    def test_constant(self):
        x=pd.Series(np.zeros(24))
        for y in (x,x+.1):
            res=paired(x,y)
            for field in ['paired_t','low','high','dz']:
                self.assertTrue(np.isnan(res[field]))
            self.assertTrue(np.isfinite(res['wilcoxon']))
        np.testing.assert_allclose(holm(pd.Series([.03,np.nan,.01])),[.06,np.nan,.03])
    @patch('model.selected',return_value=(.5,1.,.9))
    def test_ablation(self,_):
        g=np.array([[1.,1.],[1.,-1.]])
        d=np.column_stack([np.zeros(6),np.arange(6.)])
        state={}
        def weights():
            return model.plane(d,g,np.ones(2),state,.2,'F_NoProgress')[1]
        before=weights()
        d[:,0]=np.arange(6)
        np.testing.assert_allclose(before,weights())
        self.assertNotIn('hist',state)
    def test_lsh(self):
        d=np.array([[1.,1.],[2.,1.],[1.,-1.],[-1.,1.],[-1.,-1.],[-2.,-2.]])
        for order in [np.arange(6),np.array([2,5,1,4,0,3])]:
            state={'lsh':np.eye(2),'last':np.ones(2)}
            step,w,_=model.update('LSHFed',np.zeros(2),d[order],state,None,None,0,1)
            expected=np.array([2,2,1,1,0,0])/6
            np.testing.assert_allclose(w,expected[order])
            np.testing.assert_allclose(step,expected@d)
if __name__=='__main__':unittest.main()
