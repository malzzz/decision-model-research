"""Semantic attribution checks for the synthetic execution rules."""
import random
import unittest
from generators import D
from validators.D import check
from validators.ledger_checks import exercise, certify


class Semantics(unittest.TestCase):
    def test_development(self):
        for g in D.info:
            with self.subTest(generator=g):
                exercise(D, check, g)

    def test_zero_and_priority(self):
        c = D.make('D01', random.Random(72), 1, 0)
        a,b,_ = c['participants']
        s,t = c['collector'], c['focus']
        rows = [[a,b,t,5],[b,a,t,5],[a,s,t,5],[s,a,t,5]]
        c['frames'][0]['leaves'] = rows
        self.assertEqual(certify(D, check, 'D01', c)[0]['result'], 'rebalance')
        rows[2][3] += 1
        self.assertEqual(certify(D, check, 'D01', c)[0]['result'], 'fee-bearing')

    def test_reserve_signs(self):
        c = D.make('D02', random.Random(48), 2, 0)
        x,y = c['pool_assets']
        for a,b,expected in [(0,0,'transfer'), (1,-1,'swap'), (-1,0,'withdrawal'), (1,2,'deposit')]:
            c['log'] = [['u',x,4],['v',x,-4-a],['u',y,6],['v',y,-6-b]]
            self.assertEqual(certify(D, check, 'D02', c)[0]['result'], expected)
