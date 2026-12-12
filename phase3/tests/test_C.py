"""Accounting edge cases using throwaway development seeds."""
import random
import unittest
from generators import C
from validators.C import check
from validators.ledger_checks import exercise, certify


class Accounting(unittest.TestCase):
    def test_development(self):
        for g in C.info:
            with self.subTest(generator=g):
                exercise(C, check, g)

    def test_order_and_burn(self):
        case = C.make('C01', random.Random(23), 3, 2)
        before = check('C01', case)
        case['lines'].reverse()
        self.assertEqual(certify(C, check, 'C01', case)[0], {k: str(v) for k, v in before.items()})
        case['lines'] = [['V0', 'V1', 3000], ['V0', 'V2', 3000],
                         ['V1', 'Z', 9000], ['V2', 'Z', 6000], ['V0', 'R', 200]]
        case['fee'] = 10
        self.assertEqual(certify(C, check, 'C01', case)[0]['result'], '3')
        case['lines'][0][2] = 7100
        with self.assertRaises(AssertionError):
            check('C01', case)

    def test_cutoff(self):
        case = {'epochs': [dict(rate_bps=100, stakes=dict(A=1400, B=200)) for _ in range(3)], 'price': 10}
        keys, _ = certify(C, check, 'C02', case)
        self.assertEqual([keys['paid'+str(i)] for i in (1,2,3)], ['12','9','7'])
        self.assertEqual(keys['result'], '2')
