"""Out-of-sample program checks with throwaway seeds unrelated to release splits."""
import json
from random import Random
import unittest

from generators import A, B
from validators import A as va, B as vb


def distance(a, b):
    """Count substitutions. Changes to list or object structure are disallowed."""
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return sum(distance(a[k], b[k]) for k in a)
    if isinstance(a, list):
        assert len(a) == len(b)
        return sum(distance(x, y) for x, y in zip(a, b))
    return int(a != b)


def answers(generator, validator, g, case):
    # Roundtrip with sorted keys to disallow reliance on any dictionary insertion order.
    data = json.loads(json.dumps(case, sort_keys=True))
    assert data == case
    trace = generator.solve(g, data)
    independent = validator.check(g, case)
    seen = {}
    for n in trace:
        k = n['key']
        assert k not in seen and set(n['parents']) <= seen.keys()
        assert len(n['options']) == len(set(n['options'])) == 4
        assert n['answer'] == str(independent[k]) and n['answer'] in n['options']
        seen[k] = {k}
        for par in n['parents']:
            seen[k].update(seen[par])
    assert seen.keys() == independent.keys()
    assert seen['result'] == seen.keys() - {'topic'} and seen['topic'] == {'topic'}
    assert data == case
    return trace


def surface(nodes):
    """Twin interventions must not change what a question asks or offers."""
    return [(n['key'], n['question'], n['options'], n['parents']) for n in nodes]


class ProcedureTests(unittest.TestCase):
    def test_programs(self):
        for gen, val in [(A, va), (B, vb)]:
            for g in gen.info:
                observed = set()
                mutations = 0
                for trial in range(180):
                    seed = f'ab-differential-v1-{g}-{trial}'
                    level, noise = 1 + trial % 3, (trial // 3) % 3
                    with self.subTest(g=g, trial=trial):
                        case = gen.make(g, Random(seed), level, noise)
                        original = answers(gen, val, g, case)
                        anchor = next(n for n in original if n['key'] == 'result')
                        observed.add(anchor['answer'])
                        self.assertNotEqual(anchor['question'], gen.paraphrase(g, case))
                        twin = gen.mutate(g, case)
                        self.assertEqual(case, gen.make(g, Random(seed), level, noise))
                        if twin is None:
                            continue
                        mutations += 1
                        self.assertEqual(distance(twin, case), 1)
                        changed = answers(gen, val, g, twin)
                        self.assertEqual(surface(original), surface(changed))
                        self.assertNotEqual(anchor['answer'], next(
                            n['answer'] for n in changed if n['key'] == 'result'))
                self.assertEqual(len(observed), 4, g)
                self.assertGreater(mutations, 0, g)

    def test_nested_cancellation(self):
        data = dict(start=3, blocks=[['+A', '+B', '~+A', '-B', '-A', '+B'], ['-A']])
        result = answers(A, va, 'A01', data)
        self.assertEqual([n['answer'] for n in result[:-1]], ['+B', '1', '-A', '0'])

    def test_axis_swap_wrap(self):
        data = dict(start=[0, 3], path=['U', 'R', '~S', 'S', 'D', 'L'], extra_cells=[])
        result = answers(A, va, 'A02', data)
        self.assertEqual([n['answer'] for n in result[:-1]], ['3', '0', '1', '2', 'top right'])

    def test_overflow_fifo(self):
        data = dict(stations=2, capacity=2, events=[
            ['process', 0, '-'], ['spawn', 4, 'C'], ['spawn', 0, 'A'], ['duplicate', 0, '-'],
            ['spawn', 0, 'B'], ['process', 0, '-'], ['advance', 0, 2], ['spawn', 1, 'B']])
        self.assertEqual(answers(B, vb, 'B01', data)[-2]['answer'], 'C')

    def test_counter_miss_and_wrap(self):
        data = dict(initial=[3, 1], events=[
            ['trigger', 0, 3], ['trigger', 1, 0], ['reset', 1, '-'], ['query', 0, '-'],
            ['trigger', 0, 2], ['trigger', 1, 1], ['trigger', 0, 1]])
        seq = answers(B, vb, 'B02', data)
        self.assertEqual([n['answer'] for n in seq[:-1]], ['0', '3', '2', '0', '0', '1'])

    def test_inactive_data(self):
        for gen in (A, B):
            for g in sorted(gen.info)[:2]:
                for level in (1, 2, 3):
                    for seed in range(30):
                        def central(noise):
                            data = gen.make(g, Random(seed), level, noise)
                            return [n for n in gen.solve(g, data) if n['key'] != 'topic']
                        self.assertEqual(central(0), central(2))
