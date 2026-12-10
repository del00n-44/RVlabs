import json
import random
import unittest
from main import ROOT, Model, Evaluator, generate, cross, exact, run

class LabTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/'config.json').read_text())
        self.data=generate(self.cfg['data_seed'])
        self.model=Model(self.data,self.cfg)

    def test_graph(self):
        self.assertEqual(json.loads(json.dumps(self.data)),json.loads((ROOT/'data'/'graph.json').read_text()))
        self.assertEqual((len(self.data['vertices']),len(self.data['edges'])),(25,40))

    def test_constraints(self):
        self.assertEqual(self.model.details((0,)*16)[:2],(0,0))
        self.assertGreater(self.model.details((1,)*16)[1],24)
        self.assertEqual(self.model.target,104)

    def test_exact(self):
        cov, neg_cost, x=exact(self.model)
        self.assertEqual((cov,neg_cost),(112,-24))
        self.assertEqual(self.model.details(x)[:2],(112,24))

    def test_crossovers(self):
        for kind in ('uniform','onepoint'):
            x=cross((0,)*16,(1,)*16,kind,random.Random(1))
            self.assertEqual(len(x),16)
            self.assertTrue(set(x)<={0,1})

    def test_budget_and_reproducibility(self):
        for method in self.cfg['methods']:
            a=run(self.model,self.cfg,method,150200)
            self.assertEqual(a,run(self.model,self.cfg,method,150200))
            self.assertEqual(a[1],1800)
            self.assertLessEqual(a[2],a[3])

    def test_repair_counts_internal_work(self):
        evaluator=Evaluator(self.model)
        x=self.model.greedy((1,)*16,evaluator.inspect)
        self.assertGreater(evaluator.calls,1)
        self.assertLessEqual(self.model.details(x)[1],24)
