import argparse
import csv
import itertools
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'config.json'


def generate(seed):
    rng = random.Random(seed)
    vertices = [(r, c) for r in range(5) for c in range(5)]
    edges = [(i, j) for i, a in enumerate(vertices) for j, b in enumerate(vertices)
             if i < j and sum(abs(x-y) for x,y in zip(a,b)) == 1]
    sites = sorted(rng.sample(range(25), 16))
    return dict(vertices=vertices, edges=edges, weights=[rng.randint(2, 10) for _ in vertices],
                sites=sites, costs=[rng.randint(4, 9) for _ in sites])


class Model:
    def __init__(self, data, cfg):
        self.data, self.cfg = data, cfg
        self.n = len(data['sites'])
        self.costs = data['costs']
        self.weights = data['weights']
        self.budget = cfg['budget']
        self.target = (cfg['coverage_percent']*sum(self.weights)+99)//100
        adj = [1 << i for i in range(len(self.weights))]
        for a,b in data['edges']:
            adj[a] |= 1 << b
            adj[b] |= 1 << a
        self.cover = [adj[i] for i in data['sites']]

    def details(self, x):
        covered, cost = 0, 0
        for i, bit in enumerate(x):
            if bit:
                covered |= self.cover[i]
                cost += self.costs[i]
        return self.weight(covered), cost, covered

    def weight(self, mask):
        total = 0
        while mask:
            bit = mask & -mask
            total += self.weights[bit.bit_length()-1]
            mask ^= bit
        return total

    def greedy(self, x, inspect):
        x = list(x)
        cov, cost, _ = inspect(x)
        while cost > self.budget:
            active = [i for i in range(self.n) if x[i]]
            def loss(i):
                x[i] = 0
                value = inspect(x)[0]
                x[i] = 1
                return ((cov-value)/self.costs[i], -self.costs[i], i)
            x[min(active,key=loss)] = 0
            cov,cost,_ = inspect(x)
        while cov < self.target:
            options = []
            for i in range(self.n):
                if not x[i] and cost+self.costs[i] <= self.budget:
                    x[i] = 1
                    options.append((inspect(x)[0]-cov,i))
                    x[i] = 0
            if not options:
                break
            gain,i = max(options,key=lambda t:(t[0]/self.costs[t[1]],t[0],-t[1]))
            if gain == 0:
                break
            x[i] = 1
            cov,cost,_ = inspect(x)
        return tuple(x)


class Evaluator:
    def __init__(self, model):
        self.model, self.calls = model, 0
    def inspect(self,x):
        if self.calls >= self.model.cfg["evaluation_budget"]:
            raise StopIteration
        self.calls += 1
        return self.model.details(x)
    def __call__(self,x):
        m = self.model
        cov,cost,_ = self.inspect(x)
        violation = max(0,cost-m.budget)+max(0,m.target-cov)
        score = (sum(m.costs)+1)*cov-cost
        return violation, score, cov, cost


def cross(a,b,kind,rng):
    if kind == 'onepoint':
        cut = rng.randrange(1,len(a))
        return a[:cut]+b[cut:]
    return tuple(i if rng.random()<.5 else j for i,j in zip(a,b))


def run(model, cfg, method, seed):
    rng = random.Random(seed)
    evaluator = Evaluator(model)
    pop, history = [], []
    incumbent = None
    feasible = assessed = 0
    repair = method.startswith('repair')
    def draw():
        return tuple(int(rng.random()<cfg['initial_bit_probability']) for _ in range(model.n))
    def assess(x):
        nonlocal incumbent,feasible,assessed
        if repair:
            x = model.greedy(x,evaluator.inspect)
        result = evaluator(x)
        v,score,cov,cost = result
        assessed += 1
        feasible += int(v==0)
        if v==0 and (incumbent is None or score>incumbent[0]):
            incumbent=(score,cov,cost,x)
        return (score-cfg['penalty']*v,x)
    def record(step):
        history.append((step,evaluator.calls,None if incumbent is None else incumbent[1]))
    step = 0
    try:
        while evaluator.calls < cfg['evaluation_budget']:
            if step==0 or method=='random':
                new = [assess(draw()) for _ in range(cfg['population'] if step==0 else cfg['population']-1)]
            else:
                def parent():
                    return max(rng.choices(pop,k=cfg['tournament']),key=lambda t:t[0])[1]
                new = [max(pop,key=lambda t:t[0])]
                for _ in range(cfg['population']-1):
                    a,b = parent(),parent()
                    x = cross(a,b,method.split('_')[1],rng) if rng.random()<cfg['crossover_probability'] else a
                    x = tuple(v ^ int(rng.random()<cfg['mutation_probability']) for v in x)
                    new.append(assess(x))
            pop = new
            record(step)
            step += 1
    except StopIteration:
        record(step)
    return incumbent,evaluator.calls,feasible,assessed,history


def exact(model):
    best = None
    for x in itertools.product((0,1),repeat=model.n):
        cov,cost,_ = model.details(x)
        if cov>=model.target and cost<=model.budget:
            match=(cov,-cost,x)
            if best is None or match[:2]>best[:2]:
                best=match
    return best


def save_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    data=generate(cfg['data_seed'])
    model=Model(data,cfg)
    args.output.mkdir(exist_ok=True,parents=True)
    best=exact(model)
    if best is None:
        raise ValueError('No feasible solutions')
    (args.output/'exact.json').write_text(json.dumps(dict(coverage=best[0],cost=-best[1],bits=best[2]),indent=2))
    rows, curves, summary = [], [], []
    for method in cfg['methods']:
        subset=[]
        for seed in range(cfg['seed_start'],cfg['seed_start']+cfg['runs']):
            result,calls,feasible,assessed,history=run(model,cfg,method,seed)
            _,cov,cost,x=result if result is not None else (None,None,None,())
            row=dict(method=method,seed=seed,coverage=cov,cost=cost,bits=''.join(map(str,x)),
                     evaluations=calls,assessed_candidates=assessed,feasible_candidates=feasible,optimal=int((cov,cost)==(best[0],-best[1])))
            rows.append(row);subset.append(row)
            curves.extend(dict(method=method,seed=seed,step=g,evaluations=e,best_coverage=f) for g,e,f in history)
        values=[r['coverage'] for r in subset if r['coverage'] is not None]
        summary.append(dict(method=method,runs=len(subset),feasible_runs=len(values),optimal_runs=sum(r['optimal'] for r in subset),
                            best=max(values) if values else None,mean=statistics.mean(values) if values else None,
                            median=statistics.median(values) if values else None,std=statistics.stdev(values) if len(values)>1 else None,
                            worst=min(values) if values else None,mean_cost=statistics.mean(r['cost'] for r in subset if r['cost'] is not None) if values else None,
                            feasible_share=statistics.mean(r['feasible_candidates']/r['assessed_candidates'] for r in subset)))
    save_csv(args.output/'results.csv',rows)
    save_csv(args.output/'trajectories.csv',curves)
    save_csv(args.output/'summary.csv',summary)

if __name__=='__main__':
    main()
