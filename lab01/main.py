"""Lab 1: real-coded genetic algorithm, variant 15. No ready optimizers."""
from pathlib import Path
import argparse
import csv
import json
import time
import numpy as np


def objective(x):
    x = np.asarray(x, dtype=float)
    return np.sum(np.arange(1, x.shape[-1] + 1) * x * x, axis=-1)


def tournament(population, values, count, size, rng):
    indices = rng.integers(0, len(population), size=(count, size))
    winners = indices[np.arange(count), np.argmin(values[indices], axis=1)]
    return population[winners].copy()


def crossover(a, b, probability, rng):
    weights = rng.random(a.shape)
    children = weights * a + (1.0 - weights) * b
    active = rng.random(len(a)) < probability
    return np.where(active[:, None], children, a)


def mutate(children, probability, sigma, lower, upper, rng):
    mask = rng.random(children.shape) < probability
    noise = rng.normal(0.0, sigma, children.shape)
    return np.clip(children + mask * noise, lower, upper)


def genetic_algorithm(cfg, scale, seed):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    p, d, elite = cfg['population'], cfg['dimension'], cfg['elite']
    lower, upper = cfg['lower'], cfg['upper']
    population = rng.uniform(lower, upper, (p, d))
    values = objective(population)
    evaluations = p
    best_index = int(np.argmin(values))
    best_x, best = population[best_index].copy(), float(values[best_index])
    history = [(0, evaluations, best)]
    sigmas = []
    for generation in range(1, cfg['generations'] + 1):
        progress = (generation - 1) / max(1, cfg['generations'] - 1)
        sigma = (upper - lower) * scale * cfg['sigma_decay_ratio'] ** progress
        sigmas.append(float(sigma))
        keep = np.argsort(values)[:elite]
        count = p - elite
        a = tournament(population, values, count, cfg['tournament_size'], rng)
        b = tournament(population, values, count, cfg['tournament_size'], rng)
        children = crossover(a, b, cfg['crossover_probability'], rng)
        children = mutate(children, cfg['mutation_probability'], sigma, lower, upper, rng)
        child_values = objective(children)
        evaluations += count
        population = np.concatenate((population[keep], children))
        values = np.concatenate((values[keep], child_values))
        index = int(np.argmin(values))
        if values[index] < best:
            best, best_x = float(values[index]), population[index].copy()
        history.append((generation, evaluations, best))
    elapsed = time.perf_counter() - start
    return best, best_x, history, elapsed, sigmas


def random_search(cfg, seed):
    rng = np.random.default_rng(seed)
    best, best_x, history = float('inf'), None, []
    evaluations = 0
    start = time.perf_counter()
    for generation in range(cfg['generations'] + 1):
        count = cfg['population'] if generation == 0 else cfg['population'] - cfg['elite']
        candidates = rng.uniform(cfg['lower'], cfg['upper'], (count, cfg['dimension']))
        values = objective(candidates)
        evaluations += count
        index = int(np.argmin(values))
        if values[index] < best:
            best, best_x = float(values[index]), candidates[index].copy()
        history.append((generation, evaluations, best))
    return best, best_x, history, time.perf_counter() - start, []


def save_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiments(cfg, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rows, trajectory_rows = [], []
    for method in cfg['methods']:
        for run in range(cfg['runs']):
            seed = method['seed_start'] + run
            if method['name'] == 'random':
                result = random_search(cfg, seed)
            else:
                result = genetic_algorithm(cfg, method['sigma_scale'], seed)
            best, x, history, elapsed, sigmas = result
            rows.append(dict(method=method['name'], run=run+1, seed=seed,
                             best_f=best, evaluations=history[-1][1], seconds=elapsed,
                             **{f'x{i+1}': float(value) for i, value in enumerate(x)}))
            trajectory_rows.extend(dict(method=method['name'], run=run+1, seed=seed,
                                        generation=g, evaluations=e, best_f=f)
                                   for g, e, f in history)
    save_csv(destination / 'results.csv', rows)
    save_csv(destination / 'trajectories.csv', trajectory_rows)
    summary = []
    for method in cfg['methods']:
        subset = [r for r in rows if r['method'] == method['name']]
        values = np.array([r['best_f'] for r in subset])
        summary.append(dict(method=method['name'], runs=len(values), best=float(values.min()),
                            mean=float(values.mean()), median=float(np.median(values)),
                            std=float(values.std(ddof=1)), worst=float(values.max()),
                            mean_seconds=float(np.mean([r['seconds'] for r in subset])),
                            success_rate=float(np.mean(values <= cfg['success_threshold']))))
    save_csv(destination / 'summary.csv', summary)
    return rows, trajectory_rows, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if cfg['population'] < 30 or not 1 <= cfg['elite'] < cfg['population']:
        raise ValueError('Invalid population or elite count')
    if cfg['runs'] < 20 or cfg['generations'] < 1 or cfg['lower'] >= cfg['upper']:
        raise ValueError('Invalid experiment configuration')
    for key in ('mutation_probability', 'crossover_probability'):
        if not 0 <= cfg[key] <= 1:
            raise ValueError('Probabilities must be in [0, 1]')
    if not 0 < cfg['sigma_decay_ratio'] <= 1:
        raise ValueError('Decay ratio must be in (0, 1]')
    if any(m.get('sigma_scale', 1) <= 0 for m in cfg['methods']):
        raise ValueError('Mutation scale must be positive')
    _, _, summary = experiments(cfg, args.output)
    for item in summary:
        print(item)


if __name__ == '__main__':
    main()
