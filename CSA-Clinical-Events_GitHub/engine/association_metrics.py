"""Document-level event and typed text-edge diagnostics, independent of training."""
from collections import Counter
from statistics import mean, stdev

import numpy as np

from evaluate import evaluate, micro

EDGE = 'association_edge_micro'
STRICT = 'strict_micro'
METRICS = (STRICT, EDGE)
ROLES = ('anatomy_list', 'character')


def edges(events, role=None):
    """Preserve all occurrences. The string labels do not identify mention offsets."""
    return [(core, field, value)
            for core, anatomy, character, _ in events
            for field, values in zip(ROLES, (anatomy, character))
            if role is None or role == field
            for value in values]


def unlinked(data):
    return {k: [(core, (), (), state) for core, _, _, state in events]
            for k, events in data.items()}


def scores(gold, pred):
    result = evaluate(gold, pred)
    for role in (None, *ROLES):
        key = EDGE if role is None else role + '_edge_micro'
        result[key] = micro({k: edges(v, role) for k, v in gold.items()},
                            {k: edges(v, role) for k, v in pred.items()})
    return result


def describe(values):
    valid = [v for v in values if v is not None]
    return {'mean': mean(valid) if valid else None,
            'sample_sd': stdev(valid) if len(valid) > 1 else None, 'n': len(valid)}


def sufficient_counts(gold, pred):
    """[document, metric, numerator/denominator] for exact micro-F1."""
    if not gold or gold.keys() != pred.keys():
        raise ValueError('配对比较需要相同的非空文档集合')
    rows = []
    for doc, actual in gold.items():
        guess = pred[doc]
        row = []
        for a, b in ((actual, guess), (edges(actual), edges(guess))):
            row.append((2 * sum((Counter(a) & Counter(b)).values()), len(a) + len(b)))
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def paired_bootstrap(reference, proposed, n=2000, seed=42):
    """Use the same resampled documents across decoders and across fixed seed pairs."""
    if n < 0 or not reference or reference.keys() != proposed.keys():
        raise ValueError('需要非负重采样次数和完全配对的种子')
    seeds = sorted(reference)
    # Shape D x S x 2 systems x 2 endpoints x 2 sufficient statistics.
    counts = np.stack([[reference[s], proposed[s]] for s in seeds]).transpose(2, 0, 1, 3, 4)
    docs = len(counts)

    def delta(totals):
        num, den = totals[..., 0], totals[..., 1]
        f1 = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
        return f1[..., 1, :] - f1[..., 0, :]

    point = delta(counts.sum(axis=0))
    rng = np.random.default_rng(seed)
    flat = counts.reshape(docs, -1)
    draws = np.empty((n, len(seeds), len(METRICS)))
    for pos in range(0, n, 256):
        size = min(n - pos, 256)
        weights = rng.multinomial(docs, np.full(docs, 1.0 / docs), size=size)
        draws[pos:pos+size] = delta((weights @ flat).reshape(size, *counts.shape[1:]))

    def interval(value, samples):
        valid = samples[np.isfinite(samples)]
        ci = None
        if docs > 1 and n >= 1000 and len(valid) == n:
            ci = np.quantile(valid, [.025, .975]).tolist()
        return {'difference': float(value) if np.isfinite(value) else None,
                'valid_draws': len(valid), 'percentile_CI95': ci}

    runs = []
    for i, s in enumerate(seeds):
        per_seed = {m+'_F1': interval(point[i, j], draws[:, i, j])
                    for j, m in enumerate(METRICS)}
        runs.append({'seed': s, 'document_bootstrap': per_seed})
    result = {'runs': runs, 'documents': docs, 'replicates': n, 'seed': seed,
              'delta': 'proposed minus reference', 'mean_paired_bootstrap': {}}
    for j, m in enumerate(METRICS):
        key = m + '_F1'
        summary = describe(r['document_bootstrap'][key]['difference'] for r in runs)
        summary.update(interval(point[:, j].mean(), draws[:, :, j].mean(axis=1)))
        summary['positive_seeds'] = int((point[:, j] > 0).sum())
        result['mean_paired_bootstrap'][key] = summary
    return result
