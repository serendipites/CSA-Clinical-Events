"""Exploratory decoder-only rule deletions. Reads local files, exports aggregates only."""
import csv
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

from association_metrics import paired_bootstrap, sufficient_counts
from evaluate import norm_event
from phase6.terms import SharedTerms, restore_predictions
from run import digest


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def replay(protocol,split,runs,out):
    cal = split / 'calibration.json'
    assert digest(cal) == protocol['reference']['protocol']['split']['calibration']
    gold = {i:list(map(norm_event,r['event'])) for i,r in enumerate(read(cal))}
    conf = protocol['modes']['expanded']
    sites = set(conf['sites'])
    common = {'腹','胸','头'}
    assert common <= sites and len(sites) == 9
    variants = {'full':set(), 'all_nine':sites, 'common_three':common, 'other_six':sites-common}
    variants.update({s+'痛':{s} for s in sorted(sites)})
    results = []
    for arch in ['gplinker','v5']:
        totals = {key:{} for key in variants}
        for seed in protocol['seeds']:
            folder = runs / f'{arch}-expanded-seed{seed}'
            assert read(folder/'terms.json') == conf
            assert digest(folder/'predictions.json') == read(folder/'complete.json')['sha256']['predictions.json']
            data = read(folder/'predictions.json')
            assert [r['index'] for r in data] == list(gold)
            raw = [dict(event=r['surface']) for r in data]
            for key,removed in variants.items():
                terms = SharedTerms.restore(dict(conf,sites=sorted(sites-removed)))
                _,pred,_ = restore_predictions(raw,terms)
                if key == 'full':
                    assert all(a['event']==b['final'] for a,b in zip(pred,data))
                guess = {i:list(map(norm_event,r['event'])) for i,r in enumerate(pred)}
                totals[key][seed] = sufficient_counts(gold,guess)
        for key in variants:
            if key=='full':
                continue
            stats = paired_bootstrap(totals[key],totals['full'],2000,2027)['mean_paired_bootstrap']
            for j,metric in enumerate(['strict_micro_F1','association_edge_micro_F1']):
                def mean_f1(variant):
                    return statistics.mean(100*n/d for n,d in (r[:,j].sum(0) for r in totals[variant].values()))
                s = stats[metric]
                lo,hi = s['percentile_CI95']
                results.append(dict(architecture=arch,disabled=key,metric=metric,
                    full=mean_f1('full'),disabled_score=mean_f1(key),drop_pp=100*s['difference'],
                    low_pp=100*lo,high_pp=100*hi,positive_seeds=s['positive_seeds']))
    return results


