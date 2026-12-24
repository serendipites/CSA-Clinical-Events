"""Group-level inputs and tables for the post hoc analyses in Section VII-C."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ARCH = {'gplinker':'GPLinker','v5':'MedEventGP'}
MODES = {'dictionary':'Dictionary','expanded':'Full'}
SEEDS = range(42,47)


def aggregate(runs, calibration):
    """Replay local surface predictions. No document identifiers or labels are returned."""
    from phase6.terms import SharedTerms, restore_predictions
    from evaluate import norm_event
    def load(p):
        return json.loads(p.read_text(encoding='utf-8-sig'))
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    protocol=load(runs/'protocol.json')
    assert not protocol['smoke']
    assert sha(calibration)==protocol['reference']['protocol']['split']['calibration']
    docs=load(calibration)
    gold=[Counter(map(norm_event,d['event'])) for d in docs]
    assert len(gold)==158 and sum(g.total() for g in gold)==899
    absent=[[Counter({e:n for e,n in g.items() if e[0] not in d['text'] and (e[0]=='疼痛')==pain})
             for g,d in zip(gold,docs)] for pain in (True,False)]
    group_sizes=[sum(g.total() for g in group) for group in absent]
    group_docs=[sum(bool(g) for g in group) for group in absent]
    assert group_sizes==[48,61] and group_docs==[37,48]
    records=[]
    for arch in ARCH:
        for train in MODES:
            for seed in SEEDS:
                path=runs/f'{arch}-{train}-seed{seed}'
                cfg=load(path/'config.json')
                assert cfg['protocol']==protocol and (cfg['method'],cfg['mode'],cfg['seed'])==(arch,train,seed)
                file=path/'predictions.json'
                assert sha(file)==load(path/'complete.json')['sha256'][file.name]
                pred=load(file)
                assert [p['index'] for p in pred]==list(range(len(docs)))
                surface=[{'event':p['surface']} for p in pred]
                for decode in MODES:
                    terms=SharedTerms.restore(protocol['modes'][decode])
                    _,restored,_=restore_predictions(surface,terms)
                    guess=[Counter(map(norm_event,d['event'])) for d in restored]
                    if train==decode:
                        assert guess==[Counter(map(norm_event,p['final'])) for p in pred]
                    hits=sum((g&p).total() for g,p in zip(gold,guess))
                    group_tp=[sum((g&p).total() for g,p in zip(group,guess)) for group in absent]
                    records.append(dict(arch=arch,training=train,decoding=decode,seed=seed,
                        gold=899,predicted=sum(p.total() for p in guess),tp=hits,
                        pain_docs=group_docs[0],pain_gold=group_sizes[0],pain_tp=group_tp[0],
                        other_docs=group_docs[1],other_gold=group_sizes[1],other_tp=group_tp[1]))
    return records


def add_tables(tables, rows):
    data=rows('replay_seeds.csv')
    assert len(data)==40
    values={}
    for a in ARCH:
        for t in MODES:
            for d in MODES:
                z=[r for r in data if (r['arch'],r['training'],r['decoding'])==(a,t,d)]
                assert sorted(int(r['seed']) for r in z)==list(SEEDS)
                for r in z:
                    assert [int(r[k]) for k in ('gold','pain_docs','pain_gold','other_docs','other_gold')]==[899,37,48,48,61]
                    assert 0<=int(r['tp'])<=min(int(r['predicted']),899)
                    if t==d:
                        target,=[v for v in rows('figures/per_seed.csv') if (v['architecture'],v['mode'],v['seed'])==(a,t,r['seed'])]
                        assert abs(200*int(r['tp'])/(899+int(r['predicted']))-float(target['strict_micro'])) < 0.00011
                        lit,=[v for v in rows('literal_audit.csv') if (v['arch'],v['mode'],v['seed'])==(a,t,r['seed'])]
                        assert int(r['pain_tp'])+int(r['other_tp'])==int(lit['absent_exact'])
                values[a,t,d]=[mean(200*int(r['tp'])/(899+int(r['predicted'])) for r in z)]+[
                    mean(100*int(r[k+'_tp'])/int(r[k+'_gold']) for r in z) for k in ('pain','other')]
    rules=tables.pop('rules')
    tables['replay']=['Strict event F1 (%) by training and decoding policy.',
        '训练策略与解码策略的交叉回放结果（严格事件 F1，%）。',
        'Training|Decoding|GPLinker|MedEventGP',[25]*4,
        [[MODES[t],MODES[d]]+[f'{values[a,t,d][0]:.2f}' for a in ARCH] for t in MODES for d in MODES]]
    tables['subgroups']=['Strict recall (%) for events with absent canonical cores, from the dictionary-only to the full policy.',
        '规范主体缺失事件的严格召回率（仅词典 → 完整，%）。','Subgroup|GPLinker|MedEventGP',[46,27,27],
        [[label]+[' → '.join(f'{values[a,m,m][i]:.2f}' for m in MODES) for a in ARCH]
        for i,label in enumerate(('Pain (48 events, 37 documents)','Other (61 events, 48 documents)'),1)]]
    tables['rules']=rules
    return tables


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('runs',type=Path)
    ap.add_argument('calibration',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    if not __debug__:raise SystemExit('Do not use -O.')
    result=aggregate(args.runs,args.calibration)
    with args.output.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
