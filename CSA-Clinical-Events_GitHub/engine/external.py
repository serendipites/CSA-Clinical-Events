"""Local external scoring. Use only an authorized, versioned reference aligned to the selected cohort."""
from collections import Counter, defaultdict
from statistics import mean, stdev
import gc
import numpy as np
import run_v6 as run
from transfer import counts, compare

NAMES=['gplinker-v5','gplinker-expanded','v5-expanded','gplinker-dictionary',
       'v5-dictionary','gplinker-composition','v5-composition']
METRICS=['event','edge','pain_event','pain_edge','other_event','other_edge']

def evaluate_transfer(runs,encoder,data,reference,out,write_csv):
    assert len(data)==len(reference)==400 and all((a['text'],a['id'])==(b['text'],b['id']) for a,b in zip(data,reference))
    dx=[r['dx'] for r in data]
    assert sorted(Counter(dx).values())==[40]*10
    v=run.v5
    gold=v.stats_for_rows(reference)
    protocol=v.read(runs/'protocol.json')
    assert not protocol['smoke']
    device=v.device_for('cuda')
    report=[]
    groups=defaultdict(dict)
    for seed in range(42,47):
        for name in NAMES:
            path=runs/f'{name}-seed{seed}'
            cfg=v.read(path/'config.json')
            assert cfg['protocol']==protocol and cfg['seed']==seed and not cfg['smoke']
            assert cfg['method']+'-'+cfg['mode']==name and run.verify(path,cfg,weights=True)
            model,tok=v.make_model(cfg,encoder)
            v.load_model(model,str(path/'best.safetensors'),device='cpu',strict=True)
            model.to(device).eval()
            terms=run.rules.SharedTerms.restore(v.read(path/'terms.json'))
            pred=[]
            for start in range(0,400,20):
                batch=run.inputs(data[start:start+20])
                rr,_=v.predict(model,tok,batch,terms,cfg,device)
                assert [p['text'] for p in rr]==[p['text'] for p in batch]
                pred.extend(rr)
            guess=v.stats_for_rows(pred)
            cnt=groups[name][seed]=counts(gold,guess)
            f=cnt.sum(0)
            s=v.scores(gold,guess)
            report.append(dict(name=name,seed=seed,epoch=v.read(path/'selection_lock.json')['epoch'],
                               **dict(zip(METRICS,100*f[:,0]/f[:,1])),
                               anatomy=s['anatomy_list_edge_micro']['F1']*100,character=s['character_edge_micro']['F1']*100,
                               precision=s['strict_micro']['precision']*100,recall=s['strict_micro']['recall']*100))
            print(name,seed,round(report[-1]['event'],3),flush=True)
            del model,tok
            gc.collect()
            run.torch.cuda.empty_cache()
    summary=[]
    for name in NAMES:
        z=[r for r in report if r['name']==name]
        row=dict(name=name,n=len(z))
        for k in list(z[0])[3:]:
            row[k]=mean(r[k] for r in z)
            row[k+'_sd']=stdev(r[k] for r in z)
        summary.append(row)
    contrasts=[('gplinker-expanded','gplinker-v5'),('v5-expanded','gplinker-expanded')]
    contrasts.extend((a+'-expanded',a+'-'+b) for a in ('gplinker','v5') for b in ('dictionary','composition'))
    comparisons=[r for a,b in contrasts for r in compare(groups[a],groups[b],dx,a+' minus '+b)]
    out.mkdir(parents=True,exist_ok=True)
    for suffix,rows in [('seeds',report),('summary',summary),('paired',comparisons)]:
        write_csv(out/f'review_external_{suffix}.csv',rows)
