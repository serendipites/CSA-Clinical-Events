"""Paired differences in gains. Inputs stay local. Return only aggregate estimates in percentage points."""
import json
from collections import Counter
import hashlib
import numpy as np
from evaluate import norm_event

def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def analyze(runs,cal):
    proto=load(runs/'protocol.json')
    if proto['smoke'] or digest(cal)!=proto['reference']['protocol']['split']['calibration']:
        raise ValueError('Expected the full calibration split')
    docs=load(cal)
    refs=[Counter(map(norm_event,d['event'])) for d in docs]
    n=len(refs)
    # Document x architecture x policy x seed x (2TP, total events, absent TP, absent positives).
    stats=np.zeros((n,2,2,5,4),dtype=np.float64)
    for a,arch in enumerate(('gplinker','v5')):
        for m,mode in enumerate(('dictionary','expanded')):
            for s in range(5):
                folder=runs/f'{arch}-{mode}-seed{42+s}'
                cfg=load(folder/'config.json')
                assert cfg['protocol']==proto and (cfg['method'],cfg['mode'],cfg['seed'])==(arch,mode,42+s)
                file=folder/'predictions.json'
                assert digest(file)==load(folder/'complete.json')['sha256'][file.name]
                preds=load(file)
                assert [p['index'] for p in preds]==list(range(n))
                for j,(d,g,p) in enumerate(zip(docs,refs,preds,strict=True)):
                    guess=Counter(map(norm_event,p['final']))
                    hit=g&guess
                    def absent(c):return sum(k for e,k in c.items() if e[0] not in d['text'])
                    stats[j,a,m,s]=[2*hit.total(),g.total()+guess.total(),absent(hit),absent(g)]
    def gains(z):
        rates=100*z[...,::2]/z[...,1::2]
        delta=(rates[:,:,1]-rates[:,:,0]).mean(axis=2)
        return np.concatenate([delta,delta[:,0:1]-delta[:,1:2]],axis=1)
    obs=gains(stats.sum(axis=0,keepdims=True))[0]
    weights=np.random.default_rng(2027).multinomial(n,np.full(n,1/n),size=2000)
    draws=(weights@stats.reshape(n,-1)).reshape(len(weights),*stats.shape[1:])
    valid=(draws[...,1::2]>0).all(axis=(1,2,3,4))
    ci=np.quantile(gains(draws[valid]),[.025,.975],axis=0)
    return [dict(contrast=label,metric=metric,delta_pp=obs[i,k],low=ci[0,i,k],high=ci[1,i,k],
                 documents=n,docs_with_absent=int(np.count_nonzero(stats[:,0,0,0,3])),
                 absent_events=int(stats[:,0,0,0,3].sum()),valid_draws=int(valid.sum()))
            for i,label in enumerate(('GPLinker','MedEventGP','GPLinker minus MedEventGP'))
            for k,metric in enumerate(('event_F1','absent_recall'))]
