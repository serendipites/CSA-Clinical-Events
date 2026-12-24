import numpy as np
from association_metrics import sufficient_counts

def counts(gold, guess):
    def sub(rows, pain):
        return {i:[e for e in row if (e[0]=='疼痛')==pain] for i,row in rows.items()}
    return np.concatenate([sufficient_counts(gold,guess),
        *[sufficient_counts(sub(gold,k),sub(guess,k)) for k in (True,False)]],axis=1)


def compare(a,b,blocks,tag):
    # Same documents drawn for all checkpoints. Sample within diagnosis for C-EMRs.
    keys = sorted(set(a)&set(b))
    if not keys:
        raise ValueError('No matched seeds')
    x = np.stack([[a[k],b[k]] for k in keys]).transpose(2,0,1,3,4)
    def delta(y):
        den=y[...,1]
        f=np.divide(100*y[...,0],den,out=np.full_like(den,np.nan),where=den>0)
        return f[...,0,:]-f[...,1,:]
    point=delta(x.sum(0))
    rng=np.random.default_rng(2027)
    boot=np.zeros((2000,*x.shape[1:]))
    for group in sorted(set(blocks)):
        sample=x[np.array(blocks)==group]
        n=len(sample)
        w=rng.multinomial(n,np.full(n,1/n),size=len(boot))
        boot+=(w@sample.reshape(n,-1)).reshape(boot.shape)
    draws=delta(boot).mean(1)
    for j,key in enumerate(['event','edge','pain_event','pain_edge','other_event','other_edge'][:x.shape[-2]]):
        lo,hi=np.quantile(draws[:,j],[.025,.975])
        yield dict(comparison=tag,metric=key,n=len(keys),delta_pp=point[:,j].mean(),
                   low=lo,high=hi,wins=int((point[:,j]>0).sum()))
