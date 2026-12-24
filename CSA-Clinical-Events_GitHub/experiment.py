"""Rebuild splits and run the two-by-five-by-five CSA design from authorized local inputs."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys
from statistics import mean

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine'))
from prepare import obtain, HASH
from prepare_experiment_splits import split_rows, fingerprint, counts
from phase6.terms import MODES

SEEDS=tuple(range(42,47))
ARCH=('gplinker','v5')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(data):return hashlib.sha256(data).hexdigest()
def write_csv(p,items):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)

def save_once(path,data):
    if path.exists():
        if path.read_bytes()!=data:raise ValueError(f'Input or settings differ at {path}. Use a new --work directory.')
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(data)

def prepare(raw,work):
    inventory=read(ROOT/'aggregates/inventory.json')
    data={s:obtain(raw,s,False) for s in HASH}
    held={fingerprint(d['text']) for s in ('dev','test') for d in data[s]}
    data['train']=[d for d in data['train'] if fingerprint(d['text']) not in held]
    for k,records in data.items():
        for doc in records:
            for e in doc['event']:
                e['tendency']=e['tendency'].strip()
                for field in ['anatomy_list','character']:
                    e[field]=[x for x in e[field] if x.strip()]
        save_once(work/'chip'/f'{k}.json',(json.dumps(records,ensure_ascii=False,indent=2)+'\n').encode())
    parts=split_rows(data['train'],2027)
    for key,rows in parts.items():
        name='dev' if key=='selection' else key
        # The archived splits were serialized by Python on Windows.
        encoded=(json.dumps(rows,ensure_ascii=False,indent=2)+'\n').replace('\n','\r\n').encode()
        if sha(encoded)!=inventory['split'][key]:raise ValueError('Unexpected split '+key)
        save_once(work/'splits'/(name+'.json'),encoded)
        print(name,counts(rows))

def encoder(path):
    from phase5.weights import verify, MODELS
    for filename,spec in MODELS['mcbert'][2].items():verify(path/filename,spec)
    return path

def setup(args,run):
    v=run.v5
    v.SPLIT=args.work/'splits'
    inventory=read(ROOT/'aggregates/inventory.json')
    for part,h in inventory['split'].items():
        stem='dev' if part=='selection' else part
        if v.digest(v.SPLIT/f'{stem}.json')!=h:raise ValueError('Split changed')
    train,dev=[v.read_rows(v.SPLIT/(key+'.json')) for key in ['train','dev']]
    tok=run.BertTokenizerFast.from_pretrained(encoder(args.encoder),local_files_only=True)
    modes,review,audits=run.prepare(train,tok)
    assert {k:m.export() for k,m in modes.items()}==inventory['modes']
    with (ROOT/'aggregates/alignment.csv').open(encoding='utf-8-sig') as f:
        assert [{k:str(v) for k,v in r.items()} for r in run.audit_rows(audits)]==list(csv.DictReader(f))
    with (ROOT/'aggregates/rule_review.csv').open(encoding='utf-8-sig') as f:
        assert [{k:'' if v is None else str(v) for k,v in r.items()} for r in review]==list(csv.DictReader(f))
    print('Matched all five alignment audits and 19 screened candidates.')
    return train,dev,modes,audits,inventory

def train_jobs(args,run):
    train,dev,modes,audits,inv=setup(args,run)
    if args.action=='audit':return
    device=run.v5.device_for('cuda')
    if not run.torch.cuda.is_bf16_supported():raise RuntimeError('The reported configuration uses CUDA bfloat16.')
    smoke=args.action=='smoke'
    jobs=args.work/('smoke' if smoke else 'runs')
    cfg=read(ROOT/'configs/training.json')
    if smoke:
        train,dev=train[:4],dev[:2]
        cfg['epochs']=1
        modes,_,audits=run.prepare(train,run.BertTokenizerFast.from_pretrained(args.encoder,local_files_only=True))
    protocol={'reference':{'protocol':{'split':inv['split']}},'modes':{k:v.export() for k,v in modes.items()},
              'seeds':list(SEEDS),'evaluation':'smoke_dev_subset' if smoke else 'calibration_exploratory',
              'smoke':smoke,'settings':cfg,'code':sha(b''.join(p.read_bytes() for p in sorted((ROOT/'engine').rglob('*.py'))))}
    jobs.mkdir(parents=True,exist_ok=True)
    with run.recovery.training_lock(jobs):
        save_once(jobs/'protocol.json',json.dumps(protocol,ensure_ascii=False,sort_keys=True).encode())
        for seed in ([42] if smoke else args.seeds):
            for mode in (['expanded'] if smoke else args.modes):
                for arch in args.arch:
                    folder=jobs/f'{arch}-{mode}-seed{seed}'
                    conf=dict(cfg,method=arch,mode=mode,terms=mode!='raw',seed=seed,smoke=smoke,protocol=protocol)
                    if run.verify(folder,conf,weights=True):continue
                    if folder.exists() and not (folder/'resume.pt').exists():
                        raise RuntimeError(f'Uncommitted output left at {folder}. Preserve it and use a fresh directory.')
                    run.train_one(folder,conf,train,dev,modes[mode],audits[mode],args.encoder,device)
                    assert run.verify(folder,conf,weights=True)
                    run.gc.collect()
                    run.torch.cuda.empty_cache()

def summarize(args):
    import numpy as np
    from evaluate import norm_event
    from association_metrics import paired_bootstrap
    from deletion import replay
    from robustness import analyze
    runs=args.work/'runs'
    proto=read(runs/'protocol.json')
    assert not proto['smoke']
    cal=args.work/'splits/calibration.json'
    assert sha(cal.read_bytes())==proto['reference']['protocol']['split']['calibration']
    gold=read(cal)
    refs=[Counter(map(norm_event,d['event'])) for d in gold]
    assert sum(n for d,g in zip(gold,refs) for e,n in g.items() if e[0] not in d['text'])==109
    results,lit,paired,groups=[],[],[],{}
    for a in ARCH:
        for m in MODES:
            g=groups[a,m]={}
            for seed in SEEDS:
                folder=runs/f'{a}-{m}-seed{seed}'
                hashes=read(folder/'complete.json')['sha256']
                for k in ['config.json','metrics.json','predictions.json']:
                    assert sha((folder/k).read_bytes())==hashes[k]
                assert read(folder/'config.json')['protocol']==proto
                r=read(folder/'metrics.json')
                assert (r['model'],r['mode'],r['seed'],r['smoke'])==(a,m,seed,False)
                g[seed]=np.asarray(r['counts'],dtype=float)
                keys=['strict_micro','association_edge_micro','anatomy_list_edge_micro','character_edge_micro']
                results.append(dict(architecture=a,mode=m,seed=seed,epoch=r['selection']['epoch'],dev=100*r['dev']['strict_micro']['F1'],**{k:100*r['metrics'][k]['F1'] for k in keys}))
                pred=read(folder/'predictions.json')
                assert [q['index'] for q in pred]==list(range(len(gold)))
                tp=[Counter(map(norm_event,x['final']))&ref for x,ref in zip(pred,refs)]
                b=sum(n for doc,h in zip(gold,tp) for e,n in h.items() if e[0] not in doc['text'])
                c=sum(sum(h.values()) for h in tp)
                assert c==r['metrics']['strict_micro']['TP']
                lit.append(dict(arch=a,mode=m,seed=seed,absent_exact=b,literal_exact=c-b,absent_R=100*b/109,literal_R=100*(c-b)/790))
    comparisons=[(('v5',m),('gplinker',m)) for m in MODES]
    comparisons += [((a,m),(a,b)) for a in ARCH for m,b in [('dictionary','raw'),('composition','raw'),('expanded','dictionary'),('expanded','composition'),('expanded','v5'),('expanded','raw')]]
    for new,ref in comparisons:
        for key,s in paired_bootstrap(groups[ref],groups[new],2000,2027)['mean_paired_bootstrap'].items():
            lo,hi=s['percentile_CI95']
            paired.append(dict(model='/'.join(new),reference='/'.join(ref),metric=key,delta_pp=100*s['difference'],low=100*lo,high=100*hi,positive_seeds=s['positive_seeds']))
    for name,items in [('per_seed',results),('literal',lit),('contrasts',paired),('sensitivity',replay(proto,args.work/'splits',runs,args.work)),('robustness',analyze(runs,cal))]:
        write_csv(args.work/(name+'.csv'),items)

def main():
    if not __debug__:raise SystemExit('Run with Python assertions enabled.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','audit','smoke','train','summarize','cohort','external'])
    parser.add_argument('--raw',type=Path,default=ROOT/'private/raw')
    parser.add_argument('--work',type=Path,default=ROOT/'private')
    parser.add_argument('--encoder',type=Path,default=ROOT/'private/mcbert')
    parser.add_argument('--archive',type=Path,default=ROOT/'private/Data.rar')
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--arch',nargs='+',choices=ARCH,default=ARCH)
    parser.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    args=parser.parse_args()
    if args.action=='prepare':return prepare(args.raw,args.work)
    if args.action=='summarize':return summarize(args)
    if args.action in ('cohort','external'):
        from cohort import sample,enc,sha as cohort_sha
        selected,audit=sample(args.archive,args.work/'chip')
        assert cohort_sha(enc(selected))=='1a5b18ef4b8796602e819af0872c446fdc70087df03a7e2a1f3b663ca5906c35'
        print('Eligibility and cohort',audit['eligible_total'],len(selected))
        if args.action=='cohort':return
        if not args.reference:parser.error('Supply an authorized local reference with --reference')
        from external import evaluate_transfer
        return evaluate_transfer(args.work/'runs',encoder(args.encoder),selected,read(args.reference),args.work,write_csv)
    import run_v6
    train_jobs(args,run_v6)

if __name__=='__main__':main()
