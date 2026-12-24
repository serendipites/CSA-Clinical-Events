"""Create a fixed train, checkpoint-selection, and threshold-calibration split."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from corpus import read_rows, fingerprint
from evaluate import norm_event

BASE=Path(__file__).resolve().parent
RATIOS={'train':0.8,'selection':0.1,'calibration':0.1}
STATE_ORDER=('affirmed','negated','uncertain')


def signature(row):
    present={norm_event(event)[-1] for event in row['event']}
    return tuple(state for state in STATE_ORDER if state in present) or ('empty',)


def allocate(group, seed):
    order=list(group)
    random.Random(seed).shuffle(order)
    exact={name:len(order)*ratio for name,ratio in RATIOS.items()}
    counts={name:int(value) for name,value in exact.items()}
    remaining=len(order)-sum(counts.values())
    for name in sorted(RATIOS,key=lambda key:(exact[key]-counts[key],-list(RATIOS).index(key)),reverse=True)[:remaining]:
        counts[name]+=1
    out={name:[] for name in RATIOS}
    offset=0
    for name in RATIOS:
        out[name]=order[offset:offset+counts[name]]
        offset+=counts[name]
    return out


def split_rows(rows, seed):
    units_by_fingerprint={}
    for i,row in enumerate(rows):
        key=fingerprint(row['text'])
        unit=units_by_fingerprint.setdefault(key,{'indices':[],'states':set()})
        unit['indices'].append(i)
        unit['states'].update(state for state in STATE_ORDER if any(norm_event(event)[-1]==state for event in row['event']))
    grouped_units=defaultdict(list)
    for unit in units_by_fingerprint.values():
        unit['signature']=tuple(state for state in STATE_ORDER if state in unit['states']) or ('empty',)
        grouped_units[unit['signature']].append(unit)
    result={name:[] for name in RATIOS}
    for signature_key in sorted(grouped_units):
        units=grouped_units[signature_key]
        allocated=allocate(units,seed+sum(map(ord,'|'.join(signature_key))))
        for name,assigned in allocated.items():
            for unit in assigned:
                result[name].extend(unit['indices'])
    for name,indices in result.items():
        random.Random(seed+sum(map(ord,name))).shuffle(indices)
        result[name]=[rows[i] for i in indices]
    fingerprints={name:{fingerprint(row['text']) for row in values} for name,values in result.items()}
    names=list(result)
    for i,left in enumerate(names):
        for right in names[i+1:]:
            if fingerprints[left] & fingerprints[right]:
                raise ValueError(f'{left} and {right} contain duplicate normalized documents')
    return result
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts(rows):
    result=Counter(documents=len(rows))
    for row in rows:
        for event in row['event']:
            result[norm_event(event)[-1]]+=1
    result['events']=sum(result[s] for s in STATE_ORDER)
    return dict(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=BASE/'data/train.json')
    parser.add_argument('--out',type=Path,default=BASE/'experiment_splits/v1')
    parser.add_argument('--seed',type=int,default=2027)
    args=parser.parse_args()
    rows=read_rows(args.source)
    splits=split_rows(rows,args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest={'source':str(args.source.resolve()),'source_sha256':sha(args.source),'split_seed':args.seed,
              'ratios':RATIOS,'assignment':'document-level stratification by event-state presence signature; normalized duplicate texts stay in the same split',
              'splits':{}}
    for name,values in splits.items():
        filename='dev.json' if name=='selection' else f'{name}.json'
        path=args.out/filename
        if path.exists():
            raise FileExistsError(f'{path} exists. Choose a new --out directory.')
        path.write_text(json.dumps(values,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        manifest['splits'][name]={'path':path.name,'sha256':sha(path),'counts':counts(values)}
    (args.out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()



