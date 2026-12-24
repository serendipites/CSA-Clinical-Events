"""Rebuild the local CHIP-CDEE split from byte-verified upstream JSON. Offline by default."""
import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen
from corpus import check_split, fingerprint, read_rows, stats_for_rows
from evaluate import summary

DATA = Path(__file__).resolve().parent / 'data'
REV = '92a3261f9e48952f61dcb2b8e8e2458d0f6e39ba'
REPO = 'Aunderline/CHIP-CDEE'
HASH = {
    'train': '16203121a38ada53be91e114af0b460c3b3a8eff8f342c3c4faef74c7fc94324',
    'dev': '4b54bab1fd9bd82a077f6f3cb9dcfefd407278de3503b643a07fea1b26bf5ed6',
    'test': 'e1e7f7f688c6482f330cd04be76d02e1432104c94d364dddc7401637859f52e4',
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2)+'\n').encode('utf-8')


def obtain(folder, split, download):
    path = folder / ('CHIP-CDEE_'+split+'.json')
    if download and not path.exists():
        errors = []
        for host in ('huggingface.co', 'hf-mirror.com'):
            try:
                url = f'https://{host}/datasets/{REPO}/resolve/{REV}/{path.name}'
                with urlopen(url, timeout=30) as response:
                    raw = response.read(3000000)
                if sha(raw) != HASH[split]:
                    raise ValueError('SHA-256 mismatch')
                folder.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as f:
                    f.write(raw)
                break
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
        else:
            raise RuntimeError(f'{path.name} download failed {errors}')
    raw = path.read_bytes()
    if sha(raw) != HASH[split]:
        raise ValueError(f'原始文件校验失败 {path}，请保留原文件并在新目录准备固定版本')
    return json.loads(raw)


def overlaps(groups):
    keys = {s:Counter(fingerprint(r['text']) for r in rows) for s,rows in groups.items()}
    out = {}
    for a,b in combinations(keys,2):
        common = keys[a].keys() & keys[b].keys()
        out[a+'_'+b] = {'unique':len(common), **{s:sum(keys[s][k] for k in common) for s in (a,b)}}
    return out


def prepare(folder=DATA, download=False, verify=False):
    groups = {s:obtain(folder/'raw',s,download) for s in HASH}
    info = {'repository':REPO, 'commit':REV, 
            'source_url':f'https://huggingface.co/datasets/{REPO}/tree/{REV}',
            'benchmark_url':'https://tianchi.aliyun.com/dataset/95414', 'raw_sha256':HASH,
            'raw_counts':{s:{'documents':len(rs),'events':sum(len(r['event']) for r in rs) if s!='test' else None} for s,rs in groups.items()},
            'fingerprint':'NFKC, lowercase, remove whitespace', 'raw_overlap':overlaps(groups),
            'fixes':{}, 'exclude_train_rows_1_based':[], 'processed':{}}
    for split,rows in groups.items():
        changes = Counter()
        for r in rows:
            for e in r['event']:
                for k in ('anatomy_list','character'):
                    removed = sum(not v.strip() for v in e[k])
                    if removed:
                        changes['empty_'+k] += removed
                        e[k] = [v for v in e[k] if v.strip()]
                if e['tendency'] != e['tendency'].strip():
                    changes['strip_tendency'] += 1
                    e['tendency'] = e['tendency'].strip()
        info['fixes'][split] = dict(changes)
    if any(r['event'] for r in groups['test']):
        raise ValueError('Unexpected labels in pinned test split')
    held = {fingerprint(r['text']) for s in ('dev','test') for r in groups[s]}
    train = []
    for i,row in enumerate(groups['train'],1):
        if fingerprint(row['text']) in held:
            info['exclude_train_rows_1_based'].append(i)
        else:
            train.append(row)
    groups['train'] = train
    check_split(train, groups['dev'])
    info['processed_overlap'] = overlaps(groups)
    outputs = {}
    for split,rows in groups.items():
        raw = encode(rows)
        stats = summary(stats_for_rows(rows)) if split!='test' else {'documents':len(rows),'events':None}
        info['processed'][split] = {**stats, 'sha256':sha(raw), 'labeled':split!='test',
             'unique_normalized_texts':len({fingerprint(r['text']) for r in rows})}
        outputs[folder/(split+'.json')] = raw
    outputs[folder/'manifest.json'] = encode(info)
    for p,b in outputs.items():
        if p.exists() and p.read_bytes()!=b:
            raise ValueError(f'{p} 与固定版本不一致。为保护已有文件，请用 --data-dir 指定新目录。')
        if verify and not p.exists():
            raise FileNotFoundError(p)
    for p,b in outputs.items():
        if not p.exists():
            with p.open('xb') as f:
                f.write(b)
    for s in HASH:
        read_rows(folder/(s+'.json'), labeled=s!='test')
    return info


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data-dir', type=Path, default=DATA)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--download', action='store_true', help='仅下载缺失的固定版本原始文件')
    mode.add_argument('--verify', action='store_true', help='只校验，不写文件')
    a = cli.parse_args()
    print(json.dumps(prepare(a.data_dir, a.download, a.verify), ensure_ascii=False, indent=2))
