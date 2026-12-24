"""Rebuild the reported tables and optionally figures without loading a clinical record."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'engine'))
from tables import rebuild
from replay_tables import add_tables
from phase6.terms import SharedTerms, MODES
from synthetic import check_synthetic

DATA = ROOT / 'aggregates'
BUILD = ROOT / 'build'
ARCH = ['gplinker', 'v5']
SEEDS = list(range(42, 47))

def rows(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def read(name):
    return json.loads((DATA / name).read_text(encoding='utf-8-sig'))

def summary(group, keys):
    assert sorted(int(x['seed']) for x in group) == SEEDS
    result = {}
    for key in keys:
        values = [float(r[key]) for r in group]
        result[key] = mean(values)
        if key != 'dev':
            result[key + '_sd'] = stdev(values)
    return result

def contrast(arch, new, base):
    hits = [r for r in rows('figures/paired.csv') if r['model'] == f'{arch}/{new}'
            and r['reference'] == f'{arch}/{base}' and r['metric'] == 'strict_micro_F1']
    if not hits:
        hits = [r for r in rows('review_internal.csv') if r['metric'] == 'event'
                and r['comparison'] == f'{arch} {new} - {base}']
    assert len(hits) == 1
    return hits[0]

def check():
    if not __debug__:
        raise SystemExit('Run with Python assertions enabled.')
    manifest = ROOT / 'SHA256SUMS'
    if manifest.is_file():
        for line in manifest.read_text(encoding='utf8').splitlines():
            expected, name = line.split('  ', 1)
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    inventory = read('inventory.json')
    cases = check_synthetic(SharedTerms.restore(inventory['modes']['expanded']))
    assert len(cases) == 114 and [{k:str(v) for k,v in c.items()} for c in cases] == rows('synthetic.csv')
    seeds = rows('figures/per_seed.csv')
    history = rows('epoch_metrics.csv')
    assert len(seeds) == 50 and len(history) == 7941
    logs = {}
    for r in history:
        seq = logs.setdefault((r['architecture'], r['mode'], r['seed']), [])
        assert int(r['epoch']) == len(seq)+1 and float(r['loss_sum']) > 0
        seq.append(float(r['dev_F1']))
    assert len(logs) == 50
    for r in seeds:
        seq = logs[r['architecture'], r['mode'], r['seed']]
        assert seq.index(max(seq))+1 == int(r['epoch']) and abs(100*max(seq)-float(r['dev'])) < 1e-5
    internal = []
    for arch in ARCH:
        for mode in MODES:
            g = [r for r in seeds if (r['architecture'],r['mode']) == (arch,mode)]
            internal.append(dict(architecture=arch, mode=mode, **summary(g, list(g[0])[4:])))
    ext = rows('review_external_seeds.csv')
    assert len(ext) == 35
    external = []
    for name in sorted({r['name'] for r in ext}):
        g = [r for r in ext if r['name'] == name]
        external.append(dict(name=name, n=len(g), **summary(g,list(g[0])[3:])))
    assert len(external) == 7
    for name,result,keys in [('figures/summary.csv',internal,['architecture','mode']),
                             ('review_external_summary.csv',external,['name'])]:
        original = rows(name)
        assert len(original)==len(result)
        for r in result:
            old, = [o for o in original if all(r[k]==o[k] for k in keys)]
            assert all(abs(float(r[k])-float(old[k]))<1e-6 for k in r if k not in keys)
    diag = rows('literal_audit.csv')
    assert len(diag)==30
    for r in diag:
        assert int(r['absent_gold']) == 109
        for field,n in [('absent',109),('literal',790)]:
            rate = 100*int(r[field+'_exact'])/n
            assert abs(rate-float(r[field+'_R']))<1e-7
            r[field+'_R'] = rate
            r[field+'_exact'] = int(r[field+'_exact'])
    for arch in ARCH:
        for mode in ('dictionary','composition','expanded'):
            assert sorted(int(r['seed']) for r in diag if r['arch']==arch and r['mode']==mode)==SEEDS
    def source(name):
        return internal if name=='figures/summary.csv' else rows(name)
    tables = add_tables(rebuild(source,diag,external,contrast), rows)
    expected = read('tables.json')
    assert tables == expected, [k for k in tables if tables[k]!=expected[k]]
    BUILD.mkdir(parents=True,exist_ok=True)
    for i,(key,(_,_,header,_,body)) in enumerate(tables.items(),1):
        with (BUILD/f'table{i}_{key}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(header.split('|'))
            writer.writerows(body)
    assert sum(len(row) for t in tables.values() for row in t[-1])==335
    sens=rows('sensitivity.csv')
    assert len(sens)==48 and all(abs(float(r['full'])-float(r['disabled_score'])-float(r['drop_pp']))<1e-7 for r in sens)
    def export(name,header,records):
        with (BUILD/name).open('w',encoding='utf-8-sig',newline='') as f:
            wr=csv.writer(f)
            wr.writerow(header)
            wr.writerows(records)
    def display(r,keys,sign=''):
        a,b,c=[format(float(r[k]),sign+'.2f').replace('-','−') for k in keys]
        return f'{a} [{b}, {c}]'
    deleted=[]
    for item in ['all_nine','common_three','other_six','腹痛','胸痛','头痛','腰痛','咽痛','右下腹痛','左侧胸痛','右侧胸痛','骨痛']:
        values=[item]
        for arch in ARCH:
            r,=[x for x in sens if (x['architecture'],x['disabled'],x['metric'])==(arch,item,'strict_micro_F1')]
            values.append(display(r,['drop_pp','low_pp','high_pp']))
        deleted.append(values)
    export('tableS1.csv',['Disabled','GPLinker','MedEventGP'],deleted)
    export('tableS2.csv',['Operation','Docs','Runs','Median (ms)','Q1 to Q3 (ms)'],
           [[r['step'],r['documents'],r['repeats'],f"{float(r['median_ms']):.2f}",f"{float(r['q25']):.2f} – {float(r['q75']):.2f}"] for r in rows('timings.csv')])
    estimates=rows('robustness.csv')
    assert len(estimates)==6 and all((r['valid_draws'],r['absent_events'],r['docs_with_absent'])==('2000','109','71') for r in estimates)
    for j,arch in enumerate(ARCH):
        base=contrast(arch,'expanded','dictionary')
        for key in ['delta_pp','low','high']:
            assert abs(float(base[key])-float(estimates[j*2][key]))<1e-8
        def recall(m):return mean(r['absent_R'] for r in diag if r['arch']==arch and r['mode']==m)
        assert abs(recall('expanded')-recall('dictionary')-float(estimates[2*j+1]['delta_pp']))<1e-8
    for j in (0,1):
        assert abs(sum(k*float(estimates[j+i*2]['delta_pp']) for i,k in enumerate((1,-1,-1))))<1e-8
    export('tableS3.csv',['Contrast','Overall event F1','Absent-core recall'],
           [[estimates[j]['contrast']]+[display(r,['delta_pp','low','high'],'+') for r in estimates[j:j+2]] for j in [0,2,4]])
    print('Verified 114 synthetic cases, 50 runs, 7941 epochs, 35 external runs and 335 data cells in 9 main tables.')
    print('Strict recall when absent (109/899), alias -> full')
    for arch in ARCH:
        vals=[mean(r['absent_R'] for r in diag if r['arch']==arch and r['mode']==m) for m in ['dictionary','expanded']]
        print(arch, f'{vals[0]:.2f}% -> {vals[1]:.2f}% ({vals[1]/vals[0]:.2f}x)')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures',action='store_true')
    args=parser.parse_args()
    check()
    if args.figures:
        subprocess.run([sys.executable,'-B',str(ROOT/'engine/figures.py')],check=True)
