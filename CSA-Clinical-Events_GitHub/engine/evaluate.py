"""Local diagnostic for CHIP-CDEE style data. No network or third-party packages."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = {'': 'affirmed', '肯定': 'affirmed', '否定': 'negated', '不确定': 'uncertain'}
STATES = ('affirmed', 'negated', 'uncertain')


def norm_list(x):
    if not isinstance(x, list) or not all(isinstance(s, str) and s.strip() for s in x):
        raise ValueError('anatomy_list 和 character 需要字符串列表，无内容时用 []')
    return tuple(sorted(s.strip() for s in x))


def norm_event(e):
    if not isinstance(e, dict) or not {'core_name', 'tendency', 'character', 'anatomy_list'} <= e.keys():
        raise ValueError('每个事件须显式包含 core_name、tendency、anatomy_list、character')
    core = e['core_name']
    if not isinstance(core, str) or not core.strip():
        raise ValueError('core_name 不得为空')
    state = e['tendency']
    if not isinstance(state, str) or state.strip() not in LABELS:
        raise ValueError('未知状态，请核对版本后映射。允许空字符串、肯定、否定、不确定')
    return (core.strip(), norm_list(e['anatomy_list']), norm_list(e['character']), LABELS[state.strip()])


def load(path):
    txt = Path(path).read_text(encoding='utf-8-sig').strip()
    rows = json.loads(txt) if txt.startswith('[') else [json.loads(s) for s in txt.splitlines() if s.strip()]
    if not isinstance(rows, list) or not rows:
        raise ValueError('需要非空 JSON 数组或 JSONL 文件')
    out = {}
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get('event'), list):
            raise ValueError(f'记录 {i} 缺少 event 列表，请核对格式和数据是否有标注')
        rid, text = row.get('id'), row.get('text')
        if type(rid) in (int, str) and str(rid).strip():
            key = ('id', str(rid))
        elif isinstance(text, str) and text.strip():
            key = ('text', hashlib.sha256(text.encode('utf-8')).hexdigest())
        else:
            raise ValueError(f'记录 {i} 需要 id 或非空 text')
        if key in out:
            raise ValueError(f'记录 {i} 的键重复。请在两侧设置相同且唯一的 id')
        try:
            out[key] = [norm_event(e) for e in row['event']]
        except ValueError as err:
            raise ValueError(f'记录 {i} 异常，{err}') from None
    return out


def summary(data):
    counts = Counter(e[-1] for row in data.values() for e in row)
    return {'documents': len(data), 'events': sum(counts.values()),
            'by_state': {k: counts[k] for k in STATES},
            'documents_by_state': {k: sum(any(e[-1] == k for e in row) for row in data.values()) for k in STATES},
            'empty_documents': sum(not row for row in data.values())}


def ratio(n, d):
    return round(n / d, 6) if d else None


def micro(gold, pred):
    tp = fp = fn = 0
    for k, es in gold.items():
        a, b = Counter(es), Counter(pred[k])
        tp += sum((a & b).values())
        fp += sum((b - a).values())
        fn += sum((a - b).values())
    return {'TP': tp, 'FP': fp, 'FN': fn, 'precision': ratio(tp, tp+fp),
            'recall': ratio(tp, tp+fn), 'F1': ratio(2*tp, 2*tp+fp+fn)}


def by_fields(events):
    d = defaultdict(list)
    for e in events:
        d[e[:-1]].append(e[-1])
    return d


def evaluate(gold, pred):
    if set(gold) != set(pred):
        raise ValueError(f'样本无法对齐，缺失 {len(set(gold)-set(pred))} 条，多出 {len(set(pred)-set(gold))} 条。无预测的记录须保留空 event 列表')
    table = {s: Counter() for s in STATES}
    for key, es in gold.items():
        g, p = by_fields(es), by_fields(pred[key])
        for item, true_labels in g.items():
            guesses = p.get(item, [])
            for real in true_labels:
                if len(true_labels) > 1 or len(guesses) > 1:
                    out = 'ambiguous'
                elif not guesses:
                    out = 'unmatched'
                else:
                    out = guesses[0]
                table[real][out] += 1
    diag = {}
    for s, row in table.items():
        paired = sum(row[k] for k in STATES)
        total = sum(row.values())
        diag[s] = {'gold':total, 'paired':paired, 'paired_fraction':ratio(paired,total),
                   'outcomes':{k:row[k] for k in STATES+('unmatched','ambiguous')},
                   'accuracy_on_paired':ratio(row[s],paired)}
        if s != 'affirmed':
            diag[s]['false_affirmed_on_paired'] = ratio(row['affirmed'],paired)
    def subset(data, state):
        return {k:[e for e in es if e[-1] == state] for k,es in data.items()}
    return {'predicted':summary(pred), 'strict_micro':micro(gold,pred),
            'strict_by_state':{s:micro(subset(gold,s),subset(pred,s)) for s in STATES},
            'paired_state_diagnostic':diag}


def comparison(gold, baseline, proposed, n=0, seed=42):
    """Resample aligned documents. Deltas are always proposed minus baseline."""
    import random
    if set(gold) != set(baseline) or set(gold) != set(proposed):
        raise ValueError('配对比较需要相同的文档键')
    stats = []
    for doc, events in gold.items():
        first, second = baseline[doc], proposed[doc]
        actual = Counter(events)
        row = [2*sum((actual & Counter(first)).values()),len(events)+len(first),
               2*sum((actual & Counter(second)).values()),len(events)+len(second)]
        g, b, p = (by_fields(seq) for seq in (events,first,second))
        for state in ('negated', 'uncertain'):
            keys = [k for k,v in g.items() if v==[state] and len(b.get(k,[]))==len(p.get(k,[]))==1]
            row.extend([len(keys),sum(b[k]==['affirmed'] for k in keys),sum(p[k]==['affirmed'] for k in keys)])
        stats.append(row)
    def compute(row):
        at,ad,bt,bd,m,ma,mb,u,ua,ub = row
        return (bt/bd-at/ad if ad and bd else None,
                (mb-ma)/m if m else None, (ub-ua)/u if u else None)
    sums = list(map(sum,zip(*stats)))
    point = compute(sums)
    draws = [[],[],[]]
    rng = random.Random(seed)
    for _ in range(n):
        sample = rng.choices(stats,k=len(stats))
        for buf,val in zip(draws,compute(list(map(sum,zip(*sample))))):
            if val is not None:
                buf.append(val)
    def q(values,p):
        pos = (len(values)-1)*p
        i = int(pos)
        return round(values[i]+(values[min(i+1,len(values)-1)]-values[i])*(pos-i),6)
    out = {'documents':len(stats),'replicates':n,'seed':seed,'delta':'second minus first'}
    for j,name in enumerate(('strict_micro_F1','negated_false_affirmed','uncertain_false_affirmed')):
        vals = sorted(draws[j])
        result = {'difference':None if point[j] is None else round(point[j],6),
                  'valid_draws':len(vals),'percentile_CI95':None}
        if n >= 1000 and len(vals)==n and len(stats)>1:
            result['percentile_CI95']=[q(vals,0.025),q(vals,0.975)]
        if j:
            v=4+3*(j-1)
            result.update(common_events=sums[v],first_errors=sums[v+1],second_errors=sums[v+2],
                          documents_with_common_events=sum(x[v]>0 for x in stats))
            if result['documents_with_common_events'] < 2:
                result['percentile_CI95']=None
        out[name]=result
    return out


def main():
    parser = argparse.ArgumentParser(description='CHIP-CDEE 本地诊断工具，仅输出汇总计数和比率')
    parser.add_argument('gold',help='带标签的 JSON 或 JSONL')
    parser.add_argument('pred',nargs='*',help='按顺序输入一个或多个预测文件')
    parser.add_argument('--out',help='新的报告文件名，默认输出到终端')
    parser.add_argument('--bootstrap',type=int,default=0,help='比较两个模型时按文档有放回抽样，建议 2000 次')
    parser.add_argument('--seed',type=int,default=42,help='重抽样随机种子')
    a = parser.parse_args()
    if a.bootstrap < 0 or (a.bootstrap and len(a.pred) != 2):
        parser.error('请提供两个预测文件和非负的重抽样次数')
    try:
        gold = load(a.gold)
        if a.pred and not any(gold.values()):
            raise ValueError('参照文件中没有标注事件，不能把无标签测试集作为金标准')
        preds = [load(name) for name in a.pred]
        result = {'gold':summary(gold), 'models':[evaluate(gold,p) for p in preds]}
        if len(preds)==2:
            result['comparison']=comparison(gold,*preds,a.bootstrap,a.seed)
        body = json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)
        if a.out:
            with open(a.out,'x',encoding='utf-8') as f:
                f.write(body+'\n')
        else:
            print(body)
    except (ValueError,OSError) as err:
        parser.error(str(err))


if __name__ == '__main__':
    main()
